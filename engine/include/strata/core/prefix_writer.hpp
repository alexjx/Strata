#pragma once

#include "strata/core/conversation_spill_v2.hpp"
#include <atomic>
#include <condition_variable>
#include <deque>
#include <thread>

namespace strata::core {

// Local prefix stores can conservatively miss on a copied or touched model.
// Explicit session files retain their portable, sampled fingerprint.
inline bool prefix_model_identity(uint64_t sampled, const std::vector<SessionModelFile>& files,
                                  const std::vector<SessionModelFile>& draft, uint64_t& id, std::string& error) {
    SessionIdentityBuilder h(0x5052454649583031ull);
    h.u64("model", sampled);
    uint64_t extra = 0;
    if (!draft.empty() && !session_model_fingerprint(draft, extra, error)) return false;
    h.u64("draft", extra);
    for (const auto* group : {&files, &draft}) {
        for (const auto& f : *group) {
            struct stat st{};
            if (::stat(f.path.c_str(), &st)) {
                if (f.optional && errno == ENOENT) continue;
                error = "prefix identity: cannot stat " + f.path;
                return false;
            }
            h.str("role", f.role);
            h.u64("device", st.st_dev);
            h.u64("inode", st.st_ino);
#if defined(__APPLE__)
            const auto modified = st.st_mtimespec, changed = st.st_ctimespec;
#else
            const auto modified = st.st_mtim, changed = st.st_ctim;
#endif
            h.i64("mtime", modified.tv_sec);
            h.i64("mtime_ns", modified.tv_nsec);
            h.i64("ctime", changed.tv_sec);
            h.i64("ctime_ns", changed.tv_nsec);
        }
    }
    id = h.digest();
    return true;
}

// A ticket follows the exact live history into RAM parking. Only the writer
// publishes the proof. Token equality alone never authorizes a delta.
struct PrefixCommit {
    uint64_t tokens = 0;
    std::shared_ptr<PrefixCommit> parent;
    StoreProvenance proof;
    std::atomic<bool> failed{false};
};

class PrefixWriter {
public:
    using Ticket = std::shared_ptr<PrefixCommit>;
    static constexpr uint64_t interval = 32768;
    static constexpr uint64_t max_bytes = 1024ull << 20;

    PrefixWriter(ConversationSpillV2& store, uint64_t floor, void (*on_start)() = nullptr)
        : store_(store), floor_(floor), worker_([this, on_start] { if (on_start) on_start(); run(); }) {}
    ~PrefixWriter() {
        {
            std::lock_guard lock(mu_);
            stopping_ = true;
        }
        wake_.notify_one();
        worker_.join();
    }

    // Serve thread. Drop any future proof on a rewind, including failures.
    static void rewind(Ticket& tip, uint64_t tokens) {
        while (tip && (tip->tokens > tokens || tip->failed.load())) tip = tip->parent;
    }

    void drain() {
        std::unique_lock lock(mu_);
        idle_.wait(lock, [&] { return !busy_ && queue_.empty(); });
    }
    uint64_t available() const { return max_bytes - held_.load(); }

    // Convert the live sources to owned suffixes before returning to inference.
    // Offsets remain absolute so the existing delta writer cannot accidentally
    // interpret a partial capture as a complete base.
    static bool stage(SessionKvSource& source, uint64_t start, uint64_t& room) {
        if (source.page_size <= 0 || source.cells <= 0 || start >= uint64_t(source.cells) ||
            source.cells % source.page_size || start % source.page_size) return false;
        const auto pages = uint64_t(source.cells / source.page_size);
        // The draft's last page can be revised on continuation.
        const uint64_t first = (start && !source.pooled_rows ? start - 1 : start) / source.page_size;
        struct Slice { size_t offset = 0; std::vector<uint8_t> data; };
        auto parts = std::make_shared<std::array<Slice, 5>>();
        for (size_t i = 0; i < parts->size(); ++i) {
            const size_t size = source.sizes[i];
            if (!size) continue;
            const uint64_t rows = i == 4 ? source.pooled_rows : pages;
            if (!rows || size % rows || first >= rows) return false;
            auto& part = (*parts)[i];
            part.offset = first * (size / rows);
            const size_t n = size - part.offset;
            if (n > room) return false;
            room -= n;
            part.data.resize(n);
            if (!source.read(i, part.offset, part.data.data(), n)) return false;
        }
        source.error = {};
        source.read = [parts](size_t i, size_t at, void* dst, size_t n) {
            if (i >= parts->size()) return false;
            const auto& s = (*parts)[i];
            if (at < s.offset || at - s.offset > s.data.size() || n > s.data.size() - (at - s.offset)) return false;
            if (n) std::memcpy(dst, s.data.data() + (at - s.offset), n);
            return true;
        };
        return true;
    }

    bool enqueue(Ticket& tip, SavedConversation&& meta, std::vector<SessionKvSource>&& kv,
                 const delta::StoreIdentity& identity) {
        const uint64_t end = meta.live.ids.size();
        rewind(tip, end);
        if (!end || end % interval || (tip && tip->tokens == end)) return false;
        const uint64_t begin = tip ? tip->tokens : 0;
        uint64_t room = available(), before = room;
        if (meta.bytes() > room) return false;
        room -= meta.bytes();
        for (auto& s : kv) if (!stage(s, begin, room)) return false;
        auto next = std::make_shared<PrefixCommit>();
        next->tokens = end;
        next->parent = tip;
        {
            std::lock_guard lock(mu_);
            queue_.push_back({next, std::move(meta), std::move(kv), identity, before - room});
            held_ += before - room;
        }
        tip = std::move(next);
        wake_.notify_one();
        return true;
    }

private:
    struct Job {
        Ticket ticket;
        SavedConversation meta;
        std::vector<SessionKvSource> kv;
        delta::StoreIdentity identity;
        uint64_t bytes;
    };
    ConversationSpillV2& store_;
    uint64_t floor_;
    std::mutex mu_;
    std::condition_variable wake_, idle_;
    std::deque<Job> queue_;
    std::atomic<uint64_t> held_{0};
    bool busy_ = false, stopping_ = false;
    std::thread worker_;

    void write(Job& job) {
        auto& ticket = *job.ticket;
        const auto& parent = ticket.parent;
        const auto t0 = std::chrono::steady_clock::now();
        if (parent && (parent->failed || !parent->proof.proves_prefix())) {
            ticket.failed = true;
            std::fprintf(stderr, "strata prefix: skipped %llu, parent not durable\n", (unsigned long long)ticket.tokens);
            return;
        }
        delta::AppendOptions opts;
        opts.min_free_bytes = floor_;
        opts.prefix_interval = interval;
        ConversationSpillV2::PutResult result;
        std::string why;
        if (!store_.put_streamed(job.meta, job.kv, job.identity, parent ? &parent->proof : nullptr, why, opts,
                                 delta::StatePolicy::exact, &result, true, false, false) ||
            result.head_tokens != ticket.tokens) {
            ticket.failed = true;
            std::fprintf(stderr, "strata prefix: skip %llu (%s)\n", (unsigned long long)ticket.tokens, why.c_str());
            return;
        }
        auto& proof = ticket.proof;
        proof.store_id = result.store_id;
        proof.base_image_id = result.commit_id;
        proof.head_tokens = proof.first_dirty = result.head_tokens;
        proof.head_kv_chain_id = result.kv_chain_id;
        proof.chain = std::move(result.chain);
        std::fprintf(stderr, "strata prefix: committed %llu tokens, kv=%llu state=%llu meta=%llu in %.1f ms\n",
                     (unsigned long long)ticket.tokens, (unsigned long long)result.kv_bytes,
                     (unsigned long long)result.state_bytes, (unsigned long long)result.metadata_bytes,
                     std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now()-t0).count());
    }

    void run() {
        spill_detail::lower_thread_priority();
        std::unique_lock lock(mu_);
        for (;;) {
            wake_.wait(lock, [&] { return stopping_ || !queue_.empty(); });
            if (queue_.empty()) return;
            busy_ = true;
            {
                Job job = std::move(queue_.front());
                queue_.pop_front();
                lock.unlock();
                try { write(job); }
                catch (const std::exception& e) {
                    job.ticket->failed = true;
                    std::fprintf(stderr, "strata prefix: write failed (%s)\n", e.what());
                }
                job.kv.clear();
                job.meta = {};
                held_ -= job.bytes;
                lock.lock();
            }
            busy_ = false;
            idle_.notify_all();
        }
    }
};

} // namespace strata::core
