#include "strata/core/prefix_writer.hpp"
#include <cstdlib>
#include <fstream>

using namespace strata::core;

static void check(bool ok, const std::string& reason) {
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", reason.c_str()); std::exit(1); }
}

int main() {
    // The staged layer must own the suffix and reject accidental reads of older pages.
    SessionKvSource layer;
    layer.cells = 16;
    layer.page_size = 4;
    layer.pooled_rows = 5;
    layer.sizes = {64,64,0,0,20};
    uint8_t value = 77;
    layer.read = [&](size_t, size_t, void* dst, size_t n) { std::memset(dst, value, n); return true; };
    auto draft = layer;
    draft.pooled_rows = 0;
    draft.sizes[4] = 0;
    uint64_t room = 76;
    check(PrefixWriter::stage(layer, 8, room) && room == 0, "exact suffix accounting");
    uint64_t small = 95;
    check(!PrefixWriter::stage(draft, 8, small), "over budget");
    room = 96;
    check(PrefixWriter::stage(draft, 8, room) && room == 0, "draft recaptures previous page");
    value = 11;
    uint8_t x = 0;
    check(layer.read(0,32,&x,1) && x == 77 && !layer.read(0,31,&x,1), "owned bytes");
    check(layer.read(4,8,&x,1) && !layer.read(4,7,&x,1), "pooled row offset");
    check(!layer.read(0,64,&x,1) && !layer.read(5,0,&x,1), "bounds");

    namespace fs = std::filesystem;
    const auto root = fs::temp_directory_path() / ("strata-prefix-" + std::to_string(::getpid()));
    check(fs::create_directory(root), "test directory");
    constexpr uint64_t grid = PrefixWriter::interval;
    std::string error;
    fs::permissions(root, fs::perms::owner_all);
    const auto file = root / "weights";
    const auto other = root / "other";
    std::ofstream(file, std::ios::binary) << std::string(3u << 20, 'a');
    fs::copy_file(file, other);
    std::fstream(other, std::ios::binary | std::ios::in | std::ios::out).seekp(1500000).put('b');
    const std::vector<SessionModelFile> files{{"weights", file.string()}};
    auto identify = [&](const std::vector<SessionModelFile>& draft = {}) {
        uint64_t sample = 0, key = 0;
        check(session_model_fingerprint(files, sample, error), error);
        check(prefix_model_identity(sample, files, draft, key, error), error);
        return std::make_pair(sample, key);
    };
    const auto a = identify();
    check(a == identify(), "stable model key");
    check(a.second != identify({{"draft", other.string()}}).second, "draft identity");
    fs::rename(other, file);
    const auto b = identify();
    check(a.first == b.first && a.second != b.second, "same-size middle replacement");
    fs::remove(file);
    delta::StoreIdentity identity;
    {
        PrefixBudget budget;
        check(budget.open(root, a.second, 64u<<20, 0, error), error);
        ConversationSpillV2 store;
        PrefixWriter::Ticket tip;
        std::optional<PrefixWriter> writer;
        auto append = [&](uint64_t n, bool fork = false) {
            SavedConversation image;
            image.layer_hi = 1;
            image.geometry.fill(1);
            image.live.ids.resize(n, 123);
            if (fork) image.live.ids[grid] = 456;
            image.live.gdn.resize(64);
            image.live.ple.resize(16);
            image.live.tails.resize(32);
            image.live.block_pos.resize(8);
            auto& kv = image.kv.emplace_back();
            kv.format = kv.heads = 1;
            kv.page_size = kv.head_dim = kv.idx_dim = 4;
            kv.cells = n;
            kv.k.resize(4*n);
            kv.v.resize(4*n);
            if (!writer) {
                identity = delta::store_identity_for(image,{a.second,1});
                check(store.open(root, 64u<<20, identity, error, nullptr, nullptr, &budget), error);
                writer.emplace(store, 0);
            }
            std::vector<SessionKvSource> src;
            check(delta::store_image_sources(image, src, error), error);
            SavedConversation meta;
            meta.geometry = image.geometry;
            meta.layer_hi = 1;
            meta.live = image.live;
            check(writer->enqueue(tip, std::move(meta), std::move(src), identity), "enqueue");
        };
        for (uint64_t n : {grid,2*grid,3*grid}) append(n);
        writer->drain();
        check(!tip->failed && store.size() == 1 && tip->proof.head_tokens == 3*grid, "one growing store");
        PrefixWriter::rewind(tip, grid+3);
        check(tip && tip->tokens == grid, "rewind to durable ancestor");
        append(2*grid,true);
        writer->drain();
        check(!tip->failed && store.size() == 1, "fork shares the original store");
    }
    {
        PrefixBudget budget;
        check(budget.open(root, b.second, 64u<<20, 0, error), error);
        ConversationSpillV2 store;
        auto switched = identity;
        switched.files.model = b.second;
        check(store.open(root,64u<<20,switched,error,nullptr,nullptr,&budget), error);
        const std::vector<int32_t> prompt(3*grid+1,123);
        check(!store.best(prompt,{},switched.cvec).tokens, "same geometry and tokens, different model");
    }
    {
        PrefixBudget budget;
        check(budget.open(root, a.second, 64u<<20, 0, error), error);
        ConversationSpillV2 store;
        check(store.open(root,64u<<20,identity,error,nullptr,nullptr,&budget), error);
        std::vector<int32_t> child(2*grid+1,123);
        child[grid] = 456;
        check(store.best(child,{},identity.cvec).tokens == 2*grid, "child branch after restart");
        for (uint64_t n : {grid,2*grid,3*grid}) {
            const std::vector<int32_t> prompt(n+1,123);
            check(store.best(prompt,{},identity.cvec).tokens == n, "exact anchor after restart");
        }
    }
    fs::remove_all(root);
}
