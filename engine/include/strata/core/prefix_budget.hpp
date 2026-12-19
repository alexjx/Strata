#pragma once

#include "strata/core/conversation_delta.hpp"
#include "strata/core/conversation_spill.hpp"

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace strata::core {

// One private root per cache, shared across sequential model loads. The caller owns
// the active fingerprint through SpillNamespace and serializes reservations. Other
// models' stores can be reclaimed only while their namespace lock is available.
class PrefixBudget {
    using Path = std::filesystem::path;
    struct Lock {
        spill_detail::LockHandle fd = spill_detail::no_lock();
        Lock() = default;
        Lock(const Lock&) = delete;
        Lock& operator=(const Lock&) = delete;
        ~Lock() { spill_detail::unlock(fd); }
        bool take(const Path& p) {
            fd = spill_detail::try_lock(p);
            return fd != spill_detail::no_lock();
        }
    };
    struct Victim {
        Path base;
        std::filesystem::file_time_type used;
    };
    Lock owner_;
    Path root_, active_;
    uint64_t cap_ = 0, floor_ = 0;

    static bool store_name(const std::string& s) {
        if (s.size() < 16 || s.size() > 35 || !s.starts_with("conv-") || !s.ends_with(".strata-v2")) return false;
        return s[5] != '0' && s.find_first_not_of("0123456789", 5) == s.size() - 10;
    }
    static bool known_file(const std::string& s) {
        if (s == "head" || s == "intent" || s == ".lock" || s == ".wlock") return true;
        if (s.starts_with("manifest.") && s.size() == 29)
            return s.find_first_not_of("0123456789", 9) == std::string::npos;
        const auto id_file = [&](std::string_view first, std::string_view last) {
            return s.size() == first.size() + 32 + last.size() && s.starts_with(first) && s.ends_with(last)
                && s.find_first_not_of("0123456789abcdef", first.size()) == first.size() + 32;
        };
        return id_file("s-", ".kv") || id_file("b-", ".log") || id_file("st-", ".state") || id_file("p-", ".povr");
    }
    // Do not delete unknown contents, nonregular files, broken stores, or a
    // sidecar belonging to a different store, even under extreme disk pressure.
    static bool reclaim(const Victim& v) {
        namespace fs = std::filesystem;
        Lock lock;
        if (!lock.take(v.base.parent_path() / ".lock")) return false;
        const auto dir = v.base.string() + ".strata-v2", meta = v.base.string() + ".meta";
        if (!fs::is_directory(fs::symlink_status(dir)) || !fs::is_regular_file(fs::symlink_status(meta))) return false;
        for (const auto& f : fs::directory_iterator(dir))
            if (!fs::is_regular_file(f.symlink_status()) || !known_file(f.path().filename().string())) return false;
        delta::StoreProbe probe;
        delta::SidecarV2 index;
        std::string why;
        return delta::store_probe(v.base.string(), probe, why) && probe.exists && !probe.corrupt
            && delta::sidecar_read(meta, index, why) && index.store_id == probe.store_id
            && delta::store_remove_locked(v.base.string(), true, why)
            && !fs::exists(dir) && !fs::exists(meta);
    }
public:
    bool open(Path root, uint64_t fingerprint, uint64_t cap, uint64_t floor, std::string& error) {
        namespace fs = std::filesystem;
        error.clear();
        std::error_code ec;
        if (root.has_relative_path() && !root.has_filename()) root = root.parent_path();
        if (root.empty() || !cap || owner_.fd != spill_detail::no_lock()) {
            error = "invalid or already opened prefix budget";
            return false;
        }
        if (!root.parent_path().empty()) fs::create_directories(root.parent_path(), ec);
        struct stat st{};
        if (ec || (::mkdir(root.c_str(), 0700) && errno != EEXIST) ||
            ::lstat(root.c_str(), &st) || !S_ISDIR(st.st_mode) || st.st_uid != ::geteuid() || (st.st_mode & 0077)) {
            error = "prefix cache requires a private directory owned by the engine user (0700)";
            return false;
        }
        if (!owner_.take(root / ".prefix.lock")) {
            error = "prefix cache root busy or unavailable";
            return false;
        }
        root_ = root;
        active_ = root / spill_detail::persist_name(fingerprint);
        cap_ = cap;
        floor_ = floor;
        return true;
    }

    // Include untracked files, sidecars and pending bytes. File lengths match
    // v2's byte accounting. Counting hard links twice errs on the safe side.
    // After this call the ordinary v2 LRU owns eviction in the active model.
    bool prepare(uint64_t need, uint64_t reserved, uint64_t& active_cap, std::string& error,
                 uint64_t accounted = UINT64_MAX) const try {
        namespace fs = std::filesystem;
        error.clear();
        if (!cap_ || reserved > cap_ || need > cap_ - reserved) {
            error = "prefix reservation exceeds root capacity";
            return false;
        }
        const uint64_t request = need + reserved;
        // Never remove valid cache data merely because the host is already
        // below its configured free space floor.
        const auto available = fs::space(root_).available;
        if (available == UINTMAX_MAX || available < floor_ || request > available - floor_) {
            error = "prefix reservation would breach free disk space floor";
            return false;
        }
        std::vector<Victim> victims;
        uint64_t active = 0, other = 0;
        for (const auto& entry : fs::recursive_directory_iterator(root_)) {
            const auto& p = entry.path();
            const auto status = entry.symlink_status();
            if (fs::is_regular_file(status)) {
                auto& bytes = p.parent_path() == active_ || p.parent_path().parent_path() == active_ ? active : other;
                const auto size = entry.file_size();
                if (size > UINT64_MAX - bytes) { error = "prefix byte counter overflow"; return false; }
                bytes += size;
            } else if (fs::is_directory(status) && p.parent_path().parent_path() == root_ &&
                       p.parent_path() != active_ && spill_detail::is_persist_name(p.parent_path().filename().string()) &&
                       store_name(p.filename().string())) {
                const auto base = p.parent_path() / p.stem();
                const Path meta = base.string() + ".meta";
                if (fs::is_regular_file(fs::symlink_status(meta))) victims.push_back({base, fs::last_write_time(meta)});
            }
        }
        const auto fits = [&] {
            return other <= cap_ - request && active <= cap_ - request - other;
        };
        if (!fits()) {
            std::sort(victims.begin(), victims.end(), [](const Victim& a, const Victim& b) { return a.used < b.used; });
            for (const auto& v : victims) {
                uint64_t size = fs::file_size(v.base.string() + ".meta");
                for (const auto& f : fs::directory_iterator(v.base.string() + ".strata-v2"))
                    if (fs::is_regular_file(f.symlink_status())) size += f.file_size();
                if (size <= other && reclaim(v)) other -= size;
                if (fits()) break;
            }
        }
        const auto extra = active > accounted ? active - accounted : 0;
        if (other > cap_ - request || extra > cap_ - request - other) {
            error = "prefix root has insufficient capacity or free disk space";
            return false;
        }
        active_cap = cap_ - other - extra;
        return true;
    } catch (const std::filesystem::filesystem_error& e) {
        error = e.what();
        return false;
    }
};

} // namespace strata::core
