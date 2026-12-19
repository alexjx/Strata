// One real v2 store per inactive model, under a private throwaway root.
#include "strata/core/prefix_budget.hpp"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>

namespace fs = std::filesystem;
using namespace strata::core;

static void check(bool ok, const std::string& why) {
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", why.c_str()); std::exit(1); }
}

static fs::path make_store(const fs::path& root, uint64_t model) {
    const auto dir = root / spill_detail::persist_name(model);
    fs::create_directories(dir);
    const auto base = (dir / "conv-1").string();
    SavedConversation image;
    image.layer_hi = 1;
    image.geometry.fill(1);
    image.live.ids = {1,2,3,4};
    image.live.gdn.resize(64);
    image.live.ple.resize(16);
    image.live.tails.resize(32);
    image.live.block_pos.resize(8);
    auto& kv = image.kv.emplace_back();
    kv.format = 1;
    kv.heads = 1;
    kv.page_size = kv.head_dim = kv.cells = kv.idx_dim = 4;
    kv.k.resize(16);
    kv.v.resize(16);
    std::string error;
    std::vector<SessionKvSource> sources;
    check(delta::store_image_sources(image, sources, error), error);
    delta::AppendInput in;
    in.meta = &image;
    in.kv = &sources;
    in.live_tokens = 4;
    delta::AppendResult result;
    check(delta::store_append(base, delta::store_identity_for(image, {model, 1}), in, {}, result, error), error);
    delta::SidecarV2 meta;
    meta.store_id = result.store_id;
    check(delta::sidecar_write(base + ".meta", meta, error), error);
    fs::last_write_time(base + ".meta", fs::file_time_type::clock::now() - std::chrono::hours(10-model));
    return base + ".strata-v2";
}
int main() {
    char tmp[] = "prefix-budget-XXXXXX";
    check(::mkdtemp(tmp), "mkdtemp");
    const auto root = fs::absolute(tmp) / "cache";
    const auto active = make_store(root, 1);
    fs::permissions(root, fs::perms::owner_all);
    const auto busy = make_store(root, 2);
    const auto unknown = make_store(root, 3);
    const auto older = make_store(root, 4);
    const auto newer = make_store(root, 5);
    const auto lock = spill_detail::try_lock(busy.parent_path() / ".lock");
    check(lock != spill_detail::no_lock(), "busy model lock");
    std::ofstream(unknown / "user-file") << "preserve";
    fs::create_directory_symlink(active, root / spill_detail::persist_name(6));
    uint64_t total = 0, room = 0;
    for (const auto& e : fs::recursive_directory_iterator(root)) if (e.is_regular_file()) total += e.file_size();
    std::string error;
    {
        PrefixBudget budget, second;
        check(budget.open(root / "", 1, total, 0, error), error);
        check(!second.open(root, 2, total, 0, error), "second owner");
        check(!budget.prepare(total, 1, room, error), "oversized request");
        check(budget.prepare(0, 0, room, error), error);
        check(fs::exists(older), "no unnecessary eviction");
        const uint64_t previous = room;
        check(budget.prepare(1, 1, room, error), error);
        check(room > previous && !fs::exists(older) && fs::exists(newer), "evict LRU under pressure");
        check(fs::exists(active) && fs::exists(busy) && fs::exists(unknown / "user-file"), "protected stores");
        check(!fs::exists(older.parent_path() / "conv-1.meta"), "evicted sidecar");
    }
    spill_detail::unlock(lock);
    {
        PrefixBudget budget;
        check(budget.open(root, 1, total, UINT64_MAX, error), error);
        const auto before = room;
        check(!budget.prepare(1, 0, room, error), "free space floor");
        check(before == room && fs::exists(newer), "failed reservations preserve cap and stores");
    }
    fs::remove_all(tmp);
    std::puts("prefix_budget_test passed");
}
