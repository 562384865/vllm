// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#include "device_stats.h"

#include <array>
#include <atomic>
#include <cstdlib>

namespace vllm_pacc {
namespace {

constexpr std::array names{"dense_calls",
                           "dense_below_threshold",
                           "dense_ineligible",
                           "dense_completed",
                           "moe_calls",
                           "moe_w13_completed",
                           "moe_w2_completed",
                           "moe_device_rows",
                           "moe_direct_rows",
                           "moe_local_rows",
                           "moe_recomputed_rows",
                           "scratch_allocations",
                           "scratch_allocated_bytes",
                           "scratch_allocation_failures",
                           "device_quarantines",
                           "device_worker_ns",
                           "device_host_overlap_ns"};
static_assert(names.size() == static_cast<size_t>(Stat::count));
std::array<std::atomic<int64_t>, names.size()> counts{};

}  // namespace

bool stats_enabled() {
  static const bool enabled = [] {
    const char* value = std::getenv("VLLM_PACC_STATS");
    return value && *value == '1';
  }();
  return enabled;
}

void record(Stat stat, int64_t value) {
  if (stats_enabled()) {
    counts[static_cast<size_t>(stat)].fetch_add(value,
                                                std::memory_order_relaxed);
  }
}

std::map<std::string, int64_t> stats(bool reset) {
  std::map<std::string, int64_t> result;
  for (size_t i = 0; i < counts.size(); ++i) {
    result.emplace(names[i],
                   reset ? counts[i].exchange(0, std::memory_order_relaxed)
                         : counts[i].load(std::memory_order_relaxed));
  }
  return result;
}

}  // namespace vllm_pacc
