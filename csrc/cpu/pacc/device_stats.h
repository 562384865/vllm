// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#pragma once

#include <cstdint>
#include <map>
#include <string>

namespace vllm_pacc {

enum class Stat {
  dense_calls,
  dense_below_threshold,
  dense_ineligible,
  dense_completed,
  moe_calls,
  moe_w13_completed,
  moe_w2_completed,
  moe_device_rows,
  moe_direct_rows,
  moe_local_rows,
  moe_recomputed_rows,
  scratch_allocations,
  scratch_allocated_bytes,
  scratch_allocation_failures,
  device_quarantines,
  device_worker_ns,
  device_host_overlap_ns,
  count,
};

bool stats_enabled();
void record(Stat stat, int64_t value = 1);
std::map<std::string, int64_t> stats(bool reset);

}  // namespace vllm_pacc
