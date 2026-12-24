#pragma once
#include <chrono>

namespace vllm::riscv::subprof {

extern double g_ns[24];
extern long long g_steps;

inline long long now_ns() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
      std::chrono::steady_clock::now().time_since_epoch()).count();
}

inline void add(int idx, long long dt) {
  g_ns[idx] += static_cast<double>(dt);
}

}  // namespace vllm::riscv::subprof
