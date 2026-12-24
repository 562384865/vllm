#pragma once

#include <ATen/ATen.h>

#include <optional>

namespace vllm::riscv {

bool riscv_linear(const at::Tensor& x, const at::Tensor& weight, int64_t n,
                  const std::optional<at::Tensor>& bias, bool allow_device,
                  at::Tensor& out);

#if defined(__riscv_zvfbfwma)
bool try_qwen_router_and_shared_gate(const at::Tensor& x,
                                    const at::Tensor& router_weight,
                                    const at::Tensor& shared_weight,
                                    at::Tensor& logits, float& shared_gate);
#endif

}  // namespace vllm::riscv
