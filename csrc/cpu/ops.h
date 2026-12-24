#pragma once

#include <optional>
#include <string>
#include <torch/library.h>
#include <tuple>
#include <vector>

void rms_norm(torch::Tensor& out, torch::Tensor& input,
              std::optional<torch::Tensor> weight, double epsilon);

void fused_add_rms_norm(torch::Tensor& input, torch::Tensor& residual,
                        std::optional<torch::Tensor> weight, double epsilon);

void rms_norm_mixed(torch::Tensor& out, torch::Tensor& input,
                    torch::Tensor& weight, double epsilon);

void rms_norm_gated(torch::Tensor& out, torch::Tensor& input,
                    const std::optional<torch::Tensor>& z,
                    torch::Tensor& weight, double epsilon, int64_t group_size,
                    bool norm_before_gate, int64_t activation);

void fused_add_rms_norm_mixed(torch::Tensor& input, torch::Tensor& residual,
                              torch::Tensor& weight, double epsilon);

void rotary_embedding(torch::Tensor& positions, torch::Tensor& query,
                      std::optional<torch::Tensor> key, int64_t head_size,
                      torch::Tensor& cos_sin_cache, bool is_neox,
                      int64_t rope_dim_offset, bool inverse);

void silu_and_mul(torch::Tensor& out, torch::Tensor& input);

void gelu_and_mul(torch::Tensor& out, torch::Tensor& input);

void gelu_tanh_and_mul(torch::Tensor& out, torch::Tensor& input);

void gelu_tanh(torch::Tensor& out, torch::Tensor& input);

void gelu_new(torch::Tensor& out, torch::Tensor& input);

void gelu_fast(torch::Tensor& out, torch::Tensor& input);

void gelu_quick(torch::Tensor& out, torch::Tensor& input);

void static_scaled_int8_quant(torch::Tensor& out, torch::Tensor const& input,
                              torch::Tensor const& scale,
                              std::optional<torch::Tensor> const& azp);

void dynamic_scaled_int8_quant(torch::Tensor& out, torch::Tensor const& input,
                               torch::Tensor& scales,
                               std::optional<torch::Tensor> const& azp);

torch::Tensor dynamic_4bit_int_moe_cpu(
    torch::Tensor x, torch::Tensor topk_ids, torch::Tensor topk_weights,
    torch::Tensor w13_packed, torch::Tensor w2_packed, int64_t hidden_size,
    int64_t intermediate_size, int64_t group_size,
    bool apply_router_weight_on_input, int64_t activation_kind);

void qwen_ffn_single_token(const torch::Tensor& x, const torch::Tensor& gate_w,
                           const torch::Tensor& shared_gu_w,
                           const torch::Tensor& shared_down_w,
                           const std::optional<torch::Tensor>& shared_gate_w,
                           const torch::Tensor& w13, const torch::Tensor& w2,
                           int64_t topk, bool renormalize, torch::Tensor& out);

void qwen_shared_routed_single_token(
    const torch::Tensor& x, const torch::Tensor& shared_gu_w,
    const torch::Tensor& shared_down_w, const torch::Tensor& shared_gate_w,
    const torch::Tensor& w13, const torch::Tensor& w2,
    const torch::Tensor& topk_weights, const torch::Tensor& topk_ids,
    torch::Tensor& out);

#if defined(__riscv_zvfbfwma)
void qwen_shared_routed_top8_single_token(
    const torch::Tensor& x, const torch::Tensor& gate_w,
    const torch::Tensor& shared_gu_w, const torch::Tensor& shared_down_w,
    const torch::Tensor& shared_gate_w, const torch::Tensor& w13,
    const torch::Tensor& w2, torch::Tensor& out);
#endif
