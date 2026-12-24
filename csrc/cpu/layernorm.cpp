#include "cpu_types.hpp"
#include "cpu/rms_norm_gated.hpp"
#include "cpu/rms_norm_mixed.h"
#include "cpu/riscv/residual_rms_norm.h"

#if defined(__riscv_zvfbfmin)
  #include <ATen/Parallel.h>
  #include <riscv_vector.h>
  #include <torch/library.h>
#endif

namespace {
template <typename scalar_t>
void rms_norm_impl(scalar_t* __restrict__ out,
                   const scalar_t* __restrict__ input,
                   const scalar_t* __restrict__ weight, const bool has_weight,
                   const float epsilon, const int num_tokens,
                   const int hidden_size) {
  using scalar_vec_t = vec_op::vec_t<scalar_t>;
  constexpr int VEC_ELEM_NUM = scalar_vec_t::get_elem_num();
  TORCH_CHECK(hidden_size % VEC_ELEM_NUM == 0);

  const bool parallel = num_tokens >= 8;
#pragma omp parallel for if (parallel)
  for (int i = 0; i < num_tokens; ++i) {
    vec_op::FP32Vec8 variance(0.0);
    auto input_p = input + i * hidden_size;
    auto output_p = out + i * hidden_size;
    for (int j = 0; j < hidden_size; j += VEC_ELEM_NUM) {
      scalar_vec_t x(input_p + j);
      vec_op::FP32Vec8 fp32_x(x);
      variance = variance + fp32_x * fp32_x;
    }

    float s_variance =
        1.0f / sqrtf(variance.reduce_sum() / (float)hidden_size + epsilon);
    vec_op::FP32Vec8 fp32_s_variance(s_variance);

    for (int j = 0; j < hidden_size; j += VEC_ELEM_NUM) {
      scalar_vec_t x(input_p + j);
      vec_op::FP32Vec8 fp32_x(x);
      vec_op::FP32Vec8 fp32_out;
      if (has_weight) {
        scalar_vec_t w(weight + j);
        vec_op::FP32Vec8 fp32_w(w);
        fp32_out = fp32_x * fp32_s_variance * fp32_w;
      } else {
        fp32_out = fp32_x * fp32_s_variance;
      }

      scalar_vec_t out(fp32_out);
      out.save(output_p + j);
    }
  }
}

template <typename scalar_t>
void fused_add_rms_norm_impl(scalar_t* __restrict__ input,
                             scalar_t* __restrict__ residual,
                             const scalar_t* __restrict__ weight,
                             const bool has_weight, const float epsilon,
                             const int num_tokens, const int hidden_size) {
  using scalar_vec_t = vec_op::vec_t<scalar_t>;
  constexpr int VEC_ELEM_NUM = scalar_vec_t::get_elem_num();
  TORCH_CHECK(hidden_size % VEC_ELEM_NUM == 0);

  const bool parallel = num_tokens >= 8;
#pragma omp parallel for if (parallel)
  for (int i = 0; i < num_tokens; ++i) {
    vec_op::FP32Vec8 variance(0.0);
    auto input_p = input + i * hidden_size;
    auto residual_p = residual + i * hidden_size;
    for (int j = 0; j < hidden_size; j += VEC_ELEM_NUM) {
      scalar_vec_t x(input_p + j);
      scalar_vec_t res(residual_p + j);
      vec_op::FP32Vec8 fp32_x(x);
      vec_op::FP32Vec8 fp32_res(res);

      fp32_x = fp32_x + fp32_res;
      variance = variance + fp32_x * fp32_x;
      scalar_vec_t out(fp32_x);
      out.save(residual_p + j);
    }

    float s_variance =
        1.0f / sqrtf(variance.reduce_sum() / (float)hidden_size + epsilon);
    vec_op::FP32Vec8 fp32_s_variance(s_variance);

    for (int j = 0; j < hidden_size; j += VEC_ELEM_NUM) {
      vec_op::FP32Vec8 fp32_out;
      if (has_weight) {
        scalar_vec_t w(weight + j);
        scalar_vec_t res(residual_p + j);
        vec_op::FP32Vec8 fp32_w(w);
        vec_op::FP32Vec8 fp32_res(res);
        fp32_out = fp32_res * fp32_s_variance * fp32_w;
      } else {
        scalar_vec_t res(residual_p + j);
        vec_op::FP32Vec8 fp32_res(res);
        fp32_out = fp32_res * fp32_s_variance;
      }

      scalar_vec_t out(fp32_out);
      out.save(input_p + j);
    }
  }
}

template <typename scalar_t>
void rms_norm_mixed_impl(scalar_t* __restrict__ out,
                         const scalar_t* __restrict__ input,
                         const float* __restrict__ weight, const float epsilon,
                         const int num_tokens, const int hidden_size) {
  using scalar_vec_t = vec_op::vec_t<scalar_t>;
  constexpr int VEC_ELEM_NUM = scalar_vec_t::get_elem_num();
  TORCH_CHECK(hidden_size % VEC_ELEM_NUM == 0);

  const bool parallel = num_tokens >= 8;
#pragma omp parallel for if (parallel)
  for (int i = 0; i < num_tokens; ++i) {
    vllm::cpu::rms_norm_mixed_row(out + i * hidden_size, input + i * hidden_size,
                                  weight, epsilon, hidden_size);
  }
}

template <typename scalar_t>
void fused_add_rms_norm_mixed_impl(scalar_t* __restrict__ input,
                                   scalar_t* __restrict__ residual,
                                   const float* __restrict__ weight,
                                   const float epsilon, const int num_tokens,
                                   const int hidden_size) {
  using scalar_vec_t = vec_op::vec_t<scalar_t>;
  constexpr int VEC_ELEM_NUM = scalar_vec_t::get_elem_num();
  TORCH_CHECK(hidden_size % VEC_ELEM_NUM == 0);

  const bool parallel = num_tokens >= 8;
#pragma omp parallel for if (parallel)
  for (int i = 0; i < num_tokens; ++i) {
    vec_op::FP32Vec8 variance(0.0);
    auto input_p = input + i * hidden_size;
    auto residual_p = residual + i * hidden_size;
    for (int j = 0; j < hidden_size; j += VEC_ELEM_NUM) {
      scalar_vec_t x(input_p + j);
      scalar_vec_t res(residual_p + j);
      vec_op::FP32Vec8 fp32_x(x);
      vec_op::FP32Vec8 fp32_res(res);
      fp32_x = fp32_x + fp32_res;
      variance = variance + fp32_x * fp32_x;
      scalar_vec_t out(fp32_x);
      out.save(residual_p + j);
    }

    float s_variance =
        1.0f / sqrtf(variance.reduce_sum() / (float)hidden_size + epsilon);
    vec_op::FP32Vec8 fp32_s_variance(s_variance);

    for (int j = 0; j < hidden_size; j += VEC_ELEM_NUM) {
      scalar_vec_t res(residual_p + j);
      vec_op::FP32Vec8 fp32_res(res);
      vec_op::FP32Vec8 fp32_w(weight + j);
      vec_op::FP32Vec8 fp32_out = fp32_res * fp32_s_variance * fp32_w;
      scalar_vec_t out(fp32_out);
      out.save(input_p + j);
    }
  }
}

template <typename scalar_t>
void fused_add_rms_norm_mixed_out_impl(scalar_t* __restrict__ out,
                                       scalar_t* __restrict__ residual_out,
                                       const scalar_t* __restrict__ input,
                                       const scalar_t* __restrict__ residual,
                                       const float* __restrict__ weight,
                                       const float epsilon, const int num_tokens,
                                       const int hidden_size) {
  using scalar_vec_t = vec_op::vec_t<scalar_t>;
  constexpr int VEC_ELEM_NUM = scalar_vec_t::get_elem_num();
  TORCH_CHECK(hidden_size % VEC_ELEM_NUM == 0);

  const bool parallel = num_tokens >= 8;
#pragma omp parallel for if (parallel)
  for (int i = 0; i < num_tokens; ++i) {
    vec_op::FP32Vec8 variance(0.0);
    const auto* input_p = input + i * hidden_size;
    const auto* residual_p = residual + i * hidden_size;
    auto* out_p = out + i * hidden_size;
    auto* residual_out_p = residual_out + i * hidden_size;
    for (int j = 0; j < hidden_size; j += VEC_ELEM_NUM) {
      scalar_vec_t x(input_p + j);
      scalar_vec_t res(residual_p + j);
      vec_op::FP32Vec8 fp32_x(x);
      vec_op::FP32Vec8 fp32_res(res);
      fp32_x = fp32_x + fp32_res;
      variance = variance + fp32_x * fp32_x;
      scalar_vec_t out_sum(fp32_x);
      out_sum.save(residual_out_p + j);
    }

    float s_variance =
        1.0f / sqrtf(variance.reduce_sum() / (float)hidden_size + epsilon);
    vec_op::FP32Vec8 fp32_s_variance(s_variance);

    for (int j = 0; j < hidden_size; j += VEC_ELEM_NUM) {
      scalar_vec_t res(residual_out_p + j);
      vec_op::FP32Vec8 fp32_res(res);
      vec_op::FP32Vec8 fp32_w(weight + j);
      vec_op::FP32Vec8 fp32_out = fp32_res * fp32_s_variance * fp32_w;
      scalar_vec_t out_val(fp32_out);
      out_val.save(out_p + j);
    }
  }
}
}  // namespace

void rms_norm(torch::Tensor& out, torch::Tensor& input,
              std::optional<torch::Tensor> weight, double epsilon) {
  int hidden_size = input.size(-1);
  int num_tokens = input.numel() / hidden_size;
  const bool has_weight = weight.has_value();
  if (has_weight) {
    TORCH_CHECK(weight->is_contiguous());
  }

  VLLM_DISPATCH_FLOATING_TYPES(input.scalar_type(), "rms_norm_impl", [&] {
    CPU_KERNEL_GUARD_IN(rms_norm_impl)
    rms_norm_impl(out.data_ptr<scalar_t>(), input.data_ptr<scalar_t>(),
                  has_weight ? weight->data_ptr<scalar_t>() : nullptr,
                  has_weight, epsilon, num_tokens, hidden_size);
    CPU_KERNEL_GUARD_OUT(rms_norm_impl)
  });
}

void fused_add_rms_norm(torch::Tensor& input, torch::Tensor& residual,
                        std::optional<torch::Tensor> weight, double epsilon) {
  int hidden_size = input.size(-1);
  int num_tokens = input.numel() / hidden_size;
  const bool has_weight = weight.has_value();
  if (has_weight) {
    TORCH_CHECK(weight->scalar_type() == input.scalar_type());
    TORCH_CHECK(weight->is_contiguous());
  }

  VLLM_DISPATCH_FLOATING_TYPES(
      input.scalar_type(), "fused_add_rms_norm_impl", [&] {
        CPU_KERNEL_GUARD_IN(fused_add_rms_norm_impl)
        fused_add_rms_norm_impl(
            input.data_ptr<scalar_t>(), residual.data_ptr<scalar_t>(),
            has_weight ? weight->data_ptr<scalar_t>() : nullptr, has_weight,
            epsilon, num_tokens, hidden_size);
        CPU_KERNEL_GUARD_OUT(fused_add_rms_norm_impl)
      });
}

void rms_norm_mixed(torch::Tensor& out, torch::Tensor& input,
                    torch::Tensor& weight, double epsilon) {
  int hidden_size = input.size(-1);
  int num_tokens = input.numel() / hidden_size;
  TORCH_CHECK(weight.scalar_type() == at::kFloat);
  TORCH_CHECK(weight.is_contiguous());
  TORCH_CHECK(weight.numel() == hidden_size);

  VLLM_DISPATCH_FLOATING_TYPES(input.scalar_type(), "rms_norm_mixed_impl", [&] {
    CPU_KERNEL_GUARD_IN(rms_norm_mixed_impl)
    rms_norm_mixed_impl(out.data_ptr<scalar_t>(), input.data_ptr<scalar_t>(),
                        weight.data_ptr<float>(), epsilon, num_tokens,
                        hidden_size);
    CPU_KERNEL_GUARD_OUT(rms_norm_mixed_impl)
  });
}

void fused_add_rms_norm_mixed(torch::Tensor& input, torch::Tensor& residual,
                              torch::Tensor& weight, double epsilon) {
  int hidden_size = input.size(-1);
  int num_tokens = input.numel() / hidden_size;
  TORCH_CHECK(weight.scalar_type() == at::kFloat);
  TORCH_CHECK(weight.is_contiguous());
  TORCH_CHECK(weight.numel() == hidden_size);
  TORCH_CHECK(residual.scalar_type() == input.scalar_type());

  VLLM_DISPATCH_FLOATING_TYPES(
      input.scalar_type(), "fused_add_rms_norm_mixed_impl", [&] {
        CPU_KERNEL_GUARD_IN(fused_add_rms_norm_mixed_impl)
        fused_add_rms_norm_mixed_impl(
            input.data_ptr<scalar_t>(), residual.data_ptr<scalar_t>(),
            weight.data_ptr<float>(), epsilon, num_tokens, hidden_size);
        CPU_KERNEL_GUARD_OUT(fused_add_rms_norm_mixed_impl)
      });
}

std::tuple<at::Tensor, at::Tensor> fused_add_rms_norm_mixed_out(
    const at::Tensor& input, const at::Tensor& residual,
    const at::Tensor& weight, double epsilon) {
  TORCH_CHECK(input.is_cpu() && input.scalar_type() == at::kBFloat16 &&
                  input.is_contiguous() && input.dim() == 2 &&
                  residual.is_cpu() &&
                  residual.scalar_type() == at::kBFloat16 &&
                  residual.is_contiguous() && residual.sizes() == input.sizes() &&
                  weight.is_cpu() && weight.scalar_type() == at::kFloat &&
                  weight.is_contiguous() && weight.numel() == input.size(1),
              "fused_add_rms_norm_mixed_out expects contiguous CPU BF16 inputs "
              "with matching shapes and FP32 weight");
  auto out = at::empty_like(input);
  auto residual_out = at::empty_like(residual);
  const int64_t hidden_size = input.size(1);
  const int64_t num_tokens = input.numel() / hidden_size;
  VLLM_DISPATCH_FLOATING_TYPES(
      input.scalar_type(), "fused_add_rms_norm_mixed_out_impl", [&] {
        fused_add_rms_norm_mixed_out_impl(
            out.data_ptr<scalar_t>(), residual_out.data_ptr<scalar_t>(),
            input.data_ptr<scalar_t>(), residual.data_ptr<scalar_t>(),
            weight.data_ptr<float>(), static_cast<float>(epsilon),
            static_cast<int>(num_tokens), static_cast<int>(hidden_size));
      });
  return {out, residual_out};
}

void rms_norm_mixed_strided_out(at::Tensor& out, const at::Tensor& input,
                                const at::Tensor& weight, double epsilon) {
  TORCH_CHECK(input.is_cpu() && input.scalar_type() == at::kBFloat16 &&
                  input.dim() == 3 && input.stride(-1) == 1 &&
                  out.is_cpu() && out.scalar_type() == at::kBFloat16 &&
                  out.is_contiguous() && out.sizes() == input.sizes() &&
                  weight.is_cpu() && weight.scalar_type() == at::kFloat &&
                  weight.is_contiguous() && weight.numel() == input.size(2),
              "rms_norm_mixed_strided_out expects a strided CPU BF16 3D input, "
              "contiguous output, and contiguous FP32 weight");
  const int64_t tokens = input.size(0);
  const int64_t heads = input.size(1);
  const int64_t hidden = input.size(2);
  const int64_t stride0 = input.stride(0);
  const int64_t stride1 = input.stride(1);
  const auto* src =
      reinterpret_cast<const at::BFloat16*>(input.const_data_ptr());
  auto* dst = reinterpret_cast<at::BFloat16*>(out.mutable_data_ptr());
  const auto* w = weight.const_data_ptr<float>();
  const float eps = static_cast<float>(epsilon);
  const int64_t rows = tokens * heads;
#pragma omp parallel for if (rows >= 8)
  for (int64_t row = 0; row < rows; ++row) {
    const int64_t t = row / heads;
    const int64_t h = row % heads;
    vllm::cpu::rms_norm_mixed_row(dst + row * hidden,
                                  src + t * stride0 + h * stride1, w, eps,
                                  static_cast<int>(hidden));
  }
}

namespace {

template <typename scalar_t, int Act>
void rms_norm_gated_impl(scalar_t* __restrict__ out,
                         const scalar_t* __restrict__ input,
                         const scalar_t* __restrict__ z,
                         const scalar_t* __restrict__ weight,
                         const float epsilon, const int64_t rows,
                         const int64_t hidden, const bool has_z,
                         const bool norm_before_gate) {
  using scalar_vec_t = vec_op::vec_t<scalar_t>;
  constexpr int VEC_ELEM_NUM = scalar_vec_t::get_elem_num();
  TORCH_CHECK(hidden % VEC_ELEM_NUM == 0);
  const bool parallel = rows >= 8;

#pragma omp parallel for if (parallel)
  for (int64_t i = 0; i < rows; ++i) {
    const scalar_t* x = input + i * hidden;
    const scalar_t* zz = has_z ? z + i * hidden : nullptr;
    vllm::cpu::rms_norm_gated_row<scalar_t, Act>(
        out + i * hidden, x, zz, weight, epsilon, hidden, has_z,
        norm_before_gate);
  }
}

}  // namespace

void rms_norm_gated(torch::Tensor& out, torch::Tensor& input,
                    const std::optional<torch::Tensor>& z,
                    torch::Tensor& weight, double epsilon, int64_t group_size,
                    bool norm_before_gate, int64_t activation) {
  const int64_t hidden = input.size(-1);
  const int64_t rows = input.numel() / hidden;
  TORCH_CHECK(group_size <= 0 || group_size == hidden,
              "rms_norm_gated fast path supports the full row only");
  TORCH_CHECK(activation == 0 || activation == 1);
  TORCH_CHECK(weight.numel() == hidden);
  TORCH_CHECK(weight.scalar_type() == input.scalar_type());
  const bool has_z = z.has_value() && z->defined();
  if (has_z) {
    TORCH_CHECK(z->numel() == input.numel());
    TORCH_CHECK(z->scalar_type() == input.scalar_type());
  }
  if (activation == 0) {
    VLLM_DISPATCH_FLOATING_TYPES(
        input.scalar_type(), "rms_norm_gated_silu", [&] {
          CPU_KERNEL_GUARD_IN(rms_norm_gated_impl)
          rms_norm_gated_impl<scalar_t, 0>(
              out.data_ptr<scalar_t>(), input.data_ptr<scalar_t>(),
              has_z ? z->data_ptr<scalar_t>() : nullptr,
              weight.data_ptr<scalar_t>(), static_cast<float>(epsilon), rows,
              hidden, has_z, norm_before_gate);
          CPU_KERNEL_GUARD_OUT(rms_norm_gated_impl)
        });
  } else {
    VLLM_DISPATCH_FLOATING_TYPES(
        input.scalar_type(), "rms_norm_gated_sigmoid", [&] {
          CPU_KERNEL_GUARD_IN(rms_norm_gated_impl)
          rms_norm_gated_impl<scalar_t, 1>(
              out.data_ptr<scalar_t>(), input.data_ptr<scalar_t>(),
              has_z ? z->data_ptr<scalar_t>() : nullptr,
              weight.data_ptr<scalar_t>(), static_cast<float>(epsilon), rows,
              hidden, has_z, norm_before_gate);
          CPU_KERNEL_GUARD_OUT(rms_norm_gated_impl)
        });
  }
}

#if defined(__riscv_zvfbfmin)
namespace {

void rms_norm_gated_strided(at::Tensor& out, const at::Tensor& input,
                            const at::Tensor& z, const at::Tensor& weight,
                            double epsilon, int64_t activation) {
  TORCH_CHECK(input.dim() == 3 && input.sizes() == z.sizes() &&
              input.sizes() == out.sizes() && input.is_contiguous() &&
              out.is_contiguous() && weight.is_contiguous() &&
              input.scalar_type() == at::kBFloat16 &&
              z.scalar_type() == at::kBFloat16 &&
              weight.scalar_type() == at::kBFloat16 &&
              out.scalar_type() == at::kBFloat16 && z.stride(-1) == 1 &&
              weight.numel() == input.size(-1) &&
              (activation == 0 || activation == 1));
  if (input.numel() == 0) return;

  const auto* x =
      reinterpret_cast<const __bf16*>(input.const_data_ptr<at::BFloat16>());
  const auto* weights =
      reinterpret_cast<const __bf16*>(weight.const_data_ptr<at::BFloat16>());
  const auto* gates =
      reinterpret_cast<const uint16_t*>(z.const_data_ptr<at::BFloat16>());
  auto* dst = reinterpret_cast<__bf16*>(out.mutable_data_ptr<at::BFloat16>());
  const int64_t heads = input.size(1);
  const int64_t width = input.size(2);
  const int64_t token_stride = z.stride(0);
  const int64_t head_stride = z.stride(1);

  // Preserve the exact Torch BF16 sigmoid/silu lookup used by the previous
  // strided implementation.
  const auto gate_table = [](int64_t act) {
    const auto gates =
        at::arange(65536, at::TensorOptions().device(at::kCPU).dtype(at::kInt))
            .to(at::kShort)
            .view(at::kBFloat16)
            .to(at::kFloat);
    return act == 1 ? at::sigmoid(gates) : at::silu(gates);
  };
  const auto* lut = [&]() {
    if (activation == 1) {
      static const auto sigmoid = gate_table(1);
      return sigmoid.const_data_ptr<float>();
    }
    static const auto silu = gate_table(0);
    return silu.const_data_ptr<float>();
  }();

  if (width == 128) {
    const float eps = static_cast<float>(epsilon);
    at::parallel_for(
        0, input.size(0) * heads, 8, [&](int64_t begin, int64_t end) {
          for (int64_t row = begin; row < end; ++row) {
            const auto* values = x + row * 128;
            const auto load_sq = [&](int64_t chunk) {
              const auto bf = __riscv_vle16_v_bf16m1(
                  reinterpret_cast<const __bf16*>(values + chunk * 8), 8);
              const auto v = __riscv_vfwcvtbf16_f_f_v_f32m2(bf, 8);
              return __riscv_vfmul_vv_f32m2(v, v, 8);
            };
            auto a0 = __riscv_vfmv_v_f_f32m2(0.0f, 8);
            auto a1 = a0;
            auto a2 = a0;
            auto a3 = a0;
            for (int i = 0; i < 4; ++i) {
              const auto s0 = load_sq(i * 4 + 0);
              const auto s1 = load_sq(i * 4 + 1);
              const auto s2 = load_sq(i * 4 + 2);
              const auto s3 = load_sq(i * 4 + 3);
              a0 = __riscv_vfadd_vv_f32m2(a0, s0, 8);
              a1 = __riscv_vfadd_vv_f32m2(a1, s1, 8);
              a2 = __riscv_vfadd_vv_f32m2(a2, s2, 8);
              a3 = __riscv_vfadd_vv_f32m2(a3, s3, 8);
            }
            a0 = __riscv_vfadd_vv_f32m2(a0, a1, 8);
            a0 = __riscv_vfadd_vv_f32m2(a0, a2, 8);
            a0 = __riscv_vfadd_vv_f32m2(a0, a3, 8);
            alignas(32) float parts[8];
            __riscv_vse32_v_f32m2(parts, a0, 8);
            float sum = 0.0f;
            for (int l = 0; l < 8; ++l) sum += parts[l];
            const float scale = 1.0f / std::sqrt(sum / 128.0f + eps);

            const auto* g = gates + (row / heads) * token_stride +
                            (row % heads) * head_stride;
            auto* result = dst + row * width;
            for (int64_t col = 0; col < width;) {
              const auto vl = __riscv_vsetvl_e16m2(width - col);
              const auto bits = __riscv_vle16_v_u16m2(g + col, vl);
              const auto index =
                  __riscv_vsll_vx_u32m4(__riscv_vzext_vf2_u32m4(bits, vl), 2, vl);
              const auto activated = __riscv_vluxei32_v_f32m4(lut, index, vl);
              const auto xv = __riscv_vfwcvtbf16_f_f_v_f32m4(
                  __riscv_vle16_v_bf16m2(values + col, vl), vl);
              const auto wv = __riscv_vfwcvtbf16_f_f_v_f32m4(
                  __riscv_vle16_v_bf16m2(weights + col, vl), vl);
              const auto normalized = __riscv_vfmul_vf_f32m4(xv, scale, vl);
              const auto weighted = __riscv_vfmul_vv_f32m4(normalized, wv, vl);
              const auto value = __riscv_vfmul_vv_f32m4(weighted, activated, vl);
              __riscv_vse16_v_bf16m2(
                  result + col, __riscv_vfncvtbf16_f_f_w_bf16m2(value, vl), vl);
              col += vl;
            }
          }
        });
    return;
  }

  auto squares = at::empty(input.sizes(), input.options().dtype(at::kFloat));
  auto* sq = squares.mutable_data_ptr<float>();
  at::parallel_for(0, input.numel(), 8192, [&](int64_t begin, int64_t end) {
    for (int64_t col = begin; col < end;) {
      const auto vl = __riscv_vsetvl_e16m2(end - col);
      const auto values = __riscv_vfwcvtbf16_f_f_v_f32m4(
          __riscv_vle16_v_bf16m2(x + col, vl), vl);
      __riscv_vse32_v_f32m4(sq + col,
                            __riscv_vfmul_vv_f32m4(values, values, vl), vl);
      col += vl;
    }
  });
  const auto inv_rms = at::rsqrt(at::mean(squares, {-1}, false) + epsilon);
  const auto* scales = inv_rms.const_data_ptr<float>();
  at::parallel_for(
      0, input.size(0) * heads, 8, [&](int64_t begin, int64_t end) {
        for (int64_t row = begin; row < end; ++row) {
          const auto* g = gates + (row / heads) * token_stride +
                          (row % heads) * head_stride;
          const auto* values = x + row * width;
          auto* result = dst + row * width;
          for (int64_t col = 0; col < width;) {
            const auto vl = __riscv_vsetvl_e16m2(width - col);
            const auto bits = __riscv_vle16_v_u16m2(g + col, vl);
            const auto index =
                __riscv_vsll_vx_u32m4(__riscv_vzext_vf2_u32m4(bits, vl), 2, vl);
            const auto activated = __riscv_vluxei32_v_f32m4(lut, index, vl);
            const auto xv = __riscv_vfwcvtbf16_f_f_v_f32m4(
                __riscv_vle16_v_bf16m2(values + col, vl), vl);
            const auto wv = __riscv_vfwcvtbf16_f_f_v_f32m4(
                __riscv_vle16_v_bf16m2(weights + col, vl), vl);
            const auto normalized = __riscv_vfmul_vf_f32m4(xv, scales[row], vl);
            const auto weighted = __riscv_vfmul_vv_f32m4(normalized, wv, vl);
            const auto value = __riscv_vfmul_vv_f32m4(weighted, activated, vl);
            __riscv_vse16_v_bf16m2(
                result + col, __riscv_vfncvtbf16_f_f_w_bf16m2(value, vl), vl);
            col += vl;
          }
        }
      });
}

}  // namespace

namespace vllm::riscv {

void residual_rms_norm_bf16_row(const __bf16* input, const __bf16* residual,
                               const float* weight, __bf16* output,
                               __bf16* residual_out, int64_t width,
                               float epsilon) {
  constexpr size_t vl = 32;
  const auto load_bf16 = [](const __bf16* src) {
    return RVVI(__riscv_vfwcvtbf16_f_f_v_f32, LMUL_1024)(
        RVVI(__riscv_vle16_v_bf16, LMUL_512)(src, vl), vl);
  };
  const auto store_bf16 = [](__bf16* dst, auto values) {
    RVVI(__riscv_vse16_v_bf16, LMUL_512)(dst,
        RVVI(__riscv_vfncvtbf16_f_f_w_bf16, LMUL_512)(values, vl), vl);
  };
  vec_op::FP32Vec8 variance(0.0f);
  for (int64_t col = 0; col < width; col += vl) {
    const auto sum = RVVI(__riscv_vfadd_vv_f32, LMUL_1024)(
        load_bf16(input + col), load_bf16(residual + col), vl);
    store_bf16(residual_out + col, sum);
    const auto square = RVVI(__riscv_vfmul_vv_f32, LMUL_1024)(sum, sum, vl);
    // Match the original eight-lane FP32 accumulation order.
    variance = variance + vec_op::FP32Vec8(
        RVVI4(__riscv_vget_v_f32, LMUL_1024, _f32, LMUL_256)(square, 0));
    variance = variance + vec_op::FP32Vec8(
        RVVI4(__riscv_vget_v_f32, LMUL_1024, _f32, LMUL_256)(square, 1));
    variance = variance + vec_op::FP32Vec8(
        RVVI4(__riscv_vget_v_f32, LMUL_1024, _f32, LMUL_256)(square, 2));
    variance = variance + vec_op::FP32Vec8(
        RVVI4(__riscv_vget_v_f32, LMUL_1024, _f32, LMUL_256)(square, 3));
  }
  const float scale = 1.0f / sqrtf(variance.reduce_sum() / float(width) + epsilon);
  for (int64_t col = 0; col < width; col += vl) {
    const auto normalized = RVVI(__riscv_vfmul_vf_f32, LMUL_1024)(
        load_bf16(residual_out + col), scale, vl);
    const auto w = RVVI(__riscv_vle32_v_f32, LMUL_1024)(weight + col, vl);
    store_bf16(output + col,
               RVVI(__riscv_vfmul_vv_f32, LMUL_1024)(normalized, w, vl));
  }
}

}  // namespace vllm::riscv

namespace {

bool supports_riscv_add_rms_norm_mixed_bf16(
    const at::Tensor& input, const at::Tensor& residual,
    const at::Tensor& weight) {
  return input.is_cpu() && input.scalar_type() == at::kBFloat16 &&
         input.is_contiguous() && input.dim() == 2 && input.size(0) == 1 &&
         input.size(1) > 0 && input.size(1) % 32 == 0 && residual.is_cpu() &&
         residual.scalar_type() == at::kBFloat16 && residual.is_contiguous() &&
         residual.sizes() == input.sizes() && weight.is_cpu() &&
         weight.scalar_type() == at::kFloat && weight.is_contiguous() &&
         weight.numel() == input.size(1);
}

std::tuple<at::Tensor, at::Tensor> run_riscv_add_rms_norm_mixed_bf16(
    const at::Tensor& input, const at::Tensor& residual,
    const at::Tensor& weight, double epsilon) {
  auto norm_out = at::empty_like(input);
  auto residual_out = at::empty_like(residual);
  vllm::riscv::residual_rms_norm_bf16_row(
      reinterpret_cast<const __bf16*>(input.const_data_ptr()),
      reinterpret_cast<const __bf16*>(residual.const_data_ptr()),
      weight.const_data_ptr<float>(),
      reinterpret_cast<__bf16*>(norm_out.mutable_data_ptr()),
      reinterpret_cast<__bf16*>(residual_out.mutable_data_ptr()),
      input.size(1), epsilon);
  return {norm_out, residual_out};
}

std::tuple<at::Tensor, at::Tensor> riscv_add_rms_norm_mixed_bf16(
    const at::Tensor& input, const at::Tensor& residual,
    const at::Tensor& weight, double epsilon) {
  TORCH_CHECK(supports_riscv_add_rms_norm_mixed_bf16(input, residual, weight),
              "Expected matching contiguous CPU BF16 single rows and a "
              "contiguous FP32 weight with width divisible by 32");
  return run_riscv_add_rms_norm_mixed_bf16(input, residual, weight, epsilon);
}

std::tuple<std::optional<at::Tensor>, std::optional<at::Tensor>>
try_riscv_add_rms_norm_mixed_bf16(const at::Tensor& input,
                                 const at::Tensor& residual,
                                 const at::Tensor& weight, double epsilon) {
  if (!supports_riscv_add_rms_norm_mixed_bf16(input, residual, weight)) {
    return {std::nullopt, std::nullopt};
  }
  return run_riscv_add_rms_norm_mixed_bf16(input, residual, weight, epsilon);
}

}  // namespace

TORCH_LIBRARY_FRAGMENT(_C, rvv_gated_norm_ops) {
  rvv_gated_norm_ops.def(
      "rms_norm_mixed_strided_out(Tensor(a!) out, Tensor input, Tensor weight, "
      "float epsilon) -> ()");
  rvv_gated_norm_ops.impl("rms_norm_mixed_strided_out", c10::DispatchKey::CPU,
                          &rms_norm_mixed_strided_out);
  rvv_gated_norm_ops.def(
      "fused_add_rms_norm_mixed_out(Tensor input, Tensor residual, "
      "Tensor weight, float epsilon) -> (Tensor, Tensor)");
  rvv_gated_norm_ops.impl("fused_add_rms_norm_mixed_out", c10::DispatchKey::CPU,
                          &fused_add_rms_norm_mixed_out);
  rvv_gated_norm_ops.def(
      "riscv_add_rms_norm_mixed_bf16(Tensor input, Tensor residual, "
      "Tensor weight, float epsilon) -> (Tensor, Tensor)");
  rvv_gated_norm_ops.impl("riscv_add_rms_norm_mixed_bf16", c10::DispatchKey::CPU,
                          &riscv_add_rms_norm_mixed_bf16);
  rvv_gated_norm_ops.def(
      "riscv_add_rms_norm_mixed_bf16.try_run(Tensor input, Tensor residual, "
      "Tensor weight, float epsilon) -> (Tensor?, Tensor?)");
  rvv_gated_norm_ops.impl("riscv_add_rms_norm_mixed_bf16.try_run",
                         c10::DispatchKey::CPU,
                         &try_riscv_add_rms_norm_mixed_bf16);
  rvv_gated_norm_ops.def(
      "rms_norm_gated.strided(Tensor(a!) out, Tensor input, Tensor z, "
      "Tensor weight, float epsilon, int activation) -> ()");
  rvv_gated_norm_ops.impl("rms_norm_gated.strided", c10::DispatchKey::CPU,
                          &rms_norm_gated_strided);
}
#endif
