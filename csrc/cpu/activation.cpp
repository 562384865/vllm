#include "cpu_types.hpp"
#include "cpu_fused_moe_activations.hpp"

#if defined(__riscv_zvfbfmin)
  #include "cpu/riscv/sigmoid_gate_bf16.h"
  #include "cpu/riscv/moe_reduce.h"
  #if defined(__riscv_zvfbfwma)
    #include "cpu/riscv/packed_bf16.h"
    #include "cpu/riscv/attention_lossless.h"
  #endif

  #include <ATen/Parallel.h>
  #include <bit>
  #include <cfenv>
  #include <riscv_vector.h>
  #include <torch/library.h>
#endif

namespace {
template <typename scalar_t, vec_op::FP32Vec8 (*func)(const vec_op::FP32Vec8&),
          bool is_gated>
void activation_kernel(int num_tokens, int d, scalar_t* __restrict__ input,
                       scalar_t* __restrict__ output) {
  using scalar_vec_t = vec_op::vec_t<scalar_t>;
  constexpr int VEC_ELEM_NUM = scalar_vec_t::get_elem_num();

  TORCH_CHECK(d % VEC_ELEM_NUM == 0);

  const bool parallel = num_tokens >= 8;
#pragma omp parallel for if (parallel)
  for (int i = 0; i < num_tokens; ++i) {
    for (int j = 0; j < d; j += VEC_ELEM_NUM) {
      int start = i * d;
      if constexpr (is_gated) {
        start *= 2;
      }

      const scalar_vec_t x(input + start + j);
      const vec_op::FP32Vec8 f32_x(x);
      vec_op::FP32Vec8 f32_ans = func(f32_x);

      if constexpr (is_gated) {
        const scalar_vec_t y(input + start + d + j);
        const vec_op::FP32Vec8 f32_y(y);
        f32_ans = f32_y * f32_ans;
      }

      const scalar_vec_t result(f32_ans);
      result.save(output + i * d + j);
    }
  }
}

FORCE_INLINE vec_op::FP32Vec8 silu_act(const vec_op::FP32Vec8& x) {
  return cpu_fused_moe_utils::silu_vec8(x);
}

FORCE_INLINE vec_op::FP32Vec8 gelu_new_act(const vec_op::FP32Vec8& x) {
  const vec_op::FP32Vec8 ones(1.0);
  const vec_op::FP32Vec8 w1(0.79788456f);
  const vec_op::FP32Vec8 w2(0.044715f);
  const vec_op::FP32Vec8 w3(0.5);
  const vec_op::FP32Vec8 x3 = x * x * x;
  const vec_op::FP32Vec8 t = (w1 * (x + w2 * x3)).tanh();
  return w3 * x * (ones + t);
}

FORCE_INLINE vec_op::FP32Vec8 gelu_fast_act(const vec_op::FP32Vec8& x) {
  const vec_op::FP32Vec8 ones(1.0);
  const vec_op::FP32Vec8 w1(0.79788456f);
  const vec_op::FP32Vec8 w2(0.044715f);
  const vec_op::FP32Vec8 w3(0.5);
  const vec_op::FP32Vec8 t = (x * w1 * (ones + x * w2 * x)).tanh();
  return w3 * x * (ones + t);
}

FORCE_INLINE vec_op::FP32Vec8 gelu_quick_act(const vec_op::FP32Vec8& x) {
  const vec_op::FP32Vec8 zeros(0.0);
  const vec_op::FP32Vec8 ones(1.0);
  const vec_op::FP32Vec8 w1(1.702f);
  return x / (ones + (zeros - w1 * x).exp());
}

FORCE_INLINE vec_op::FP32Vec8 gelu_act(const vec_op::FP32Vec8& x) {
  const vec_op::FP32Vec8 ones(1.0);
  const vec_op::FP32Vec8 w1(M_SQRT1_2);
  const vec_op::FP32Vec8 w2(0.5);
  return x * w2 * (ones + (x * w1).er());
}

FORCE_INLINE vec_op::FP32Vec8 gelu_tanh_act(const vec_op::FP32Vec8& x) {
  const vec_op::FP32Vec8 ones(1.0);
  const vec_op::FP32Vec8 w1(M_SQRT2 * M_2_SQRTPI * 0.5);
  const vec_op::FP32Vec8 w2(0.5);
  const vec_op::FP32Vec8 w3(0.044715);
  const vec_op::FP32Vec8 x_3 = x * x * x;
  const vec_op::FP32Vec8 inner = w1 * (x + x_3 * w3);
  return x * w2 * (ones + inner.tanh());
}
};  // namespace

void silu_and_mul(torch::Tensor& out, torch::Tensor& input) {
  int num_tokens = input.numel() / input.size(-1);
  int d = input.size(-1) / 2;

  VLLM_DISPATCH_FLOATING_TYPES(input.scalar_type(), "silu_and_mul_impl", [&] {
    CPU_KERNEL_GUARD_IN(silu_and_mul_impl)
    activation_kernel<scalar_t, silu_act, true>(
        num_tokens, d, input.data_ptr<scalar_t>(), out.data_ptr<scalar_t>());
    CPU_KERNEL_GUARD_OUT(silu_and_mul_impl)
  });
}

void gelu_and_mul(torch::Tensor& out,    // [..., d]
                  torch::Tensor& input)  // [..., 2 * d]
{
  int num_tokens = input.numel() / input.size(-1);
  int d = input.size(-1) / 2;

  VLLM_DISPATCH_FLOATING_TYPES(input.scalar_type(), "gelu_and_mul_impl", [&] {
    CPU_KERNEL_GUARD_IN(gelu_and_mul_impl)
    activation_kernel<scalar_t, gelu_act, true>(
        num_tokens, d, input.data_ptr<scalar_t>(), out.data_ptr<scalar_t>());
    CPU_KERNEL_GUARD_OUT(gelu_and_mul_impl)
  });
}

void gelu_tanh_and_mul(torch::Tensor& out,    // [..., d]
                       torch::Tensor& input)  // [..., 2 * d]
{
  int num_tokens = input.numel() / input.size(-1);
  int d = input.size(-1) / 2;

  VLLM_DISPATCH_FLOATING_TYPES(
      input.scalar_type(), "gelu_tanh_and_mul_impl", [&] {
        CPU_KERNEL_GUARD_IN(gelu_tanh_and_mul_impl)
        activation_kernel<scalar_t, gelu_tanh_act, true>(
            num_tokens, d, input.data_ptr<scalar_t>(),
            out.data_ptr<scalar_t>());
        CPU_KERNEL_GUARD_OUT(gelu_tanh_and_mul_impl)
      });
}

void gelu_tanh(torch::Tensor& out, torch::Tensor& input) {
  int num_tokens = input.numel() / input.size(-1);
  int d = input.size(-1);

  VLLM_DISPATCH_FLOATING_TYPES(input.scalar_type(), "gelu_tanh_impl", [&] {
    CPU_KERNEL_GUARD_IN(gelu_tanh_impl)
    activation_kernel<scalar_t, gelu_tanh_act, false>(
        num_tokens, d, input.data_ptr<scalar_t>(), out.data_ptr<scalar_t>());
    CPU_KERNEL_GUARD_OUT(gelu_tanh_impl)
  });
}

void gelu_new(torch::Tensor& out, torch::Tensor& input) {
  int num_tokens = input.numel() / input.size(-1);
  int d = input.size(-1);

  VLLM_DISPATCH_FLOATING_TYPES(input.scalar_type(), "gelu_new_impl", [&] {
    CPU_KERNEL_GUARD_IN(gelu_new_impl)
    activation_kernel<scalar_t, gelu_new_act, false>(
        num_tokens, d, input.data_ptr<scalar_t>(), out.data_ptr<scalar_t>());
    CPU_KERNEL_GUARD_OUT(gelu_new_impl)
  });
}

void gelu_fast(torch::Tensor& out, torch::Tensor& input) {
  int num_tokens = input.numel() / input.size(-1);
  int d = input.size(-1);

  VLLM_DISPATCH_FLOATING_TYPES(input.scalar_type(), "gelu_fast_impl", [&] {
    CPU_KERNEL_GUARD_IN(gelu_fast_impl)
    activation_kernel<scalar_t, gelu_fast_act, false>(
        num_tokens, d, input.data_ptr<scalar_t>(), out.data_ptr<scalar_t>());
    CPU_KERNEL_GUARD_OUT(gelu_fast_impl)
  });
}

void gelu_quick(torch::Tensor& out, torch::Tensor& input) {
  int num_tokens = input.numel() / input.size(-1);
  int d = input.size(-1);

  VLLM_DISPATCH_FLOATING_TYPES(input.scalar_type(), "gelu_quick_impl", [&] {
    CPU_KERNEL_GUARD_IN(gelu_quick_impl)
    activation_kernel<scalar_t, gelu_quick_act, false>(
        num_tokens, d, input.data_ptr<scalar_t>(), out.data_ptr<scalar_t>());
    CPU_KERNEL_GUARD_OUT(gelu_quick_impl)
  });
}

#if defined(__riscv_zvfbfmin)
namespace {

const uint16_t* bf16_sigmoid_table() {
  // Use Torch's BF16 sigmoid for every input bit pattern so the
  // intermediate has the same rounding as the eager two-op sequence.
  static const auto table = at::sigmoid(
      at::arange(65536, at::TensorOptions().device(at::kCPU).dtype(at::kInt))
          .to(at::kShort)
          .view(at::kBFloat16));
  return reinterpret_cast<const uint16_t*>(table.const_data_ptr<at::BFloat16>());
}

at::Tensor riscv_sigmoid_gate_mul_bf16(const at::Tensor& x,
                                       const at::Tensor& gate) {
  TORCH_CHECK(x.is_cpu() && gate.is_cpu() && x.scalar_type() == at::kBFloat16 &&
              gate.scalar_type() == at::kBFloat16 && x.dim() == 2 &&
              gate.dim() == 2 && x.size(0) == gate.size(0) &&
              (x.size(1) == gate.size(1) || gate.size(1) == 1) &&
              x.stride(1) == 1 && gate.stride(1) == 1);
  if (std::fegetround() != FE_TONEAREST) {
    return x * at::sigmoid(gate);
  }
  auto out = at::empty(x.sizes(), x.options());
  if (x.numel() == 0) return out;

  const auto* lut = bf16_sigmoid_table();
  const auto* values =
      reinterpret_cast<const __bf16*>(x.const_data_ptr<at::BFloat16>());
  const auto* gates =
      reinterpret_cast<const uint16_t*>(gate.const_data_ptr<at::BFloat16>());
  auto* dst = reinterpret_cast<__bf16*>(out.mutable_data_ptr<at::BFloat16>());
  const int64_t width = x.size(1);

  if (gate.size(1) == 1) {
    at::parallel_for(0, x.size(0), 4, [&](int64_t begin, int64_t end) {
      for (int64_t row = begin; row < end; ++row) {
        const auto* v = values + row * x.stride(0);
        const auto sigmoid_bits =
            uint32_t(lut[gates[row * gate.stride(0)]]) << 16;
        const float sigmoid = std::bit_cast<float>(sigmoid_bits);
        auto* result = dst + row * width;
        for (int64_t col = 0; col < width;) {
          const auto vl = __riscv_vsetvl_e16m2(width - col);
          const auto a = __riscv_vfwcvtbf16_f_f_v_f32m4(
              __riscv_vle16_v_bf16m2(v + col, vl), vl);
          const auto product = __riscv_vfmul_vf_f32m4(a, sigmoid, vl);
          __riscv_vse16_v_bf16m2(
              result + col, __riscv_vfncvtbf16_f_f_w_bf16m2(product, vl), vl);
          col += vl;
        }
      }
    });
    return out;
  }

  at::parallel_for(0, x.size(0), 4, [&](int64_t begin, int64_t end) {
    for (int64_t row = begin; row < end; ++row) {
      const auto* v = values + row * x.stride(0);
      const auto* g = gates + row * gate.stride(0);
      auto* result = dst + row * width;
      vllm::riscv::sigmoid_gate_bf16_row(v, g, lut, result, width);
    }
  });
  return out;
}

void riscv_sigmoid_gate_mul_bf16_inplace_(at::Tensor& x,
                                          const at::Tensor& gate) {
  TORCH_CHECK(x.is_cpu() && gate.is_cpu() &&
                  x.scalar_type() == at::kBFloat16 &&
                  gate.scalar_type() == at::kBFloat16 && x.dim() == 2 &&
                  gate.dim() == 2 && x.size(0) == gate.size(0) &&
                  (x.size(1) == gate.size(1) || gate.size(1) == 1) &&
                  x.is_contiguous() && gate.is_contiguous(),
              "riscv_sigmoid_gate_mul_bf16_inplace_ expects contiguous BF16 "
              "2D tensors");
  if (x.numel() == 0) return;
  if (std::fegetround() != FE_TONEAREST) {
    x.copy_(x * at::sigmoid(gate));
    return;
  }
  const auto* lut = bf16_sigmoid_table();
  const auto* values =
      reinterpret_cast<const __bf16*>(x.const_data_ptr<at::BFloat16>());
  const auto* gates =
      reinterpret_cast<const uint16_t*>(gate.const_data_ptr<at::BFloat16>());
  auto* dst = reinterpret_cast<__bf16*>(x.mutable_data_ptr<at::BFloat16>());
  const int64_t width = x.size(1);

  if (gate.size(1) == 1) {
    at::parallel_for(0, x.size(0), 4, [&](int64_t begin, int64_t end) {
      for (int64_t row = begin; row < end; ++row) {
        const auto* v = values + row * x.stride(0);
        const auto sigmoid_bits =
            uint32_t(lut[gates[row * gate.stride(0)]]) << 16;
        const float sigmoid = std::bit_cast<float>(sigmoid_bits);
        auto* result = dst + row * x.stride(0);
        for (int64_t col = 0; col < width;) {
          const auto vl = __riscv_vsetvl_e16m2(width - col);
          const auto a = __riscv_vfwcvtbf16_f_f_v_f32m4(
              __riscv_vle16_v_bf16m2(v + col, vl), vl);
          const auto product = __riscv_vfmul_vf_f32m4(a, sigmoid, vl);
          __riscv_vse16_v_bf16m2(
              result + col, __riscv_vfncvtbf16_f_f_w_bf16m2(product, vl), vl);
          col += vl;
        }
      }
    });
    return;
  }

  at::parallel_for(0, x.size(0), 4, [&](int64_t begin, int64_t end) {
    for (int64_t row = begin; row < end; ++row) {
      const auto* v = values + row * x.stride(0);
      const auto* g = gates + row * gate.stride(0);
      auto* result = dst + row * x.stride(0);
      vllm::riscv::sigmoid_gate_bf16_row(v, g, lut, result, width);
    }
  });
}

void riscv_add_bf16_inplace_(at::Tensor& x, const at::Tensor& y) {
  TORCH_CHECK(x.is_cpu() && y.is_cpu() &&
                  x.scalar_type() == at::kBFloat16 &&
                  y.scalar_type() == at::kBFloat16 && x.sizes() == y.sizes() &&
                  x.is_contiguous() && y.is_contiguous(),
              "riscv_add_bf16_inplace_ expects contiguous BF16 tensors of the "
              "same shape");
  if (x.numel() == 0) return;
  const int64_t rows = x.dim() == 2 ? x.size(0) : 1;
  const int64_t cols = x.numel() / rows;
  const auto* yb =
      reinterpret_cast<const uint16_t*>(y.const_data_ptr<at::BFloat16>());
  auto* xb = reinterpret_cast<uint16_t*>(x.mutable_data_ptr<at::BFloat16>());
  const bool parallel = rows >= 8;
#pragma omp parallel for if (parallel)
  for (int64_t row = 0; row < rows; ++row) {
    const uint16_t* yp = yb + row * cols;
    uint16_t* xp = xb + row * cols;
    for (int64_t col = 0; col < cols;) {
      const size_t vl = __riscv_vsetvl_e32m8(cols - col);
      const auto a = vllm::riscv::widen_moe_bf16(
          __riscv_vle16_v_u16m4(xp + col, vl), vl);
      const auto b = vllm::riscv::widen_moe_bf16(
          __riscv_vle16_v_u16m4(yp + col, vl), vl);
      const auto sum = __riscv_vfadd_vv_f32m8(a, b, vl);
      __riscv_vse16_v_u16m4(
          xp + col, __riscv_vreinterpret_v_bf16m4_u16m4(
                        __riscv_vfncvtbf16_f_f_w_bf16m4(sum, vl)),
          vl);
      col += static_cast<int64_t>(vl);
    }
  }
}

#if defined(__riscv_zvfbfwma)
at::Tensor riscv_sigmoid_gate_mul_bf16_3d(const at::Tensor& x,
                                          const at::Tensor& gate) {
  TORCH_CHECK(x.is_cpu() && gate.is_cpu() &&
                  x.scalar_type() == at::kBFloat16 &&
                  gate.scalar_type() == at::kBFloat16 && x.dim() == 2 &&
                  x.is_contiguous() && gate.dim() == 3 &&
                  gate.stride(2) == 1 && x.size(0) == gate.size(0) &&
                  x.size(1) == gate.size(1) * gate.size(2),
              "riscv_sigmoid_gate_mul_bf16_3d expects contiguous BF16 x "
              "[T, H*D] and strided gate [T, H, D]");
  if (std::fegetround() != FE_TONEAREST) {
    return x * at::sigmoid(gate.reshape(x.sizes()));
  }
  auto out = at::empty(x.sizes(), x.options());
  if (x.numel() == 0) return out;

  const auto* lut = bf16_sigmoid_table();
  const auto* values =
      reinterpret_cast<const __bf16*>(x.const_data_ptr<at::BFloat16>());
  const auto* gates =
      reinterpret_cast<const uint16_t*>(gate.const_data_ptr<at::BFloat16>());
  auto* dst = reinterpret_cast<__bf16*>(out.mutable_data_ptr<at::BFloat16>());
  const int64_t rows = x.size(0);
  const int64_t width = x.size(1);
  const int64_t heads = gate.size(1);
  const int64_t dim = gate.size(2);
  const int64_t gate_row_stride = gate.stride(0);
  const int64_t gate_head_stride = gate.stride(1);
  at::parallel_for(0, rows, 4, [&](int64_t begin, int64_t end) {
    for (int64_t row = begin; row < end; ++row) {
      for (int64_t h = 0; h < heads; ++h) {
        const int64_t offset = h * dim;
        const auto* v = values + row * width + offset;
        const auto* g = gates + row * gate_row_stride + h * gate_head_stride;
        auto* result = dst + row * width + offset;
        vllm::riscv::sigmoid_gate_bf16_row(v, g, lut, result, dim);
      }
    }
  });
  return out;
}

std::optional<at::Tensor> sigmoid_gate_project_impl(
    const at::Tensor& x, const at::Tensor& gate, const at::Tensor& packed,
    const vllm::riscv::LosslessBf16Gemv* output_lossless) {
  using vllm::riscv::kPackTile;
  constexpr int64_t kInput = 4096;
  constexpr int64_t kOutput = 2048;
  const auto dense = [](const at::Tensor& t, at::IntArrayRef shape) {
    return t.is_cpu() && t.scalar_type() == at::kBFloat16 &&
           t.sizes() == shape && t.is_contiguous();
  };
  if (!vllm::riscv::outer_m1_enabled() || at::in_parallel_region() ||
      std::fegetround() != FE_TONEAREST ||
      !dense(x, {1, kInput}) || !dense(gate, {1, kInput}) ||
      !dense(packed, {kOutput / kPackTile, kInput, kPackTile})) {
    return std::nullopt;
  }

  alignas(64) __bf16 gated[kInput];
  const auto* v = reinterpret_cast<const __bf16*>(x.const_data_ptr<at::BFloat16>());
  const auto* g = reinterpret_cast<const uint16_t*>(gate.const_data_ptr<at::BFloat16>());
  vllm::riscv::sigmoid_gate_bf16_row(v, g, bf16_sigmoid_table(), gated, kInput);

  static thread_local at::Tensor out_cache;
  if (!out_cache.defined() || out_cache.scalar_type() != x.scalar_type() ||
      out_cache.sizes() != at::IntArrayRef({1, kOutput}) ||
      out_cache.device() != x.device()) {
    out_cache = at::empty({1, kOutput}, x.options());
  }
  auto& out = out_cache;
  auto* dest = reinterpret_cast<uint16_t*>(out.mutable_data_ptr<at::BFloat16>());
  const auto* weights = reinterpret_cast<const uint16_t*>(
      packed.const_data_ptr<at::BFloat16>());
  const auto* value = reinterpret_cast<const uint16_t*>(gated);
  at::parallel_for(0, kOutput / kPackTile, 1, [&](int64_t begin, int64_t end) {
    alignas(64) float scratch[kPackTile];
    for (int64_t tile = begin; tile < end; ++tile) {
      if (output_lossless) {
        output_lossless->project_tile(value, tile * kPackTile, dest);
      } else {
        vllm::riscv::packed_outer_columns(value, weights, kInput, tile * kPackTile,
                                        kPackTile, {}, scratch, dest);
      }
    }
  });
  return out;
}

std::optional<at::Tensor> try_riscv_sigmoid_gate_project_bf16(
    const at::Tensor& x, const at::Tensor& gate, const at::Tensor& packed) {
  return sigmoid_gate_project_impl(x, gate, packed, nullptr);
}
#endif

}  // namespace

#if defined(__riscv_zvfbfwma)
std::optional<at::Tensor> vllm::riscv::attn::sigmoid_gate_project(
    const at::Tensor& x, const at::Tensor& gate, const at::Tensor& packed,
    const LosslessBf16Gemv* output_lossless) {
  return sigmoid_gate_project_impl(x, gate, packed, output_lossless);
}
#endif

TORCH_LIBRARY_FRAGMENT(_C, rvv_sigmoid_gate_ops) {
#if defined(__riscv_zvfbfwma)
  rvv_sigmoid_gate_ops.def(
      "try_riscv_sigmoid_gate_project_bf16(Tensor x, Tensor gate, Tensor packed) -> Tensor?");
  rvv_sigmoid_gate_ops.impl("try_riscv_sigmoid_gate_project_bf16",
                            c10::DispatchKey::CPU,
                            &try_riscv_sigmoid_gate_project_bf16);
#endif
  rvv_sigmoid_gate_ops.def(
      "riscv_sigmoid_gate_mul_bf16(Tensor x, Tensor gate) -> Tensor");
  rvv_sigmoid_gate_ops.impl("riscv_sigmoid_gate_mul_bf16",
                            c10::DispatchKey::CPU,
                            &riscv_sigmoid_gate_mul_bf16);
  rvv_sigmoid_gate_ops.def(
      "riscv_sigmoid_gate_mul_bf16_3d(Tensor x, Tensor gate) -> Tensor");
  rvv_sigmoid_gate_ops.impl("riscv_sigmoid_gate_mul_bf16_3d",
                            c10::DispatchKey::CPU,
                            &riscv_sigmoid_gate_mul_bf16_3d);
  rvv_sigmoid_gate_ops.def(
      "riscv_sigmoid_gate_mul_bf16_inplace_(Tensor(a!) x, Tensor gate) -> ()");
  rvv_sigmoid_gate_ops.impl("riscv_sigmoid_gate_mul_bf16_inplace_",
                            c10::DispatchKey::CPU,
                            &riscv_sigmoid_gate_mul_bf16_inplace_);
  rvv_sigmoid_gate_ops.def(
      "riscv_add_bf16_inplace_(Tensor(a!) x, Tensor y) -> ()");
  rvv_sigmoid_gate_ops.impl("riscv_add_bf16_inplace_",
                            c10::DispatchKey::CPU,
                            &riscv_add_bf16_inplace_);
}
#endif
