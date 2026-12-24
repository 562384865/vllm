#include "cpu_types.hpp"

#if defined(__riscv_zvfbfmin)
  #include "cpu/rms_norm_mixed.h"
  #if defined(__riscv_zvfbfwma)
    #include "cpu/riscv/packed_bf16.h"
    #include "cpu/riscv/qwen_decode_qkv.h"
    #include "cpu/riscv/attention_lossless.h"
  #endif

  #include <ATen/Parallel.h>
  #include <algorithm>
  #include <c10/util/SmallVector.h>
  #include <cstring>
  #include <riscv_vector.h>
  #include <torch/library.h>
#endif

namespace {
template <typename scalar_t>
void rotary_embedding_impl(
    const int64_t* __restrict__ positions,  // [batch_size, seq_len] or
                                            // [num_tokens]
    scalar_t* __restrict__ query,           /// [batch_size, seq_len, num_heads,
                                   /// head_size] or [num_tokens, num_heads,
                                   /// head_size]
    scalar_t* __restrict__ key,  // nullptr (optional) or
                                 // [batch_size, seq_len, num_kv_heads,
                                 // head_size] or [num_tokens, num_kv_heads,
                                 // head_size]
    const scalar_t* __restrict__ cos_sin_cache,  // [max_position, 2, rot_dim //
                                                 // 2]
    const int rot_dim, const int64_t query_stride, const int64_t key_stride,
    const int num_heads, const int num_kv_heads, const int head_size,
    const int num_tokens) {
  using scalar_vec_t = vec_op::vec_t<scalar_t>;
  constexpr int VEC_ELEM_NUM = scalar_vec_t::get_elem_num();

  const int embed_dim = rot_dim / 2;
  bool flag = (embed_dim % VEC_ELEM_NUM == 0);
  const int loop_upper = flag ? embed_dim : embed_dim - VEC_ELEM_NUM;

  auto compute_loop = [&](const int64_t token_head, const scalar_t* cache_ptr,
                          scalar_t* qk) {
    int j = 0;
    for (; j < loop_upper; j += VEC_ELEM_NUM) {
      const int rot_offset = j;
      const int x_index = rot_offset;
      const int y_index = embed_dim + rot_offset;

      const int64_t out_x = token_head + x_index;
      const int64_t out_y = token_head + y_index;

      const scalar_vec_t cos(cache_ptr + x_index);
      const scalar_vec_t sin(cache_ptr + y_index);

      const scalar_vec_t q_x(qk + out_x);
      const scalar_vec_t q_y(qk + out_y);

      vec_op::FP32Vec8 fp32_cos(cos);
      vec_op::FP32Vec8 fp32_sin(sin);

      vec_op::FP32Vec8 fp32_q_x(q_x);
      vec_op::FP32Vec8 fp32_q_y(q_y);

      auto out1 = fp32_q_x * fp32_cos - fp32_q_y * fp32_sin;
      scalar_vec_t(out1).save(qk + out_x);

      auto out2 = fp32_q_y * fp32_cos + fp32_q_x * fp32_sin;
      scalar_vec_t(out2).save(qk + out_y);
    }
    if (!flag) {
      for (; j < embed_dim; ++j) {
        const int x_index = j;
        const int y_index = embed_dim + j;

        const int64_t out_x = token_head + x_index;
        const int64_t out_y = token_head + y_index;

        const float fp32_cos = cache_ptr[x_index];
        const float fp32_sin = cache_ptr[y_index];

        const float fp32_q_x = qk[out_x];
        const float fp32_q_y = qk[out_y];

        qk[out_x] = fp32_q_x * fp32_cos - fp32_q_y * fp32_sin;
        qk[out_y] = fp32_q_y * fp32_cos + fp32_q_x * fp32_sin;
      }
    }
  };

#pragma omp parallel for
  for (int token_idx = 0; token_idx < num_tokens; ++token_idx) {
    int64_t pos = positions[token_idx];
    const scalar_t* cache_ptr = cos_sin_cache + pos * rot_dim;

    for (int i = 0; i < num_heads; ++i) {
      const int head_idx = i;
      const int64_t token_head =
          token_idx * query_stride + head_idx * head_size;
      compute_loop(token_head, cache_ptr, query);
    }

    if (key != nullptr) {
      for (int i = 0; i < num_kv_heads; ++i) {
        const int head_idx = i;
        const int64_t token_head =
            token_idx * key_stride + head_idx * head_size;
        compute_loop(token_head, cache_ptr, key);
      }
    }
  }
}

template <>
void rotary_embedding_impl<c10::Half>(
    const int64_t* __restrict__ positions, c10::Half* __restrict__ query,
    c10::Half* __restrict__ key, const c10::Half* __restrict__ cos_sin_cache,
    const int rot_dim, const int64_t query_stride, const int64_t key_stride,
    const int num_heads, const int num_kv_heads, const int head_size,
    const int num_tokens) {
  using scalar_vec_t = vec_op::FP16Vec8;
  constexpr int VEC_ELEM_NUM = scalar_vec_t::get_elem_num();

  const int embed_dim = rot_dim / 2;
  bool flag = (embed_dim % VEC_ELEM_NUM == 0);
  const int loop_upper = flag ? embed_dim : embed_dim - VEC_ELEM_NUM;

  auto compute_loop = [&](const int64_t token_head, const c10::Half* cache_ptr,
                          c10::Half* qk) {
    int j = 0;
    for (; j < loop_upper; j += VEC_ELEM_NUM) {
      const int rot_offset = j;
      const int x_index = rot_offset;
      const int y_index = embed_dim + rot_offset;

      const int64_t out_x = token_head + x_index;
      const int64_t out_y = token_head + y_index;

      const vec_op::FP16Vec8 cos_fp16(cache_ptr + x_index);
      const vec_op::FP16Vec8 sin_fp16(cache_ptr + y_index);
      const vec_op::FP16Vec8 q_x_fp16(qk + out_x);
      const vec_op::FP16Vec8 q_y_fp16(qk + out_y);

      const vec_op::FP32Vec8 fp32_cos(cos_fp16);
      const vec_op::FP32Vec8 fp32_sin(sin_fp16);
      const vec_op::FP32Vec8 fp32_q_x(q_x_fp16);
      const vec_op::FP32Vec8 fp32_q_y(q_y_fp16);

      auto out1 = fp32_q_x * fp32_cos - fp32_q_y * fp32_sin;
      auto out2 = fp32_q_y * fp32_cos + fp32_q_x * fp32_sin;

      vec_op::FP16Vec8(out1).save(qk + out_x);
      vec_op::FP16Vec8(out2).save(qk + out_y);
    }
    if (!flag) {
      for (; j < embed_dim; ++j) {
        const int x_index = j;
        const int y_index = embed_dim + j;

        const int64_t out_x = token_head + x_index;
        const int64_t out_y = token_head + y_index;

        const float fp32_cos = static_cast<float>(cache_ptr[x_index]);
        const float fp32_sin = static_cast<float>(cache_ptr[y_index]);
        const float fp32_q_x = static_cast<float>(qk[out_x]);
        const float fp32_q_y = static_cast<float>(qk[out_y]);

        qk[out_x] =
            static_cast<c10::Half>(fp32_q_x * fp32_cos - fp32_q_y * fp32_sin);
        qk[out_y] =
            static_cast<c10::Half>(fp32_q_y * fp32_cos + fp32_q_x * fp32_sin);
      }
    }
  };

#pragma omp parallel for
  for (int token_idx = 0; token_idx < num_tokens; ++token_idx) {
    int64_t pos = positions[token_idx];
    const c10::Half* cache_ptr = cos_sin_cache + pos * rot_dim;

    for (int i = 0; i < num_heads; ++i) {
      const int head_idx = i;
      const int64_t token_head =
          token_idx * query_stride + head_idx * head_size;
      compute_loop(token_head, cache_ptr, query);
    }

    if (key != nullptr) {
      for (int i = 0; i < num_kv_heads; ++i) {
        const int head_idx = i;
        const int64_t token_head =
            token_idx * key_stride + head_idx * head_size;
        compute_loop(token_head, cache_ptr, key);
      }
    }
  }
}

template <typename scalar_t>
void rotary_embedding_gptj_impl(
    const int64_t* __restrict__ positions,  // [batch_size, seq_len] or
                                            // [num_tokens]
    scalar_t* __restrict__ query,           /// [batch_size, seq_len, num_heads,
                                   /// head_size] or [num_tokens, num_heads,
                                   /// head_size]
    scalar_t* __restrict__ key,  // nullptr (optional) or
                                 // [batch_size, seq_len, num_kv_heads,
                                 // head_size] or [num_tokens, num_kv_heads,
                                 // head_size]
    const scalar_t* __restrict__ cos_sin_cache,  // [max_position, 2, rot_dim //
                                                 // 2]
    const int rot_dim, const int64_t query_stride, const int64_t key_stride,
    const int num_heads, const int num_kv_heads, const int head_size,
    const int num_tokens) {
  const int embed_dim = rot_dim / 2;

#pragma omp parallel for collapse(2)
  for (int token_idx = 0; token_idx < num_tokens; ++token_idx) {
    for (int i = 0; i < num_heads; ++i) {
      int64_t pos = positions[token_idx];
      const scalar_t* cache_ptr = cos_sin_cache + pos * rot_dim;
      const scalar_t* cos_cache_ptr = cache_ptr;
      const scalar_t* sin_cache_ptr = cache_ptr + embed_dim;
      const int head_idx = i;
      const int64_t token_head =
          token_idx * query_stride + head_idx * head_size;
      scalar_t* head_query = token_head + query;
      for (int j = 0; j < embed_dim; j += 1) {
        const int rot_offset = j;
        const int x_index = 2 * rot_offset;
        const int y_index = 2 * rot_offset + 1;

        const float cos = cos_cache_ptr[rot_offset];
        const float sin = sin_cache_ptr[rot_offset];

        const float x = head_query[x_index];
        const float y = head_query[y_index];

        head_query[x_index] = x * cos - y * sin;
        head_query[y_index] = y * cos + x * sin;
      }
    }
  }

  if (key == nullptr) {
    return;
  }

#pragma omp parallel for collapse(2)
  for (int token_idx = 0; token_idx < num_tokens; ++token_idx) {
    for (int i = 0; i < num_kv_heads; ++i) {
      int64_t pos = positions[token_idx];
      const scalar_t* cache_ptr = cos_sin_cache + pos * rot_dim;
      const scalar_t* cos_cache_ptr = cache_ptr;
      const scalar_t* sin_cache_ptr = cache_ptr + embed_dim;
      const int head_idx = i;
      const int64_t token_head = token_idx * key_stride + head_idx * head_size;
      scalar_t* head_key = key + token_head;
      for (int j = 0; j < embed_dim; j += 1) {
        const int rot_offset = j;
        const int x_index = 2 * rot_offset;
        const int y_index = 2 * rot_offset + 1;

        const float cos = cos_cache_ptr[rot_offset];
        const float sin = sin_cache_ptr[rot_offset];

        const float x = head_key[x_index];
        const float y = head_key[y_index];

        head_key[x_index] = x * cos - y * sin;
        head_key[y_index] = y * cos + x * sin;
      }
    }
  }
}

template <>
void rotary_embedding_gptj_impl<c10::Half>(
    const int64_t* __restrict__ positions, c10::Half* __restrict__ query,
    c10::Half* __restrict__ key, const c10::Half* __restrict__ cos_sin_cache,
    const int rot_dim, const int64_t query_stride, const int64_t key_stride,
    const int num_heads, const int num_kv_heads, const int head_size,
    const int num_tokens) {
  const int embed_dim = rot_dim / 2;

#pragma omp parallel for collapse(2)
  for (int token_idx = 0; token_idx < num_tokens; ++token_idx) {
    for (int i = 0; i < num_heads; ++i) {
      int64_t pos = positions[token_idx];
      const c10::Half* cache_ptr = cos_sin_cache + pos * rot_dim;
      const c10::Half* cos_cache_ptr = cache_ptr;
      const c10::Half* sin_cache_ptr = cache_ptr + embed_dim;
      const int head_idx = i;
      const int64_t token_head =
          token_idx * query_stride + head_idx * head_size;
      c10::Half* head_query = token_head + query;
      for (int j = 0; j < embed_dim; j += 1) {
        const int rot_offset = j;
        const int x_index = 2 * rot_offset;
        const int y_index = 2 * rot_offset + 1;

        const float cos = static_cast<float>(cos_cache_ptr[rot_offset]);
        const float sin = static_cast<float>(sin_cache_ptr[rot_offset]);

        const float x = static_cast<float>(head_query[x_index]);
        const float y = static_cast<float>(head_query[y_index]);

        head_query[x_index] = static_cast<c10::Half>(x * cos - y * sin);
        head_query[y_index] = static_cast<c10::Half>(y * cos + x * sin);
      }
    }
  }

  if (key == nullptr) {
    return;
  }

#pragma omp parallel for collapse(2)
  for (int token_idx = 0; token_idx < num_tokens; ++token_idx) {
    for (int i = 0; i < num_kv_heads; ++i) {
      int64_t pos = positions[token_idx];
      const c10::Half* cache_ptr = cos_sin_cache + pos * rot_dim;
      const c10::Half* cos_cache_ptr = cache_ptr;
      const c10::Half* sin_cache_ptr = cache_ptr + embed_dim;
      const int head_idx = i;
      const int64_t token_head = token_idx * key_stride + head_idx * head_size;
      c10::Half* head_key = key + token_head;
      for (int j = 0; j < embed_dim; j += 1) {
        const int rot_offset = j;
        const int x_index = 2 * rot_offset;
        const int y_index = 2 * rot_offset + 1;

        const float cos = static_cast<float>(cos_cache_ptr[rot_offset]);
        const float sin = static_cast<float>(sin_cache_ptr[rot_offset]);

        const float x = static_cast<float>(head_key[x_index]);
        const float y = static_cast<float>(head_key[y_index]);

        head_key[x_index] = static_cast<c10::Half>(x * cos - y * sin);
        head_key[y_index] = static_cast<c10::Half>(y * cos + x * sin);
      }
    }
  }
}
};  // namespace

void rotary_embedding(torch::Tensor& positions, torch::Tensor& query,
                      std::optional<torch::Tensor> key, int64_t head_size,
                      torch::Tensor& cos_sin_cache, bool is_neox,
                      int64_t rope_dim_offset, bool inverse) {
  TORCH_CHECK(rope_dim_offset == 0,
              "rope_dim_offset != 0 is not supported on CPU");
  TORCH_CHECK(!inverse, "inverse rotary embedding is not supported on CPU");

  int num_tokens = positions.numel();
  int rot_dim = cos_sin_cache.size(1);
  int num_heads = query.size(-1) / head_size;
  int num_kv_heads = key.has_value() ? key->size(-1) / head_size : num_heads;
  int64_t key_stride = key.has_value() ? key->stride(-2) : 0;
  int64_t query_stride = query.stride(-2);

  VLLM_DISPATCH_FLOATING_TYPES(
      query.scalar_type(), "rotary_embedding_impl", [&] {
        CPU_KERNEL_GUARD_IN(rotary_embedding_impl)
        if (is_neox) {
          rotary_embedding_impl(
              positions.data_ptr<int64_t>(), query.data_ptr<scalar_t>(),
              key.has_value() ? key->data_ptr<scalar_t>() : nullptr,
              cos_sin_cache.data_ptr<scalar_t>(), rot_dim, query_stride,
              key_stride, num_heads, num_kv_heads, head_size, num_tokens);
        } else {
          rotary_embedding_gptj_impl(
              positions.data_ptr<int64_t>(), query.data_ptr<scalar_t>(),
              key.has_value() ? key->data_ptr<scalar_t>() : nullptr,
              cos_sin_cache.data_ptr<scalar_t>(), rot_dim, query_stride,
              key_stride, num_heads, num_kv_heads, head_size, num_tokens);
        }

        CPU_KERNEL_GUARD_OUT(rotary_embedding_impl)
      });
}

#if defined(__riscv_zvfbfmin)
namespace {

vfloat32m4_t bf16_product(vfloat32m4_t a, vfloat32m4_t b, size_t vl) {
  const auto product = __riscv_vfmul_vv_f32m4(a, b, vl);
  return __riscv_vfwcvtbf16_f_f_v_f32m4(
      __riscv_vfncvtbf16_f_f_w_bf16m2(product, vl), vl);
}

void rotate_bf16_row(const __bf16* src, __bf16* dst, int64_t width,
                     int64_t head_size, int64_t half, const __bf16* cos_sin) {
  for (int64_t head = 0; head < width; head += head_size) {
    const auto* x = src + head;
    auto* y = dst + head;
    for (int64_t col = 0; col < half;) {
      const auto vl = __riscv_vsetvl_e32m4(half - col);
      const auto cos = __riscv_vfwcvtbf16_f_f_v_f32m4(
          __riscv_vle16_v_bf16m2(cos_sin + col, vl), vl);
      const auto sin = __riscv_vfwcvtbf16_f_f_v_f32m4(
          __riscv_vle16_v_bf16m2(cos_sin + half + col, vl), vl);
      const auto a = __riscv_vfwcvtbf16_f_f_v_f32m4(
          __riscv_vle16_v_bf16m2(x + col, vl), vl);
      const auto b = __riscv_vfwcvtbf16_f_f_v_f32m4(
          __riscv_vle16_v_bf16m2(x + half + col, vl), vl);
      // The native Torch path rounds the products before adding or subtracting.
      const auto first = __riscv_vfsub_vv_f32m4(bf16_product(a, cos, vl),
                                                bf16_product(b, sin, vl), vl);
      const auto second = __riscv_vfadd_vv_f32m4(bf16_product(b, cos, vl),
                                                 bf16_product(a, sin, vl), vl);
      __riscv_vse16_v_bf16m2(y + col,
                             __riscv_vfncvtbf16_f_f_w_bf16m2(first, vl), vl);
      __riscv_vse16_v_bf16m2(y + half + col,
                             __riscv_vfncvtbf16_f_f_w_bf16m2(second, vl), vl);
      col += vl;
    }
    std::memcpy(y + 2 * half, x + 2 * half,
                (head_size - 2 * half) * sizeof(__bf16));
  }
}

void normalize_rotate_qwen_head(const c10::BFloat16* input, __bf16* output,
                                const float* scale, float epsilon,
                                int64_t head_size, int64_t half,
                                const __bf16* cos_sin) {
  alignas(64) c10::BFloat16 normalized[512];
  vllm::cpu::rms_norm_mixed_row(normalized, input, scale, epsilon, head_size);
  rotate_bf16_row(reinterpret_cast<const __bf16*>(normalized), output,
                  head_size, head_size, half, cos_sin);
}

class MropeRows {
 public:
  MropeRows(const at::Tensor& positions, const at::Tensor& cache,
            at::IntArrayRef sections, bool interleaved)
      : positions_(positions), cache_(cache), half_(cache.size(1) / 2) {
    const auto half = half_;
    if (positions.dim() == 2) {
      TORCH_CHECK(
          sections.size() == 3 &&
          std::all_of(sections.begin(), sections.end(),
                      [half](int64_t s) { return s >= 0 && s <= half; }) &&
          sections[0] + sections[1] + sections[2] == half);
      for (int64_t col = 0; col < half; ++col) {
        if (interleaved) {
          const auto axis = col % 3;
          axes_.push_back(axis != 0 && col / 3 < sections[axis] ? axis : 0);
        } else {
          axes_.push_back(col < sections[0]                 ? 0
                         : col < sections[0] + sections[1] ? 1
                                                           : 2);
        }
      }
    }
  }

  const __bf16* gather(int64_t token, c10::SmallVector<__bf16, 256>& terms) const {
    const auto* base = row(token, 0);
    if (positions_.dim() == 1) return base;
    const __bf16* rows[] = {base, row(token, 1), row(token, 2)};
    if (rows[0] == rows[1] && rows[0] == rows[2]) return base;
    terms.resize(2 * half_);
    for (int64_t col = 0; col < half_; ++col) {
      terms[col] = rows[axes_[col]][col];
      terms[half_ + col] = rows[axes_[col]][half_ + col];
    }
    return terms.data();
  }

 private:
  const __bf16* row(int64_t token, int axis) const {
    const int64_t axis_offset = positions_.dim() == 2 ? axis * positions_.stride(0) : 0;
    int64_t index = positions_.const_data_ptr<int64_t>()[
        token * positions_.stride(-1) + axis_offset];
    if (index < 0) index += cache_.size(0);
    TORCH_CHECK_INDEX(index >= 0 && index < cache_.size(0),
                      "MRoPE position is out of range");
    return reinterpret_cast<const __bf16*>(cache_.const_data_ptr()) +
           index * cache_.stride(0);
  }

  const at::Tensor& positions_;
  const at::Tensor& cache_;
  int64_t half_;
  c10::SmallVector<int, 128> axes_;
};

std::tuple<at::Tensor, at::Tensor> riscv_mrope_bf16(
    const at::Tensor& positions, const at::Tensor& query, const at::Tensor& key,
    const at::Tensor& cache, int64_t head_size, at::IntArrayRef sections,
    bool interleaved) {
  TORCH_CHECK(positions.is_cpu() && positions.scalar_type() == at::kLong &&
              (positions.dim() == 1 ||
               (positions.dim() == 2 && positions.size(0) == 3)));
  const int64_t tokens = positions.size(-1);
  const auto row_layout = [&](const at::Tensor& t) {
    return t.is_cpu() && t.scalar_type() == at::kBFloat16 && t.dim() == 2 &&
           t.stride(1) == 1;
  };
  TORCH_CHECK(head_size > 0 && row_layout(query) && row_layout(key) &&
              query.size(0) == tokens && key.size(0) == tokens &&
              query.size(1) % head_size == 0 && key.size(1) % head_size == 0);
  TORCH_CHECK(row_layout(cache) && cache.size(1) > 0 &&
              cache.size(1) <= head_size && cache.size(1) % 2 == 0);
  const int64_t half = cache.size(1) / 2;
  const MropeRows rows(positions, cache, sections, interleaved);

  auto q_out = at::empty(query.sizes(), query.options());
  auto k_out = at::empty(key.sizes(), key.options());
  const auto* q = reinterpret_cast<const __bf16*>(query.const_data_ptr());
  const auto* k = reinterpret_cast<const __bf16*>(key.const_data_ptr());
  auto* q_dst = reinterpret_cast<__bf16*>(q_out.mutable_data_ptr());
  auto* k_dst = reinterpret_cast<__bf16*>(k_out.mutable_data_ptr());
  at::parallel_for(0, tokens, 8, [&](int64_t begin, int64_t end) {
    c10::SmallVector<__bf16, 256> terms;
    for (int64_t token = begin; token < end; ++token) {
      const auto* cos_sin = rows.gather(token, terms);
      rotate_bf16_row(q + token * query.stride(0),
                      q_dst + token * query.size(1), query.size(1), head_size,
                      half, cos_sin);
      rotate_bf16_row(k + token * key.stride(0), k_dst + token * key.size(1),
                      key.size(1), head_size, half, cos_sin);
    }
  });
  return {q_out, k_out};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor>
riscv_qwen_decode_qkv_bf16(
    const at::Tensor& qkv, const at::Tensor& positions, const at::Tensor& cache,
    const at::Tensor& q_weight, const at::Tensor& k_weight, int64_t q_heads,
    int64_t kv_heads, double epsilon, at::IntArrayRef sections, bool interleaved) {
  const int64_t head_size = q_weight.numel();
  const auto valid_norm = [&](const at::Tensor& weight) {
    return weight.is_cpu() && weight.scalar_type() == at::kFloat &&
           weight.dim() == 1 && weight.numel() == head_size && weight.is_contiguous();
  };
  TORCH_CHECK(qkv.is_cpu() && qkv.scalar_type() == at::kBFloat16 &&
              qkv.dim() == 2 && qkv.size(0) == 1 && qkv.is_contiguous());
  TORCH_CHECK(head_size > 0 && head_size <= 512 && head_size % 8 == 0 &&
              valid_norm(q_weight) && valid_norm(k_weight));
  TORCH_CHECK(q_heads > 0 && kv_heads > 0 &&
              q_heads <= qkv.size(1) / 2 / head_size &&
              kv_heads <= (qkv.size(1) / 2 / head_size - q_heads) &&
              qkv.size(1) == (q_heads + kv_heads) * 2 * head_size);
  TORCH_CHECK(positions.is_cpu() && positions.scalar_type() == at::kLong &&
              (positions.sizes() == at::IntArrayRef({1}) ||
               positions.sizes() == at::IntArrayRef({3, 1})));
  TORCH_CHECK(cache.is_cpu() && cache.scalar_type() == at::kBFloat16 &&
              cache.dim() == 2 && cache.stride(1) == 1 &&
              cache.size(1) > 0 && cache.size(1) <= head_size &&
              cache.size(1) % 2 == 0);
  const int64_t q_width = q_heads * head_size;
  const int64_t kv_width = kv_heads * head_size;
  auto q = at::empty({1, q_width}, qkv.options());
  auto k = at::empty({1, kv_width}, qkv.options());
  auto gate = at::empty({1, q_width}, qkv.options());
  const int64_t half = cache.size(1) / 2;
  c10::SmallVector<__bf16, 256> terms;
  const MropeRows rows(positions, cache, sections, interleaved);
  const __bf16* cos_sin = rows.gather(0, terms);
  const auto* input = qkv.const_data_ptr<c10::BFloat16>();
  auto* q_dst = reinterpret_cast<__bf16*>(q.mutable_data_ptr());
  auto* k_dst = reinterpret_cast<__bf16*>(k.mutable_data_ptr());
  auto* gate_dst = gate.data_ptr<c10::BFloat16>();
  const auto* q_scale = q_weight.const_data_ptr<float>();
  const auto* k_scale = k_weight.const_data_ptr<float>();
  at::parallel_for(0, q_heads + kv_heads, 1, [&](int64_t begin, int64_t end) {
    for (int64_t head = begin; head < end; ++head) {
      const bool query = head < q_heads;
      const int64_t col = query ? head * head_size : (head - q_heads) * head_size;
      const auto* src = query ? input + 2 * col : input + 2 * q_width + col;
      normalize_rotate_qwen_head(src, (query ? q_dst : k_dst) + col,
                                 query ? q_scale : k_scale, epsilon,
                                 head_size, half, cos_sin);
      if (query) std::memcpy(gate_dst + col, src + head_size, head_size * sizeof(*src));
    }
  });
  return {q, k, qkv.narrow(1, 2 * q_width + kv_width, kv_width), gate};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor>
riscv_qwen_prefill_qkv_bf16(
    const at::Tensor& qkv, const at::Tensor& positions, const at::Tensor& cache,
    const at::Tensor& q_weight, const at::Tensor& k_weight, int64_t q_heads,
    int64_t kv_heads, double epsilon, at::IntArrayRef sections, bool interleaved) {
  const int64_t head_size = q_weight.numel();
  const auto valid_norm = [&](const at::Tensor& weight) {
    return weight.is_cpu() && weight.scalar_type() == at::kFloat &&
           weight.dim() == 1 && weight.numel() == head_size &&
           weight.is_contiguous();
  };
  TORCH_CHECK(qkv.is_cpu() && qkv.scalar_type() == at::kBFloat16 &&
              qkv.dim() == 2 && qkv.size(0) > 0 && qkv.is_contiguous());
  const int64_t tokens = qkv.size(0);
  TORCH_CHECK(head_size > 0 && head_size <= 512 && head_size % 8 == 0 &&
              valid_norm(q_weight) && valid_norm(k_weight));
  TORCH_CHECK(q_heads > 0 && kv_heads > 0 &&
              q_heads <= qkv.size(1) / 2 / head_size &&
              kv_heads <= (qkv.size(1) / 2 / head_size - q_heads) &&
              qkv.size(1) == (q_heads + kv_heads) * 2 * head_size);
  TORCH_CHECK(positions.is_cpu() && positions.scalar_type() == at::kLong &&
              ((positions.dim() == 1 && positions.size(0) == tokens) ||
               (positions.dim() == 2 && positions.size(0) == 3 &&
                positions.size(1) == tokens)));
  TORCH_CHECK(cache.is_cpu() && cache.scalar_type() == at::kBFloat16 &&
              cache.dim() == 2 && cache.stride(1) == 1 &&
              cache.size(1) > 0 && cache.size(1) <= head_size &&
              cache.size(1) % 2 == 0);
  const int64_t q_width = q_heads * head_size;
  const int64_t kv_width = kv_heads * head_size;
  auto q = at::empty({tokens, q_width}, qkv.options());
  auto k = at::empty({tokens, kv_width}, qkv.options());
  auto gate = qkv.as_strided(
      {tokens, q_heads, head_size},
      {qkv.stride(0), 2 * head_size, 1}, head_size);
  const int64_t half = cache.size(1) / 2;
  const MropeRows rows(positions, cache, sections, interleaved);
  const auto* input =
      reinterpret_cast<const c10::BFloat16*>(qkv.const_data_ptr());
  auto* q_dst = reinterpret_cast<__bf16*>(q.mutable_data_ptr());
  auto* k_dst = reinterpret_cast<__bf16*>(k.mutable_data_ptr());
  const auto* q_scale = q_weight.const_data_ptr<float>();
  const auto* k_scale = k_weight.const_data_ptr<float>();
  const int64_t qkv_stride0 = qkv.stride(0);
  at::parallel_for(0, tokens, 1, [&](int64_t begin, int64_t end) {
    c10::SmallVector<__bf16, 256> terms;
    for (int64_t token = begin; token < end; ++token) {
      const auto* cos_sin = rows.gather(token, terms);
      const auto* tok_input = input + token * qkv_stride0;
      auto* q_row = q_dst + token * q_width;
      auto* k_row = k_dst + token * kv_width;
      for (int64_t head = 0; head < q_heads; ++head) {
        const int64_t col = head * head_size;
        normalize_rotate_qwen_head(tok_input + 2 * col, q_row + col, q_scale,
                                   epsilon, head_size, half, cos_sin);
      }
      for (int64_t head = 0; head < kv_heads; ++head) {
        const int64_t col = head * head_size;
        normalize_rotate_qwen_head(tok_input + 2 * q_width + col, k_row + col,
                                   k_scale, epsilon, head_size, half, cos_sin);
      }
    }
  });
  return {q, k, qkv.narrow(1, 2 * q_width + kv_width, kv_width), gate};
}

#if defined(__riscv_zvfbfwma)
using OptionalQkv = std::tuple<std::optional<at::Tensor>, std::optional<at::Tensor>,
                               std::optional<at::Tensor>, std::optional<at::Tensor>>;

OptionalQkv project_decode_qkv_impl(
    const at::Tensor& hidden, const at::Tensor& packed, const at::Tensor& positions,
    const at::Tensor& cache, const at::Tensor& q_weight, const at::Tensor& k_weight,
    double epsilon, at::IntArrayRef sections, bool interleaved,
    const vllm::riscv::LosslessBf16Gemv* qkv_lossless) {
  namespace qkv = vllm::riscv::qwen_decode_qkv;
  constexpr int64_t kHidden = 2048;
  static_assert(qkv::kTile == vllm::riscv::kPackTile);
  const auto dense = [](const at::Tensor& tensor, at::IntArrayRef shape,
                        at::ScalarType dtype) {
    return tensor.is_cpu() && tensor.scalar_type() == dtype &&
           tensor.sizes() == shape && tensor.is_contiguous();
  };
  if (!vllm::riscv::outer_m1_enabled() || at::get_num_threads() != qkv::kThreads ||
      at::in_parallel_region() || !dense(hidden, {1, kHidden}, at::kBFloat16) ||
      !dense(packed, {qkv::kTotalWidth / qkv::kTile, kHidden, qkv::kTile},
             at::kBFloat16) ||
      !dense(q_weight, {qkv::kHeadSize}, at::kFloat) ||
      !dense(k_weight, {qkv::kHeadSize}, at::kFloat) ||
      !positions.is_cpu() || positions.scalar_type() != at::kLong ||
      (positions.sizes() != at::IntArrayRef({1}) &&
       positions.sizes() != at::IntArrayRef({3, 1})) ||
      !cache.is_cpu() || cache.scalar_type() != at::kBFloat16 || cache.dim() != 2 ||
      cache.stride(1) != 1 || cache.size(1) <= 0 || cache.size(1) > qkv::kHeadSize ||
      cache.size(1) % 2 != 0) {
    return {};
  }

  static thread_local at::Tensor q_cache;
  static thread_local at::Tensor k_cache;
  static thread_local at::Tensor v_cache;
  static thread_local at::Tensor gate_cache;
  auto cached = [&](at::Tensor& slot, at::IntArrayRef shape) -> at::Tensor& {
    if (!slot.defined() || slot.scalar_type() != hidden.scalar_type() ||
        slot.sizes() != shape || slot.device() != hidden.device()) {
      slot = at::empty(shape, hidden.options());
    }
    return slot;
  };
  auto& q = cached(q_cache, {1, qkv::kQWidth});
  auto& k = cached(k_cache, {1, qkv::kKVWidth});
  auto& v = cached(v_cache, {1, qkv::kKVWidth});
  auto& gate = cached(gate_cache, {1, qkv::kQWidth});
  c10::SmallVector<__bf16, 256> terms;
  const MropeRows rows(positions, cache, sections, interleaved);
  const auto* cos_sin = rows.gather(0, terms);
  const int64_t half = cache.size(1) / 2;
  using bf16 = c10::BFloat16;
  const auto* input = reinterpret_cast<const uint16_t*>(hidden.const_data_ptr<bf16>());
  const auto* weight = reinterpret_cast<const uint16_t*>(packed.const_data_ptr<bf16>());
  const auto* q_scale = q_weight.const_data_ptr<float>();
  const auto* k_scale = k_weight.const_data_ptr<float>();
  auto* q_dst = q.data_ptr<bf16>();
  auto* k_dst = k.data_ptr<bf16>();
  auto* v_dst = v.data_ptr<bf16>();
  auto* gate_dst = gate.data_ptr<bf16>();
  at::parallel_for(0, qkv::kThreads, 1, [&](int64_t begin, int64_t end) {
    alignas(64) float scratch[qkv::kTile];
    const auto project = [&](int col, bf16* dst) {
      if (qkv_lossless) {
        qkv_lossless->project_tile_to(input, col, reinterpret_cast<uint16_t*>(dst));
      } else {
        vllm::riscv::packed_outer_columns(input, weight + col * kHidden, kHidden,
            0, qkv::kTile, {}, scratch, reinterpret_cast<uint16_t*>(dst));
      }
    };
    const auto normalize_rotate = [&](const bf16* src, bf16* dst, bool query) {
      normalize_rotate_qwen_head(src, reinterpret_cast<__bf16*>(dst),
          query ? q_scale : k_scale, epsilon, qkv::kHeadSize, half, cos_sin);
    };
    const auto project32 = [&](int col, bf16* dst) {
      qkv_lossless->project_tile32_to(input, col,
                                      reinterpret_cast<uint16_t*>(dst));
    };
    for (int64_t worker = begin; worker < end; ++worker) {
      if (qkv_lossless) {
        qkv::run_worker_lossless(worker, project, project32, normalize_rotate,
                                 q_dst, k_dst, v_dst, gate_dst);
      } else {
        qkv::run_worker(worker, project, normalize_rotate, q_dst, k_dst, v_dst,
                        gate_dst);
      }
    }
  });
  return {q, k, v, gate};
}

OptionalQkv try_riscv_qwen_project_decode_qkv_bf16(
    const at::Tensor& hidden, const at::Tensor& packed, const at::Tensor& positions,
    const at::Tensor& cache, const at::Tensor& q_weight, const at::Tensor& k_weight,
    double epsilon, at::IntArrayRef sections, bool interleaved) {
  return project_decode_qkv_impl(hidden, packed, positions, cache, q_weight,
                                 k_weight, epsilon, sections, interleaved, nullptr);
}
#endif

}  // namespace

#if defined(__riscv_zvfbfwma)
vllm::riscv::attn::OptionalQkv vllm::riscv::attn::project_decode_qkv(
    const at::Tensor& hidden, const at::Tensor& packed, const at::Tensor& positions,
    const at::Tensor& cache, const at::Tensor& q_weight, const at::Tensor& k_weight,
    double epsilon, at::IntArrayRef sections, bool interleaved,
    const LosslessBf16Gemv* qkv_lossless) {
  return project_decode_qkv_impl(hidden, packed, positions, cache, q_weight,
                                 k_weight, epsilon, sections, interleaved,
                                 qkv_lossless);
}
#endif

TORCH_LIBRARY_FRAGMENT(_C, rvv_mrope_ops) {
#if defined(__riscv_zvfbfwma)
  rvv_mrope_ops.def(
      "try_riscv_qwen_project_decode_qkv_bf16(Tensor hidden, Tensor packed, "
      "Tensor positions, Tensor cache, Tensor q_weight, Tensor k_weight, "
      "float epsilon, int[] sections, bool interleaved) -> (Tensor?, Tensor?, Tensor?, Tensor?)");
  rvv_mrope_ops.impl("try_riscv_qwen_project_decode_qkv_bf16", c10::DispatchKey::CPU,
                     &try_riscv_qwen_project_decode_qkv_bf16);
#endif
  rvv_mrope_ops.def(
      "riscv_qwen_decode_qkv_bf16(Tensor(a) qkv, Tensor positions, Tensor cache, "
      "Tensor q_weight, Tensor k_weight, int q_heads, int kv_heads, float epsilon, "
      "int[] sections, bool interleaved) -> (Tensor, Tensor, Tensor(a), Tensor)");
  rvv_mrope_ops.impl("riscv_qwen_decode_qkv_bf16", c10::DispatchKey::CPU,
                     &riscv_qwen_decode_qkv_bf16);
  rvv_mrope_ops.def(
      "riscv_qwen_prefill_qkv_bf16(Tensor(a) qkv, Tensor positions, Tensor cache, "
      "Tensor q_weight, Tensor k_weight, int q_heads, int kv_heads, float epsilon, "
      "int[] sections, bool interleaved) -> (Tensor, Tensor, Tensor(a), Tensor)");
  rvv_mrope_ops.impl("riscv_qwen_prefill_qkv_bf16", c10::DispatchKey::CPU,
                     &riscv_qwen_prefill_qkv_bf16);
  rvv_mrope_ops.def(
      "riscv_mrope_bf16(Tensor positions, Tensor query, Tensor key, "
      "Tensor cache, int head_size, int[] sections, bool interleaved) "
      "-> (Tensor, Tensor)");
  rvv_mrope_ops.impl("riscv_mrope_bf16", c10::DispatchKey::CPU,
                     &riscv_mrope_bf16);
}
#endif
