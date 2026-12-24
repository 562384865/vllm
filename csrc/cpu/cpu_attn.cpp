#include "cpu_attn_dispatch_generated.h"

#if defined(__riscv_zvfbfwma)
#include <vector>
#include <ATen/core/dispatch/Dispatcher.h>
#include <torch/library.h>
#include "cpu/riscv/attention_lossless.h"
#endif

// Runtime check for AMX-FP8, implemented in cpu_isa.cpp.
extern bool runtime_has_amx_fp8();

// Maps kv_cache_dtype string to Fp8KVCacheDataType enum.
// "auto" -> kAuto(0); "fp8"/"fp8_e4m3" -> kFp8E4M3; "fp8_e5m2" -> kFp8E5M2.
static inline cpu_attention::Fp8KVCacheDataType parse_fp8_kv_dtype(
    const std::string& kv_cache_dtype) {
  if (kv_cache_dtype == "fp8_e5m2")
    return cpu_attention::Fp8KVCacheDataType::kFp8E5M2;
  if (kv_cache_dtype == "fp8_e4m3" || kv_cache_dtype == "fp8")
    return cpu_attention::Fp8KVCacheDataType::kFp8E4M3;
  return cpu_attention::Fp8KVCacheDataType::kAuto;
}

bool cpu_attn_has_isa(const std::string& isa) {
  if (isa == "rvv") {
#if defined(__riscv) && defined(__riscv_v_min_vlen) && \
    (__riscv_v_min_vlen == 128 || __riscv_v_min_vlen == 256)
    return true;
#else
    return false;
#endif
  }
  if (isa == "amx_fp8") {
#ifdef CPU_CAPABILITY_AMXFP8
    // Guard with runtime CPUID check: the binary may be compiled with
    // -mamx-fp8 (CPU_CAPABILITY_AMXFP8 defined) but run on a CPU that
    // has AMX-BF16 without AMX-FP8 (e.g. Sapphire Rapids, Emerald Rapids).
    return runtime_has_amx_fp8();
#else
    return false;
#endif
  }
  return false;
}

torch::Tensor get_scheduler_metadata(
    const int64_t num_req, const int64_t num_heads_q,
    const int64_t num_heads_kv, const int64_t head_dim,
    const torch::Tensor& seq_lens, at::ScalarType dtype,
    const torch::Tensor& query_start_loc, const bool causal,
    const int64_t window_size, const std::string& isa_hint,
    const bool enable_kv_split,
    const std::optional<torch::Tensor>& dynamic_causal,
    const std::string& kv_cache_dtype) {
  cpu_attention::ISA isa;
  if (isa_hint == "amx") {
    isa = cpu_attention::ISA::AMX;
  } else if (isa_hint == "amx_fp8") {
    isa = cpu_attention::ISA::AMX_FP8;
  } else if (isa_hint == "vec") {
    isa = cpu_attention::ISA::VEC;
  } else if (isa_hint == "vec16") {
    isa = cpu_attention::ISA::VEC16;
  } else if (isa_hint == "neon") {
    isa = cpu_attention::ISA::NEON;
  } else if (isa_hint == "vxe") {
    isa = cpu_attention::ISA::VXE;
  } else if (isa_hint == "rvv") {
    isa = cpu_attention::ISA::RVV;
  } else if (isa_hint == "vsx") {
    isa = cpu_attention::ISA::VSX;
  } else {
    TORCH_CHECK(false, "Unsupported CPU attention ISA hint: " + isa_hint);
  }

  cpu_attention::AttentionScheduler::ScheduleInput input;
  input.num_reqs = num_req;
  input.num_heads_q = num_heads_q;
  input.num_heads_kv = num_heads_kv;
  input.head_dim = head_dim;
  input.query_start_loc = query_start_loc.data_ptr<int32_t>();
  input.seq_lens = seq_lens.data_ptr<int32_t>();

  input.sliding_window_size = window_size;
  input.causal = causal;
  input.isa = isa;
  input.enable_kv_split = enable_kv_split;
  input.dynamic_causal = dynamic_causal.has_value()
                             ? dynamic_causal->data_ptr<int32_t>()
                             : nullptr;

  const int64_t kv_cache_idx =
      static_cast<int64_t>(parse_fp8_kv_dtype(kv_cache_dtype));
  VLLM_DISPATCH_FLOATING_TYPES(dtype, "get_scheduler_metadata", [&]() {
    CPU_ATTN_DISPATCH(head_dim, isa, kv_cache_idx, [&]() {
      input.elem_size = sizeof(attn_impl::kv_cache_t);
      input.q_buffer_elem_size = sizeof(attn_impl::q_buffer_t);
      input.logits_buffer_elem_size = sizeof(attn_impl::logits_buffer_t);
      input.output_buffer_elem_size =
          sizeof(attn_impl::partial_output_buffer_t);
      input.max_num_q_per_iter = attn_impl::MaxQHeadNumPerIteration;
      input.kv_block_alignment = attn_impl::BlockSizeAlignment;
    });
  });

  cpu_attention::AttentionScheduler scheduler;
  torch::Tensor metadata = scheduler.schedule(input);
  return metadata;
}

void cpu_attn_reshape_and_cache(
    const torch::Tensor& key,    // [token_num, head_num, head_size]
    const torch::Tensor& value,  // [token_num, head_num, head_size]
    torch::Tensor&
        key_cache,  // [num_blocks, num_kv_heads, block_size, head_size]
    torch::Tensor&
        value_cache,  // [num_blocks, num_kv_heads, block_size, head_size]
    const torch::Tensor& slot_mapping, const std::string& isa,
    const double k_scale = 1.0, const double v_scale = 1.0,
    const std::string& kv_cache_dtype = "auto") {
  TORCH_CHECK_EQ(key.dim(), 3);
  TORCH_CHECK_EQ(value.dim(), 3);
  TORCH_CHECK_EQ(key_cache.dim(), 4);
  TORCH_CHECK_EQ(value_cache.dim(), 4);
  TORCH_CHECK_EQ(key.stride(2), 1);
  TORCH_CHECK_EQ(value.stride(2), 1);

  const int64_t kv_cache_idx =
      static_cast<int64_t>(parse_fp8_kv_dtype(kv_cache_dtype));
  const bool is_fp8 = (kv_cache_idx != 0);

  if (is_fp8) {
    TORCH_CHECK(key_cache.scalar_type() == at::ScalarType::Byte,
                "key_cache must be uint8 for FP8 path");
    TORCH_CHECK(value_cache.scalar_type() == at::ScalarType::Byte,
                "value_cache must be uint8 for FP8 path");
    TORCH_CHECK(k_scale > 0, "k_scale must be positive for FP8 path");
    TORCH_CHECK(v_scale > 0, "v_scale must be positive for FP8 path");
  }

  const float k_inv = is_fp8 ? 1.0f / static_cast<float>(k_scale) : 0.0f;
  const float v_inv = is_fp8 ? 1.0f / static_cast<float>(v_scale) : 0.0f;

  const int64_t token_num = key.size(0);
  const int64_t head_num = key.size(1);
  const int64_t head_dim = key.size(2);
  const int64_t num_blocks = key_cache.size(0);
  const int64_t num_blocks_stride = key_cache.stride(0);
  const int64_t cache_head_num_stride = key_cache.stride(1);
  const int64_t block_size = key_cache.size(2);
  const int64_t block_size_stride = key_cache.stride(2);

  cpu_attention::ISA isa_tag = [&]() {
    if (isa == "amx") {
      return cpu_attention::ISA::AMX;
    } else if (isa == "amx_fp8") {
      return cpu_attention::ISA::AMX_FP8;
    } else if (isa == "vec") {
      return cpu_attention::ISA::VEC;
    } else if (isa == "vec16") {
      return cpu_attention::ISA::VEC16;
    } else if (isa == "neon") {
      return cpu_attention::ISA::NEON;
    } else if (isa == "vxe") {
      return cpu_attention::ISA::VXE;
    } else if (isa == "rvv") {
      return cpu_attention::ISA::RVV;
    } else if (isa == "vsx") {
      return cpu_attention::ISA::VSX;
    } else {
      TORCH_CHECK(false, "Invalid ISA type: " + isa);
    }
  }();

  if (is_fp8) {
    TORCH_CHECK(isa_tag == cpu_attention::ISA::AMX ||
                    isa_tag == cpu_attention::ISA::AMX_FP8 ||
                    isa_tag == cpu_attention::ISA::VEC,
                "FP8 KV cache is only supported on x86 (AMX_FP8/AMX/VEC) ISA");
  }

  VLLM_DISPATCH_FLOATING_TYPES(
      key.scalar_type(), "cpu_attn_reshape_and_cache", [&]() {
        CPU_ATTN_DISPATCH(head_dim, isa_tag, kv_cache_idx, [&]() {
          using kv_t = typename attn_impl::kv_cache_t;
          attn_impl::reshape_and_cache(
              key.data_ptr<scalar_t>(), value.data_ptr<scalar_t>(),
              reinterpret_cast<kv_t*>(key_cache.data_ptr()),
              reinterpret_cast<kv_t*>(value_cache.data_ptr()),
              slot_mapping.data_ptr<int64_t>(), token_num, key.stride(0),
              value.stride(0), head_num, key.stride(1), value.stride(1),
              num_blocks, num_blocks_stride, cache_head_num_stride, block_size,
              block_size_stride, k_inv, v_inv);
        });
      });
}

void cpu_attention_with_kv_cache(
    const torch::Tensor& query,  // [num_tokens, num_heads, head_size]
    const torch::Tensor&
        key_cache,  // [num_blocks, num_kv_heads, block_size, head_size]
    const torch::Tensor&
        value_cache,        // [num_blocks, num_kv_heads, block_size, head_size]
    torch::Tensor& output,  // [num_tokens, num_heads, head_size]
    const torch::Tensor& query_start_loc,  // [num_tokens + 1]
    const torch::Tensor& seq_lens,         // [num_tokens]
    const double scale, const bool causal,
    const std::optional<torch::Tensor>& alibi_slopes,  // [num_heads]
    const int64_t sliding_window,
    const torch::Tensor& block_table,  // [num_tokens, max_block_num]
    const double softcap, const torch::Tensor& scheduler_metadata,
    const std::optional<torch::Tensor>& s_aux,           // [num_heads]
    const std::optional<torch::Tensor>& dynamic_causal,  // [num_reqs]
    const double k_scale = 1.0, const double v_scale = 1.0,
    const std::string& kv_cache_dtype = "auto") {
  TORCH_CHECK_EQ(query.dim(), 3);
  TORCH_CHECK_EQ(query.stride(2), 1);
  TORCH_CHECK_EQ(key_cache.dim(), 4);
  TORCH_CHECK_EQ(value_cache.dim(), 4);

  const int64_t kv_cache_idx =
      static_cast<int64_t>(parse_fp8_kv_dtype(kv_cache_dtype));
  const bool is_fp8 = (kv_cache_idx != 0);
  if (is_fp8) {
    TORCH_CHECK(key_cache.scalar_type() == at::ScalarType::Byte,
                "key_cache must be uint8 for FP8 path");
    TORCH_CHECK(value_cache.scalar_type() == at::ScalarType::Byte,
                "value_cache must be uint8 for FP8 path");
    TORCH_CHECK(k_scale > 0, "k_scale must be positive for FP8 path");
    TORCH_CHECK(v_scale > 0, "v_scale must be positive for FP8 path");
  }

  cpu_attention::AttentionInput input;
  input.metadata = reinterpret_cast<cpu_attention::AttentionMetadata*>(
      scheduler_metadata.data_ptr());
  input.num_tokens = query.size(0);
  input.num_heads = query.size(1);
  input.num_kv_heads = key_cache.size(1);
  input.block_size = key_cache.size(2);
  input.query = query.data_ptr();
  input.query_num_tokens_stride = query.stride(0);
  input.query_num_heads_stride = query.stride(1);
  input.cache_num_blocks_stride = key_cache.stride(0);
  input.cache_num_kv_heads_stride = key_cache.stride(1);
  input.blt_num_tokens_stride = block_table.stride(0);
  input.key_cache = key_cache.data_ptr();
  input.value_cache = value_cache.data_ptr();
  input.output = output.data_ptr();
  input.query_start_loc = query_start_loc.data_ptr<int32_t>();
  input.seq_lens = seq_lens.data_ptr<int32_t>();
  input.block_table = block_table.data_ptr<int32_t>();
  input.alibi_slopes =
      alibi_slopes.has_value() ? alibi_slopes->data_ptr<float>() : nullptr;
  // Attention sinks may be bf16 (native path) or fp32. Anything that is not
  // bf16 must be provided as fp32 and is executed in full float precision.
  if (s_aux.has_value()) {
    TORCH_CHECK(s_aux->scalar_type() == at::ScalarType::BFloat16 ||
                    s_aux->scalar_type() == at::ScalarType::Float,
                "cpu_attention_with_kv_cache: s_aux (attention sinks) dtype ",
                s_aux->scalar_type(), " must be bfloat16 or float32");
    input.s_aux = s_aux->data_ptr();
    input.s_aux_is_bf16 = s_aux->scalar_type() == at::ScalarType::BFloat16;
  } else {
    input.s_aux = nullptr;
    input.s_aux_is_bf16 = false;
  }
  input.dynamic_causal = dynamic_causal.has_value()
                             ? dynamic_causal->data_ptr<int32_t>()
                             : nullptr;
  input.scale = scale;
  input.causal = causal;
  input.sliding_window_size = sliding_window;
  input.softcap = static_cast<float>(softcap);

  if (is_fp8) {
    input.k_scale_fp8 = static_cast<float>(k_scale);
    input.v_scale_fp8 = static_cast<float>(v_scale);
    TORCH_CHECK(input.metadata->isa == cpu_attention::ISA::AMX ||
                    input.metadata->isa == cpu_attention::ISA::AMX_FP8 ||
                    input.metadata->isa == cpu_attention::ISA::VEC,
                "FP8 KV cache is only supported on x86 (AMX_FP8/AMX/VEC) ISA");
  }

  VLLM_DISPATCH_FLOATING_TYPES(
      query.scalar_type(), "cpu_attention_with_kv_cache", [&]() {
        CPU_ATTN_DISPATCH(
            query.size(2), input.metadata->isa, kv_cache_idx, [&]() {
              TORCH_CHECK_EQ(input.block_size % attn_impl::BlockSizeAlignment,
                             0);
              cpu_attention::AttentionMainLoop<attn_impl> mainloop;
              mainloop(&input);
            });
      });
}

#if defined(__riscv_zvfbfwma)
namespace {

using OptionalTensor = std::optional<at::Tensor>;
using OptionalQkv = std::tuple<OptionalTensor, OptionalTensor, OptionalTensor, OptionalTensor>;

std::tuple<OptionalTensor, OptionalTensor> decode_paged_attention_impl(
    const at::Tensor& hidden, const at::Tensor& packed, const at::Tensor& positions,
    const at::Tensor& rope_cache, const at::Tensor& q_weight, const at::Tensor& k_weight,
    double epsilon, at::IntArrayRef sections, bool interleaved,
    at::Tensor& kv_cache, const at::Tensor& slot, const at::Tensor& query_start,
    const at::Tensor& seq_lens, const at::Tensor& block_table,
    const at::Tensor& scheduler_metadata, double scale, int64_t sliding_window,
    const vllm::riscv::LosslessBf16Gemv* qkv_lossless) {
  constexpr int64_t query_heads = 16;
  constexpr int64_t value_heads = 2;
  constexpr int64_t dim = 256;
  if (!kv_cache.is_cpu() || kv_cache.scalar_type() != at::kBFloat16 ||
      kv_cache.dim() != 4 || kv_cache.size(0) == 0 || kv_cache.size(1) != value_heads ||
      kv_cache.size(3) != 2 * dim || kv_cache.stride(2) != 2 * dim ||
      kv_cache.stride(3) != 1 || !slot.is_cpu() || slot.scalar_type() != at::kLong ||
      !slot.is_contiguous() || slot.numel() != 1) {
    return {};
  }
  auto [q, k, v, gate] = vllm::riscv::attn::project_decode_qkv(
      hidden, packed, positions, rope_cache, q_weight, k_weight, epsilon,
      sections, interleaved, qkv_lossless);
  if (!q) return {};
  const int64_t block_size = kv_cache.size(2);
  static thread_local at::Tensor q3_cache;
  static thread_local at::Tensor k3_cache;
  static thread_local at::Tensor v3_cache;
  if (!q3_cache.defined() || q3_cache.const_data_ptr() != q->const_data_ptr()) {
    q3_cache = q->view({1, query_heads, dim});
    k3_cache = k->view({1, value_heads, dim});
    v3_cache = v->view({1, value_heads, dim});
  }
  struct KvViewCache {
    const void* ptr = nullptr;
    int64_t blocks = 0;
    int64_t block_size = 0;
    at::Tensor key;
    at::Tensor value;
  };
  static thread_local std::vector<KvViewCache> kv_views;
  const void* kv_ptr = kv_cache.const_data_ptr();
  size_t kv_index = kv_views.size();
  for (size_t i = 0; i < kv_views.size(); ++i) {
    if (kv_views[i].ptr == kv_ptr && kv_views[i].blocks == kv_cache.size(0) &&
        kv_views[i].block_size == block_size) {
      kv_index = i;
      break;
    }
  }
  if (kv_index == kv_views.size()) {
    auto cache = kv_cache.view(
        {kv_cache.size(0), value_heads, 2 * block_size, dim});
    KvViewCache entry;
    entry.ptr = kv_ptr;
    entry.blocks = kv_cache.size(0);
    entry.block_size = block_size;
    entry.key = cache.narrow(2, 0, block_size);
    entry.value = cache.narrow(2, block_size, block_size);
    kv_views.push_back(std::move(entry));
    kv_index = kv_views.size() - 1;
  }
  auto& key_cache = kv_views[kv_index].key;
  auto& value_cache = kv_views[kv_index].value;
  cpu_attn_reshape_and_cache(k3_cache, v3_cache, key_cache, value_cache, slot, "rvv");
  static thread_local at::Tensor output_flat;
  static thread_local at::Tensor output3;
  if (!output_flat.defined() ||
      output_flat.scalar_type() != hidden.scalar_type() ||
      output_flat.sizes() != at::IntArrayRef({1, query_heads * dim}) ||
      output_flat.device() != hidden.device()) {
    output_flat = at::empty({1, query_heads * dim}, hidden.options());
    output3 = output_flat.view({1, query_heads, dim});
  }
  cpu_attention_with_kv_cache(q3_cache, key_cache, value_cache,
                             output3, query_start, seq_lens, scale, true,
                             std::nullopt, sliding_window, block_table, 0.0,
                             scheduler_metadata, std::nullopt, std::nullopt);
  return {output_flat, gate};
}

std::tuple<OptionalTensor, OptionalTensor> try_rvv_qwen_decode_paged_attention(
    const at::Tensor& hidden, const at::Tensor& packed, const at::Tensor& positions,
    const at::Tensor& rope_cache, const at::Tensor& q_weight, const at::Tensor& k_weight,
    double epsilon, at::IntArrayRef sections, bool interleaved,
    at::Tensor& kv_cache, const at::Tensor& slot, const at::Tensor& query_start,
    const at::Tensor& seq_lens, const at::Tensor& block_table,
    const at::Tensor& scheduler_metadata, double scale, int64_t sliding_window) {
  return decode_paged_attention_impl(
      hidden, packed, positions, rope_cache, q_weight, k_weight, epsilon,
      sections, interleaved, kv_cache, slot, query_start, seq_lens,
      block_table, scheduler_metadata, scale, sliding_window, nullptr);
}

}  // namespace

#if defined(__riscv_zvfbfwma)
std::tuple<vllm::riscv::attn::OptionalTensor, vllm::riscv::attn::OptionalTensor>
vllm::riscv::attn::decode_paged_attention(
    const at::Tensor& hidden, const at::Tensor& packed, const at::Tensor& positions,
    const at::Tensor& rope_cache, const at::Tensor& q_weight, const at::Tensor& k_weight,
    double epsilon, at::IntArrayRef sections, bool interleaved,
    at::Tensor& kv_cache, const at::Tensor& slot, const at::Tensor& query_start,
    const at::Tensor& seq_lens, const at::Tensor& block_table,
    const at::Tensor& scheduler_metadata, double scale, int64_t sliding_window,
    const LosslessBf16Gemv* qkv_lossless) {
  return decode_paged_attention_impl(
      hidden, packed, positions, rope_cache, q_weight, k_weight, epsilon,
      sections, interleaved, kv_cache, slot, query_start, seq_lens,
      block_table, scheduler_metadata, scale, sliding_window, qkv_lossless);
}
#endif

TORCH_LIBRARY_FRAGMENT(_C, rvv_qwen_decode_paged_attention) {
  rvv_qwen_decode_paged_attention.def(
      "try_rvv_qwen_decode_paged_attention(Tensor hidden, Tensor packed, "
      "Tensor positions, Tensor rope_cache, Tensor q_weight, Tensor k_weight, "
      "float epsilon, int[] sections, bool interleaved, Tensor(a!) kv_cache, "
      "Tensor slot, Tensor query_start, Tensor seq_lens, Tensor block_table, "
      "Tensor scheduler_metadata, float scale, int sliding_window) -> (Tensor?, Tensor?)");
  rvv_qwen_decode_paged_attention.impl("try_rvv_qwen_decode_paged_attention",
      c10::DispatchKey::CPU, &try_rvv_qwen_decode_paged_attention);
}
#endif
