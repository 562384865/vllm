#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
  int groups;
  int max_reqs;
  int slot_width;
  int32_t **src;
  int32_t **dst;
  int32_t *src_strides;
  int32_t *dst_strides;
  int32_t *widths;
  int32_t *num_blocks; /* [groups, max_reqs] */
  int64_t *slot_mappings; /* [groups, slot_width] */
  int32_t *block_sizes;
  int32_t *enabled;
} DecodeBlocksCtx;

void *decode_blocks_create(int groups, int max_reqs, int slot_width,
                           const long long *src_ptrs,
                           const long long *dst_ptrs,
                           const int *src_strides,
                           const int *dst_strides,
                           const int *widths,
                           long long num_blocks_ptr,
                           long long slot_ptr,
                           const int *block_sizes,
                           const int *enabled) {
  DecodeBlocksCtx *ctx = (DecodeBlocksCtx *)calloc(1, sizeof(DecodeBlocksCtx));
  if (!ctx) return NULL;
  ctx->groups = groups;
  ctx->max_reqs = max_reqs;
  ctx->slot_width = slot_width;
  ctx->src = (int32_t **)calloc(groups, sizeof(int32_t *));
  ctx->dst = (int32_t **)calloc(groups, sizeof(int32_t *));
  ctx->src_strides = (int32_t *)malloc(groups * sizeof(int32_t));
  ctx->dst_strides = (int32_t *)malloc(groups * sizeof(int32_t));
  ctx->widths = (int32_t *)malloc(groups * sizeof(int32_t));
  ctx->block_sizes = (int32_t *)malloc(groups * sizeof(int32_t));
  ctx->enabled = (int32_t *)malloc(groups * sizeof(int32_t));
  if (!ctx->src || !ctx->dst || !ctx->src_strides || !ctx->dst_strides ||
      !ctx->widths || !ctx->block_sizes || !ctx->enabled) {
    free(ctx->src); free(ctx->dst); free(ctx->src_strides);
    free(ctx->dst_strides); free(ctx->widths); free(ctx->block_sizes);
    free(ctx->enabled); free(ctx); return NULL;
  }
  for (int g = 0; g < groups; ++g) {
    ctx->src[g] = (int32_t *)(uintptr_t)src_ptrs[g];
    ctx->dst[g] = (int32_t *)(uintptr_t)dst_ptrs[g];
    ctx->src_strides[g] = src_strides[g];
    ctx->dst_strides[g] = dst_strides[g];
    ctx->widths[g] = widths[g];
    ctx->block_sizes[g] = block_sizes[g];
    ctx->enabled[g] = enabled[g];
  }
  ctx->num_blocks = (int32_t *)(uintptr_t)num_blocks_ptr;
  ctx->slot_mappings = (int64_t *)(uintptr_t)slot_ptr;
  return ctx;
}

void decode_blocks_destroy(void *ptr) {
  DecodeBlocksCtx *ctx = (DecodeBlocksCtx *)ptr;
  if (!ctx) return;
  free(ctx->src); free(ctx->dst); free(ctx->src_strides);
  free(ctx->dst_strides); free(ctx->widths); free(ctx->block_sizes);
  free(ctx->enabled); free(ctx);
}

void decode_blocks_step(void *ptr, int64_t req_idx, int64_t position,
                        int64_t prev_end, int64_t pad_slot) {
  DecodeBlocksCtx *ctx = (DecodeBlocksCtx *)ptr;
  if (!ctx) return;
  for (int g = 0; g < ctx->groups; ++g) {
    const int src_stride = ctx->src_strides[g];
    const int dst_stride = ctx->dst_strides[g];
    int32_t *dst = ctx->dst[g];
    memset(dst, 0, (size_t)dst_stride * sizeof(int32_t));
    const int n = ctx->num_blocks[g * ctx->max_reqs + req_idx];
    if (n > 0) {
      int copy_n = n < ctx->widths[g] ? n : ctx->widths[g];
      memcpy(dst, ctx->src[g] + req_idx * src_stride,
             (size_t)copy_n * sizeof(int32_t));
    }
    int64_t *slots = ctx->slot_mappings + (int64_t)g * ctx->slot_width;
    if (prev_end > 1) {
      for (int64_t i = 1; i < prev_end; ++i) slots[i] = pad_slot;
    }
    if (ctx->enabled[g] && req_idx >= 0) {
      const int64_t block_size = ctx->block_sizes[g];
      const int64_t block_idx = position / block_size;
      const int64_t block_off = position - block_idx * block_size;
      const int32_t block_num =
          ctx->src[g][req_idx * src_stride + (int64_t)block_idx];
      slots[0] = (int64_t)block_num * block_size + block_off;
    } else {
      slots[0] = pad_slot;
    }
  }
}

void decode_state_step(long long total_ptr, long long all_ptr,
                       long long all_stride, long long last_ptr,
                       long long last_stride, long long computed_ptr,
                       long long qsl_ptr, long long pos_ptr,
                       long long seq_ptr, long long input_ids_ptr,
                       long long cached_computed_ptr,
                       long long mrope_ptr, long long mrope_delta_ptr,
                       long long mrope_dims, long long mrope_stride0,
                       long long mrope_stride1,
                       long long req_idx, long long token) {
  int32_t* total = (int32_t*)(uintptr_t)total_ptr;
  int32_t* all_ids = (int32_t*)(uintptr_t)all_ptr;
  int64_t* last = (int64_t*)(uintptr_t)last_ptr;
  int32_t* computed = (int32_t*)(uintptr_t)computed_ptr;
  int32_t* qsl = (int32_t*)(uintptr_t)qsl_ptr;
  int64_t* pos = (int64_t*)(uintptr_t)pos_ptr;
  int32_t* seq = (int32_t*)(uintptr_t)seq_ptr;
  int32_t* input_ids = (int32_t*)(uintptr_t)input_ids_ptr;
  int32_t* cached = (int32_t*)(uintptr_t)cached_computed_ptr;
  if (req_idx < 0) return;
  int32_t total_len = total[req_idx];
  last[(int64_t)req_idx * last_stride] = token;
  total[req_idx] = total_len + 1;
  all_ids[(int64_t)req_idx * all_stride + total_len] = (int32_t)token;
  int32_t next_pos = computed[req_idx] + 1;
  computed[req_idx] = next_pos;
  qsl[0] = 0;
  qsl[1] = 1;
  pos[0] = (int64_t)next_pos;
  seq[0] = next_pos + 1;
  input_ids[0] = (int32_t)token;
  cached[0] = next_pos;
  if (mrope_ptr != 0 && mrope_delta_ptr != 0) {
    int64_t* mpos = (int64_t*)(uintptr_t)mrope_ptr;
    int32_t delta = ((int32_t*)(uintptr_t)mrope_delta_ptr)[req_idx];
    for (int64_t d = 0; d < mrope_dims; ++d) {
      mpos[d * mrope_stride0] = (int64_t)next_pos + delta;
    }
  }
}

int decode_embed_row(long long ids_ptr, long long weight_ptr,
                     long long out_ptr, long long vocab,
                     long long hidden) {
  int32_t tok = ((int32_t*)(uintptr_t)ids_ptr)[0];
  if (tok < 0 || tok >= vocab) return 0;
  memcpy((void*)(uintptr_t)out_ptr,
         (const void*)((const uint16_t*)(uintptr_t)weight_ptr +
                       (int64_t)tok * hidden),
         (size_t)hidden * sizeof(uint16_t));
  return 1;
}
