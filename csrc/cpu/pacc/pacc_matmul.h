#ifndef PACC_MATMUL_H
#define PACC_MATMUL_H

#include <stdint.h>
#include <stddef.h>
#include <sys/types.h>
#include <stdio.h>

#ifdef __cplusplus
extern "C" {
#endif

// Error checking macro
#define CHECK_PARAMS(cond, error_code) \
    do { \
        if (!(cond)) { \
            fprintf(stderr, "Parameter error at %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            return error_code; \
        } \
    } while (0)

// ============================================================================
// Error Codes
// ============================================================================

typedef enum {
    paccSuccess = 0,
    paccErrorInvalidValue = -1,
    paccErrorNoEnoughShareMem = -2,
    paccErrorUnknown = -3,
    paccErrorDeviceManage = -4     // Device open/close failure
} pacc_error_t;

// Buffer object structure for shared memory allocation
typedef struct {
    size_t size;
    uint32_t handle;
    off_t offset;
} create_bo;

// PACC command types for ioctl message passing
enum pacc_cmd_type {
    CMD_INVALID = 0,
    PACC_MUL_MAT_F16,
    PACC_MUL_MAT_BF16,
    PACC_MUL_MAT_FP32,
    PACC_MUL_MAT_PACK_BF16,
    PACC_SWIGLU_FP32_TO_BF16,
    PACC_FA_GEMM_S1,
    PACC_MUL_MAT_F32F16Q80,
    PACC_MUL_MAT_F32F16Q40,
};

// PACC command status
enum pacc_cmd_status {
    STATUS_INVALID = 0,
    PACC_STATUS_READY,
    PACC_STATUS_SUCCESS,
    PACC_STATUS_ERROR,
};

typedef struct {
    int64_t tile_size;
    int64_t tile_q_size;
    int64_t tile_kv_size;
    int64_t tile_index;
    int64_t qtile_offset;
    int64_t tile_kv_tile;
    int64_t tile_cross;
    int64_t tile_ir;
    int64_t tile_qtile;
    int64_t ir;
    int64_t ic;
    int64_t nbv1;
    int64_t iv2;
    int64_t nbv2;
    int64_t iv3;
    int64_t nbv3;
    int32_t dk;
    int32_t dv;
    int32_t cache_line_size_f32;
    int32_t max_q_tile_sz;
    int32_t max_kv_tile_sz;
    float scale;
} pacc_arg_fa_gemm_t;

// RW for cpu, RO for pacc
typedef struct {
    enum pacc_cmd_type cmd;
    enum pacc_cmd_status status;
    int pacc_id;
    int m;
    int n;
    int k;
    int M;
    int N;
    int K;
    const void *A;
    const void *B;
    void *C;
} pacc_msg_t;

typedef struct {
    pacc_arg_fa_gemm_t gemm;
    void * wdata;
    uint64_t wsize;
    const void * qdata;
    uint64_t qsize;
    const void * kdata;
    uint64_t ksize;
    const void * vdata;
    uint64_t vsize;
    const void * mask;
    uint64_t msize;
    const void * sinks;
    uint64_t ssize;
    void * dstdata;
    uint64_t dstsize;
    pacc_msg_t *msg_ptr;
    create_bo *msg_bo;
    int pacc_fd;
    int pacc_id;
    int ith;
} pacc_arg_fa_t;

// Matrix multiplication functions
// If msg_ptr and bo_msg are non-NULL, the library reuses the provided message BO
// instead of allocating a new one internally.
pacc_error_t pacc_mul_mat_f16(int m, int n, int k, const uint16_t *A, int lda, const uint16_t *B, int ldb, float *C, int ldc, int pacc_fd, create_bo *bo_a, create_bo *bo_b, create_bo *bo_c, off_t slice_b_offset, pacc_msg_t *msg_ptr, create_bo *bo_msg);

pacc_error_t pacc_mul_mat_bf16(int m, int n, int k, const uint16_t *A, int lda, const uint16_t *B, int ldb, float *C, int ldc, int pacc_fd, create_bo *bo_a, create_bo *bo_b, create_bo *bo_c, off_t slice_b_offset, pacc_msg_t *msg_ptr, create_bo *bo_msg);

pacc_error_t pacc_mul_mat_bf16_async(int m, int n, int k, const uint16_t *A, int lda, const uint16_t *B, int ldb, float *C, int ldc, int pacc_fd, pacc_msg_t *msg_ptr, unsigned long *handle_out);

pacc_error_t pacc_wait_async(int pacc_fd, unsigned long handle);

pacc_error_t pacc_mul_mat_fp32(int m, int n, int k, const uint32_t *A, int lda, const uint32_t *B, int ldb, float *C, int ldc, int pacc_fd, create_bo *bo_a, create_bo *bo_b, create_bo *bo_c, off_t slice_b_offset, pacc_msg_t *msg_ptr, create_bo *bo_msg);

pacc_error_t pacc_mul_mat_pack_bf16(int m, int n, int k, const uint16_t *A, int lda, const uint16_t *B, int ldb, float *C, int ldc, int pacc_fd, create_bo *bo_a, create_bo *bo_b, create_bo *bo_c, off_t slice_b_offset, pacc_msg_t *msg_ptr, create_bo *bo_msg);

pacc_error_t pacc_swiglu_f32_to_bf16(int len, const void *A, const void *B,void *C, int pacc_fd, pacc_msg_t *msg_ptr);

pacc_error_t pacc_mul_mat_f32f16q80(int m, int n, int k, const uint16_t *A, int lda, const uint16_t *B, int ldb, float *C, int ldc, int pacc_fd, create_bo *bo_a, create_bo *bo_b, create_bo *bo_c, off_t slice_b_offset, pacc_msg_t *msg_ptr, create_bo *bo_msg);

pacc_error_t pacc_mul_mat_f32f16q40(int m, int n, int k, const uint16_t *A, int lda, const uint16_t *B, int ldb, float *C, int ldc, int pacc_fd, create_bo *bo_a, create_bo *bo_b, create_bo *bo_c, off_t slice_b_offset, pacc_msg_t *msg_ptr, create_bo *bo_msg); 

pacc_error_t do_pacc_fa_gemm_s1(pacc_arg_fa_t *parg);

// Shared memory management functions
pacc_error_t share_memory_alloc(
    void **ptr,
    size_t size,
    int pacc_fd,
    create_bo *bo
);

pacc_error_t share_memory_free(
    void *ptr,
    int pacc_fd,
    create_bo *bo
);

// Device management functions (Actual mode only)
pacc_error_t pacc_device_open(
    int device_count,       // [in] Number of PACC cores to open (0-15)
    int *device_fd_array    // [out] Array to store opened device fds (max 16)
);

pacc_error_t pacc_device_close(
    int device_count,       // [in] Number of PACC cores to close (0-15)
    int *device_fd_array    // [in] Array of device fds to close
);

#ifdef __cplusplus
}
#endif

#endif // PACC_MATMUL_H
