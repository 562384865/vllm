// SPDX-License-Identifier: Apache-2.0
// Ported from kimi-2.6-new ggml/src/ggml-cpu/pacc_v0/pacc_mat.c.
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include <riscv_vector.h>

#include "ggml_compat.h"
#include "pacc_pack.h"

#define MIN(a, b) ((a) < (b) ? (a) : (b))

static bool pacc_transpose_e16_is_mvec(size_t m, size_t n) {
  size_t vlmax = __riscv_vsetvlmax_e16m1();
  if (m > n || m >= vlmax) {
    return true;
  }
  return false;
}

/* Transposes an M x N row-major matrix (pointed by `a`) to an N x M row-major
 * matrix (pointed by `at`) using strided segment-8 loads and unit-strided
 * stores. Vectorization is performed along the M dimension, and N is expected
 * to be a multiple of 8.
 */
static
void pacc_transpose_mvec_x8_e16_zve32x(size_t m, size_t n,
                                 const uint16_t *GGML_RESTRICT a, size_t rsa,
                                 uint16_t *GGML_RESTRICT at, size_t rsat) {

  const ptrdiff_t input_seg_bstride = (ptrdiff_t)(rsa * sizeof(uint16_t));

  size_t vl = 0;
  for (size_t ii = 0; ii + 7 < n; ii += 8) {
    // NOLINTBEGIN(clang-analyzer-deadcode.DeadStores)
    vuint16m1x8_t vcols = __riscv_vundefined_u16m1x8();
    // NOLINTEND(clang-analyzer-deadcode.DeadStores)

    const uint16_t *in_tile = a + ii;
    uint16_t *out_tile = at + ii * rsat;
    for (size_t jj = 0; jj  < m; jj += vl) {
      vl = __riscv_vsetvl_e16m1(m - jj);

      vcols = __riscv_vlsseg8e16_v_u16m1x8(in_tile, input_seg_bstride, vl);

      uint16_t *write_ptr = out_tile;
      const size_t output_seg_stride = rsat;
      // store each segment continuously along m
      __riscv_vse16_v_u16m1(write_ptr, __riscv_vget_v_u16m1x8_u16m1(vcols, 0),
                            vl);
      write_ptr += output_seg_stride;
      __riscv_vse16_v_u16m1(write_ptr, __riscv_vget_v_u16m1x8_u16m1(vcols, 1),
                            vl);
      write_ptr += output_seg_stride;
      __riscv_vse16_v_u16m1(write_ptr, __riscv_vget_v_u16m1x8_u16m1(vcols, 2),
                            vl);
      write_ptr += output_seg_stride;
      __riscv_vse16_v_u16m1(write_ptr, __riscv_vget_v_u16m1x8_u16m1(vcols, 3),
                            vl);
      write_ptr += output_seg_stride;
      __riscv_vse16_v_u16m1(write_ptr, __riscv_vget_v_u16m1x8_u16m1(vcols, 4),
                            vl);
      write_ptr += output_seg_stride;
      __riscv_vse16_v_u16m1(write_ptr, __riscv_vget_v_u16m1x8_u16m1(vcols, 5),
                            vl);
      write_ptr += output_seg_stride;
      __riscv_vse16_v_u16m1(write_ptr, __riscv_vget_v_u16m1x8_u16m1(vcols, 6),
                            vl);
      write_ptr += output_seg_stride;
      __riscv_vse16_v_u16m1(write_ptr, __riscv_vget_v_u16m1x8_u16m1(vcols, 7),
                            vl);

      in_tile += vl * rsa;
      out_tile += vl;
    }
  }
}

/* Transposes an M x N row-major matrix (pointed by `a`) to an N x M row-major
 * matrix (pointed by `at`) using strided segment-4 loads and unit-strided
 * stores. Vectorization is performed along the M dimension, and N is expected
 * to be a multiple of 4.
 */
static
void pacc_transpose_mvec_x4_e16_zve32x(size_t m, size_t n,
                                 const uint16_t *GGML_RESTRICT a, size_t rsa,
                                 uint16_t *GGML_RESTRICT at, size_t rsat) {

  const ptrdiff_t input_seg_bstride = (ptrdiff_t)(rsa * sizeof(uint16_t));

  size_t vl = 0;

  for (size_t ii = 0; ii + 3 < n; ii += 4) {

    // NOLINTBEGIN(clang-analyzer-deadcode.DeadStores)
    vuint16m2x4_t vcols = __riscv_vundefined_u16m2x4();
    // NOLINTEND(clang-analyzer-deadcode.DeadStores)
    const uint16_t *in_tile = a + ii;
    uint16_t *out_tile = at + ii * rsat;
    for (size_t jj = 0; jj < m; jj += vl) {
      vl = __riscv_vsetvl_e16m2(m - jj);

      vcols = __riscv_vlsseg4e16_v_u16m2x4(in_tile, input_seg_bstride, vl);

      uint16_t *write_ptr = out_tile;
      const size_t output_seg_stride = rsat;
      // store each segment continuously along m
      __riscv_vse16_v_u16m2(write_ptr, __riscv_vget_v_u16m2x4_u16m2(vcols, 0),
                            vl);
      write_ptr += output_seg_stride;
      __riscv_vse16_v_u16m2(write_ptr, __riscv_vget_v_u16m2x4_u16m2(vcols, 1),
                            vl);
      write_ptr += output_seg_stride;
      __riscv_vse16_v_u16m2(write_ptr, __riscv_vget_v_u16m2x4_u16m2(vcols, 2),
                            vl);
      write_ptr += output_seg_stride;
      __riscv_vse16_v_u16m2(write_ptr, __riscv_vget_v_u16m2x4_u16m2(vcols, 3),
                            vl);

      in_tile += vl * rsa;
      out_tile += vl;
    }
  }
}

/* Transposes an M x N row-major matrix (pointed by `a`) to an N x M row-major
 * matrix (pointed by `at`) using strided segment-2 loads and unit-strided
 * stores. Vectorization is performed along the M dimension, and N is expected
 * to be a multiple of 2.
 */
static
void pacc_transpose_mvec_x2_e16_zve32x(size_t m, size_t n,
                                 const uint16_t *GGML_RESTRICT a, size_t rsa,
                                 uint16_t *GGML_RESTRICT at, size_t rsat) {

  const ptrdiff_t input_seg_bstride = (ptrdiff_t)(rsa * sizeof(uint16_t));

  size_t vl = 0;

  for (size_t ii = 0; ii + 1 < n; ii += 2) {

    // NOLINTBEGIN(clang-analyzer-deadcode.DeadStores)
    vuint16m4x2_t vcols = __riscv_vundefined_u16m4x2();
    // NOLINTEND(clang-analyzer-deadcode.DeadStores)
    const uint16_t *in_tile = a + ii;
    uint16_t *out_tile = at + ii * rsat;
    for (size_t jj = 0; jj < m; jj += vl) {
      vl = __riscv_vsetvl_e16m4(m - jj);

      vcols = __riscv_vlsseg2e16_v_u16m4x2(in_tile, input_seg_bstride, vl);

      uint16_t *write_ptr = out_tile;
      const size_t output_seg_stride = rsat;
      // store each segment continuously along m
      __riscv_vse16_v_u16m4(write_ptr, __riscv_vget_v_u16m4x2_u16m4(vcols, 0),
                            vl);
      write_ptr += output_seg_stride;
      __riscv_vse16_v_u16m4(write_ptr, __riscv_vget_v_u16m4x2_u16m4(vcols, 1),
                            vl);

      in_tile += vl * rsa;
      out_tile += vl;
    }
  }
}

/* Transposes an M x N row-major matrix (pointed by `a`) to an N x M row-major
 * matrix (pointed by `at`) using strided loads and unit-strided stores.
 * Vectorization is performed along the M dimension.
 */
static
void pacc_transpose_mvec_x1_e16_zve32x(size_t m, size_t n,
                                 const uint16_t *GGML_RESTRICT a, size_t rsa,
                                 uint16_t *GGML_RESTRICT at, size_t rsat) {

  const ptrdiff_t input_bstride = (ptrdiff_t)(rsa * sizeof(uint16_t));

  size_t vl = 0;

  for (size_t ii = 0; ii < n; ii += 1) {
    const uint16_t *in_tile = a + ii;
    uint16_t *out_tile = at + ii * rsat;
    for (size_t jj = 0; jj < m; jj += vl) {
      vl = __riscv_vsetvl_e16m8(m - jj);
      vuint16m8_t v_data = __riscv_vlse16_v_u16m8(in_tile, input_bstride, vl);
      __riscv_vse16_v_u16m8(out_tile, v_data, vl);
      in_tile += vl * rsa;
      out_tile += vl;
    }
  }
}

/* Transposes an M x N row-major matrix (pointed by `a`) to an N x M row-major
 * matrix (pointed by `at`) with vectorization along the M dimension.
 */
static
void pacc_transpose_mvec_e16_zve32x(size_t m, size_t n,
                              const uint16_t *GGML_RESTRICT a, size_t rsa,
                              uint16_t *GGML_RESTRICT at, size_t rsat) {

  size_t n_begin = 0;
  size_t n_end = n_begin + ((n - n_begin) / 8) * 8;

  pacc_transpose_mvec_x8_e16_zve32x(m, n_end - n_begin, a + n_begin, rsa,
                                   at + n_begin * rsat, rsat);

  n_begin = n_end;
  n_end = n_begin + ((n - n_begin) / 4) * 4;

  pacc_transpose_mvec_x4_e16_zve32x(m, n_end - n_begin, a + n_begin, rsa,
                                   at + n_begin * rsat, rsat);

  n_begin = n_end;
  n_end = n_begin + ((n - n_begin) / 2) * 2;

  pacc_transpose_mvec_x2_e16_zve32x(m, n_end - n_begin, a + n_begin, rsa,
                                   at + n_begin * rsat, rsat);

  n_begin = n_end;
  n_end = n;

  pacc_transpose_mvec_x1_e16_zve32x(m, n_end - n_begin, a + n_begin, rsa,
                                   at + n_begin * rsat, rsat);
}

/* Transposes an M x N row-major matrix (pointed by `a`) to an N x M row-major
 * matrix (pointed by `at`) using unit-strided loads and strided segment-8
 * stores. Vectorization is performed along the N dimension, and M is expected
 * to be a multiple of 8.
 */
static
void pacc_transpose_nvec_x8_e16_zve32x(size_t m, size_t n,
                                 const uint16_t *GGML_RESTRICT a, size_t rsa,
                                 uint16_t *GGML_RESTRICT at, size_t rsat) {
  size_t vl = 0;
  const ptrdiff_t output_seg_bstride = (ptrdiff_t)(rsat * sizeof(uint16_t));

  // NOLINTBEGIN(clang-analyzer-deadcode.DeadStores)
  vuint16m1_t vrow0 = __riscv_vundefined_u16m1();
  vuint16m1_t vrow1 = __riscv_vundefined_u16m1();
  vuint16m1_t vrow2 = __riscv_vundefined_u16m1();
  vuint16m1_t vrow3 = __riscv_vundefined_u16m1();
  vuint16m1_t vrow4 = __riscv_vundefined_u16m1();
  vuint16m1_t vrow5 = __riscv_vundefined_u16m1();
  vuint16m1_t vrow6 = __riscv_vundefined_u16m1();
  vuint16m1_t vrow7 = __riscv_vundefined_u16m1();
  // NOLINTEND(clang-analyzer-deadcode.DeadStores)

  for (size_t ii = 0; ii + 7 < m; ii += 8) {
    for (size_t jj = 0; jj < n; jj += vl) {
      const uint16_t *read_ptr = a + ii * rsa + jj;
      vl = __riscv_vsetvl_e16m1(n - jj);

      vrow0 = __riscv_vle16_v_u16m1(read_ptr, vl);
      read_ptr += rsa;
      vrow1 = __riscv_vle16_v_u16m1(read_ptr, vl);
      read_ptr += rsa;
      vrow2 = __riscv_vle16_v_u16m1(read_ptr, vl);
      read_ptr += rsa;
      vrow3 = __riscv_vle16_v_u16m1(read_ptr, vl);
      read_ptr += rsa;
      vrow4 = __riscv_vle16_v_u16m1(read_ptr, vl);
      read_ptr += rsa;
      vrow5 = __riscv_vle16_v_u16m1(read_ptr, vl);
      read_ptr += rsa;
      vrow6 = __riscv_vle16_v_u16m1(read_ptr, vl);
      read_ptr += rsa;
      vrow7 = __riscv_vle16_v_u16m1(read_ptr, vl);

      vuint16m1x8_t vrows = __riscv_vcreate_v_u16m1x8(
          vrow0, vrow1, vrow2, vrow3, vrow4, vrow5, vrow6, vrow7);

      __riscv_vssseg8e16_v_u16m1x8(at + (jj * rsat) + ii, output_seg_bstride,
                                   vrows, vl);
    }
  }
}

/* Transposes an M x N row-major matrix (pointed by `a`) to an N x M row-major
 * matrix (pointed by `at`) using unit-strided loads and strided segment-4
 * stores. Vectorization is performed along the N dimension, and M is expected
 * to be a multiple of 4.
 */
static
void pacc_transpose_nvec_x4_e16_zve32x(size_t m, size_t n,
                                 const uint16_t *GGML_RESTRICT a, size_t rsa,
                                 uint16_t *GGML_RESTRICT at, size_t rsat) {
  size_t vl = 0;
  const ptrdiff_t output_seg_bstride = (ptrdiff_t)(rsat * sizeof(uint16_t));

  // NOLINTBEGIN(clang-analyzer-deadcode.DeadStores)
  vuint16m2_t vrow0 = __riscv_vundefined_u16m2();
  vuint16m2_t vrow1 = __riscv_vundefined_u16m2();
  vuint16m2_t vrow2 = __riscv_vundefined_u16m2();
  vuint16m2_t vrow3 = __riscv_vundefined_u16m2();
  // NOLINTEND(clang-analyzer-deadcode.DeadStores)

  for (size_t ii = 0; ii + 3 < m; ii += 4) {
    for (size_t jj = 0; jj < n; jj += vl) {
      const uint16_t *read_ptr = a + ii * rsa + jj;
      vl = __riscv_vsetvl_e16m2(n - jj);
      vrow0 = __riscv_vle16_v_u16m2(read_ptr, vl);
      read_ptr += rsa;
      vrow1 = __riscv_vle16_v_u16m2(read_ptr, vl);
      read_ptr += rsa;
      vrow2 = __riscv_vle16_v_u16m2(read_ptr, vl);
      read_ptr += rsa;
      vrow3 = __riscv_vle16_v_u16m2(read_ptr, vl);

      vuint16m2x4_t vrows =
          __riscv_vcreate_v_u16m2x4(vrow0, vrow1, vrow2, vrow3);
      __riscv_vssseg4e16_v_u16m2x4(at + (jj * rsat) + ii, output_seg_bstride,
                                   vrows, vl);
    }
  }
}

/* Transposes an M x N row-major matrix (pointed by `a`) to an N x M row-major
 * matrix (pointed by `at`) using unit-strided loads and strided segment-2
 * stores. Vectorization is performed along the N dimension, and M is expected
 * to be a multiple of 2.
 */
static
void pacc_transpose_nvec_x2_e16_zve32x(size_t m, size_t n,
                                 const uint16_t *GGML_RESTRICT a, size_t rsa,
                                 uint16_t *GGML_RESTRICT at, size_t rsat) {
  size_t vl = 0;
  const ptrdiff_t output_seg_bstride = (ptrdiff_t)(rsat * sizeof(uint16_t));

  // NOLINTBEGIN(clang-analyzer-deadcode.DeadStores)
  vuint16m4_t vrow0 = __riscv_vundefined_u16m4();
  vuint16m4_t vrow1 = __riscv_vundefined_u16m4();
  // NOLINTEND(clang-analyzer-deadcode.DeadStores)

  for (size_t ii = 0; ii + 1 < m; ii += 2) {
    for (size_t jj = 0; jj < n; jj += vl) {
      const uint16_t *read_ptr = a + ii * rsa + jj;
      vl = __riscv_vsetvl_e16m4(n - jj);
      vrow0 = __riscv_vle16_v_u16m4(read_ptr, vl);
      read_ptr += rsa;
      vrow1 = __riscv_vle16_v_u16m4(read_ptr, vl);

      vuint16m4x2_t vrows = __riscv_vcreate_v_u16m4x2(vrow0, vrow1);
      __riscv_vssseg2e16_v_u16m4x2(at + (jj * rsat) + ii, output_seg_bstride,
                                   vrows, vl);
    }
  }
}

/* Transposes an M x N row-major matrix (pointed by `a`) to an N x M row-major
 * matrix (pointed by `at`) using unit-strided loads and strided stores.
 * Vectorization is performed along the N dimension.
 */
static
void pacc_transpose_nvec_x1_e16_zve32x(size_t m, size_t n,
                                 const uint16_t *GGML_RESTRICT a, size_t rsa,
                                 uint16_t *GGML_RESTRICT at, size_t rsat) {
  size_t vl = 0;
  const ptrdiff_t output_bstride = (ptrdiff_t)(rsat * sizeof(uint16_t));

  // NOLINTBEGIN(clang-analyzer-deadcode.DeadStores)
  vuint16m8_t vrow0 = __riscv_vundefined_u16m8();
  // NOLINTEND(clang-analyzer-deadcode.DeadStores)

  for (size_t ii = 0; ii < m; ii++) {
    for (size_t jj = 0; jj < n; jj += vl) {
      vl = __riscv_vsetvl_e16m8(n - jj);
      vrow0 = __riscv_vle16_v_u16m8(a + (ii + 0) * rsa + jj, vl);
      __riscv_vsse16_v_u16m8(at + (jj * rsat) + ii, output_bstride, vrow0, vl);
    }
  }
}

/* Transposes an M x N row-major matrix (pointed by `a`) to an N x M row-major
 * matrix (pointed by `at`) with vectorization along the N dimension.
 */
static
void pacc_transpose_nvec_e16_zve32x(size_t m, size_t n,
                              const uint16_t *GGML_RESTRICT a, size_t rsa,
                              uint16_t *GGML_RESTRICT at, size_t rsat) {

  size_t m_begin = 0;
  size_t m_end = m_begin + ((m - m_begin) / 8) * 8;

  pacc_transpose_nvec_x8_e16_zve32x(m_end - m_begin, n, a + m_begin * rsa, rsa,
                                   at + m_begin, rsat);

  m_begin = m_end;
  m_end = m_begin + ((m - m_begin) / 4) * 4;

  pacc_transpose_nvec_x4_e16_zve32x(m_end - m_begin, n, a + m_begin * rsa, rsa,
                                   at + m_begin, rsat);

  m_begin = m_end;
  m_end = m_begin + ((m - m_begin) / 2) * 2;

  pacc_transpose_nvec_x2_e16_zve32x(m_end - m_begin, n, a + m_begin * rsa, rsa,
                                   at + m_begin, rsat);

  m_begin = m_end;
  m_end = m;

  pacc_transpose_nvec_x1_e16_zve32x(m_end - m_begin, n, a + m_begin * rsa, rsa,
                                   at + m_begin, rsat);
}

void pacc_transpose_e16_zve32x(size_t m, size_t n,
                                       const uint16_t *GGML_RESTRICT a,
                                       size_t rsa, uint16_t *GGML_RESTRICT at,
                                       size_t rsat) {
  if (pacc_transpose_e16_is_mvec(m, n)) {
    pacc_transpose_mvec_e16_zve32x(m, n, a, rsa, at, rsat);
  } else {
    pacc_transpose_nvec_e16_zve32x(m, n, a, rsa, at, rsat);
  }
}


/* Gathers m rows (n e16 elements each, addressed by individual row pointers)
 * and stores them transposed as an N x M row-major matrix at `at`.
 * Loads are unit-strided per row; stores are strided segment-8 stores.
 */
static
void pacc_gather_transpose_x8_e16_zve32x(size_t m, size_t n,
                                 const uint16_t * const * GGML_RESTRICT rows,
                                 uint16_t *GGML_RESTRICT at, size_t rsat) {
  size_t vl = 0;
  const ptrdiff_t output_seg_bstride = (ptrdiff_t)(rsat * sizeof(uint16_t));

  // NOLINTBEGIN(clang-analyzer-deadcode.DeadStores)
  vuint16m1_t vrow0 = __riscv_vundefined_u16m1();
  vuint16m1_t vrow1 = __riscv_vundefined_u16m1();
  vuint16m1_t vrow2 = __riscv_vundefined_u16m1();
  vuint16m1_t vrow3 = __riscv_vundefined_u16m1();
  vuint16m1_t vrow4 = __riscv_vundefined_u16m1();
  vuint16m1_t vrow5 = __riscv_vundefined_u16m1();
  vuint16m1_t vrow6 = __riscv_vundefined_u16m1();
  vuint16m1_t vrow7 = __riscv_vundefined_u16m1();
  // NOLINTEND(clang-analyzer-deadcode.DeadStores)

  for (size_t ii = 0; ii + 7 < m; ii += 8) {
    for (size_t jj = 0; jj < n; jj += vl) {
      vl = __riscv_vsetvl_e16m1(n - jj);

      vrow0 = __riscv_vle16_v_u16m1(rows[ii + 0] + jj, vl);
      vrow1 = __riscv_vle16_v_u16m1(rows[ii + 1] + jj, vl);
      vrow2 = __riscv_vle16_v_u16m1(rows[ii + 2] + jj, vl);
      vrow3 = __riscv_vle16_v_u16m1(rows[ii + 3] + jj, vl);
      vrow4 = __riscv_vle16_v_u16m1(rows[ii + 4] + jj, vl);
      vrow5 = __riscv_vle16_v_u16m1(rows[ii + 5] + jj, vl);
      vrow6 = __riscv_vle16_v_u16m1(rows[ii + 6] + jj, vl);
      vrow7 = __riscv_vle16_v_u16m1(rows[ii + 7] + jj, vl);

      vuint16m1x8_t vrows = __riscv_vcreate_v_u16m1x8(
          vrow0, vrow1, vrow2, vrow3, vrow4, vrow5, vrow6, vrow7);

      __riscv_vssseg8e16_v_u16m1x8(at + (jj * rsat) + ii, output_seg_bstride,
                                   vrows, vl);
    }
  }
}

/* Same as above, with strided segment-4 stores. M is a multiple of 4.
 */
static
void pacc_gather_transpose_x4_e16_zve32x(size_t m, size_t n,
                                 const uint16_t * const * GGML_RESTRICT rows,
                                 uint16_t *GGML_RESTRICT at, size_t rsat) {
  size_t vl = 0;
  const ptrdiff_t output_seg_bstride = (ptrdiff_t)(rsat * sizeof(uint16_t));

  // NOLINTBEGIN(clang-analyzer-deadcode.DeadStores)
  vuint16m2_t vrow0 = __riscv_vundefined_u16m2();
  vuint16m2_t vrow1 = __riscv_vundefined_u16m2();
  vuint16m2_t vrow2 = __riscv_vundefined_u16m2();
  vuint16m2_t vrow3 = __riscv_vundefined_u16m2();
  // NOLINTEND(clang-analyzer-deadcode.DeadStores)

  for (size_t ii = 0; ii + 3 < m; ii += 4) {
    for (size_t jj = 0; jj < n; jj += vl) {
      vl = __riscv_vsetvl_e16m2(n - jj);

      vrow0 = __riscv_vle16_v_u16m2(rows[ii + 0] + jj, vl);
      vrow1 = __riscv_vle16_v_u16m2(rows[ii + 1] + jj, vl);
      vrow2 = __riscv_vle16_v_u16m2(rows[ii + 2] + jj, vl);
      vrow3 = __riscv_vle16_v_u16m2(rows[ii + 3] + jj, vl);

      vuint16m2x4_t vrows =
          __riscv_vcreate_v_u16m2x4(vrow0, vrow1, vrow2, vrow3);
      __riscv_vssseg4e16_v_u16m2x4(at + (jj * rsat) + ii, output_seg_bstride,
                                   vrows, vl);
    }
  }
}

/* Same as above, with strided segment-2 stores. M is a multiple of 2.
 */
static
void pacc_gather_transpose_x2_e16_zve32x(size_t m, size_t n,
                                 const uint16_t * const * GGML_RESTRICT rows,
                                 uint16_t *GGML_RESTRICT at, size_t rsat) {
  size_t vl = 0;
  const ptrdiff_t output_seg_bstride = (ptrdiff_t)(rsat * sizeof(uint16_t));

  // NOLINTBEGIN(clang-analyzer-deadcode.DeadStores)
  vuint16m4_t vrow0 = __riscv_vundefined_u16m4();
  vuint16m4_t vrow1 = __riscv_vundefined_u16m4();
  // NOLINTEND(clang-analyzer-deadcode.DeadStores)

  for (size_t ii = 0; ii + 1 < m; ii += 2) {
    for (size_t jj = 0; jj < n; jj += vl) {
      vl = __riscv_vsetvl_e16m4(n - jj);

      vrow0 = __riscv_vle16_v_u16m4(rows[ii + 0] + jj, vl);
      vrow1 = __riscv_vle16_v_u16m4(rows[ii + 1] + jj, vl);

      vuint16m4x2_t vrows = __riscv_vcreate_v_u16m4x2(vrow0, vrow1);
      __riscv_vssseg2e16_v_u16m4x2(at + (jj * rsat) + ii, output_seg_bstride,
                                   vrows, vl);
    }
  }
}

/* Same as above, with strided stores, one row at a time.
 */
static
void pacc_gather_transpose_x1_e16_zve32x(size_t m, size_t n,
                                 const uint16_t * const * GGML_RESTRICT rows,
                                 uint16_t *GGML_RESTRICT at, size_t rsat) {
  size_t vl = 0;
  const ptrdiff_t output_bstride = (ptrdiff_t)(rsat * sizeof(uint16_t));

  // NOLINTBEGIN(clang-analyzer-deadcode.DeadStores)
  vuint16m8_t vrow0 = __riscv_vundefined_u16m8();
  // NOLINTEND(clang-analyzer-deadcode.DeadStores)

  for (size_t ii = 0; ii < m; ii++) {
    for (size_t jj = 0; jj < n; jj += vl) {
      vl = __riscv_vsetvl_e16m8(n - jj);
      vrow0 = __riscv_vle16_v_u16m8(rows[ii] + jj, vl);
      __riscv_vsse16_v_u16m8(at + (jj * rsat) + ii, output_bstride, vrow0, vl);
    }
  }
}

/* Gathers m scattered rows (n e16 elements each, addressed by individual row
 * pointers) and stores them transposed as an N x M row-major matrix at `at`,
 * with vectorization along the N dimension.
 */
extern void pacc_gather_transpose_e16_zve32x(size_t m, size_t n,
                              const uint16_t * const * GGML_RESTRICT rows,
                              uint16_t *GGML_RESTRICT at, size_t rsat) {

  size_t m_begin = 0;
  size_t m_end = m_begin + ((m - m_begin) / 8) * 8;

  pacc_gather_transpose_x8_e16_zve32x(m_end - m_begin, n, rows + m_begin,
                                      at + m_begin, rsat);

  m_begin = m_end;
  m_end = m_begin + ((m - m_begin) / 4) * 4;

  pacc_gather_transpose_x4_e16_zve32x(m_end - m_begin, n, rows + m_begin,
                                      at + m_begin, rsat);

  m_begin = m_end;
  m_end = m_begin + ((m - m_begin) / 2) * 2;

  pacc_gather_transpose_x2_e16_zve32x(m_end - m_begin, n, rows + m_begin,
                                      at + m_begin, rsat);

  m_begin = m_end;
  m_end = m;

  pacc_gather_transpose_x1_e16_zve32x(m_end - m_begin, n, rows + m_begin,
                                      at + m_begin, rsat);
}
static bool pacc_transpose_e32_is_mvec(size_t m, size_t n) {
  size_t vlmax = __riscv_vsetvlmax_e32m1();
  if (m > n || m >= vlmax) {
    return true;
  }
  return false;
}

/* Transposes an M x N row-major matrix (pointed by `a`) to an N x M row-major
 * matrix (pointed by `at`) using strided segment-8 loads and unit-strided
 * stores. Vectorization is performed along the M dimension, and N is expected
 * to be a mulltiple of 8.
 */
static void
pacc_transpose_mvec_x8_e32_zve32x(size_t m, size_t n,
                                 const uint32_t *GGML_RESTRICT a, size_t rsa,
                                 uint32_t *GGML_RESTRICT at, size_t rsat) {

  const ptrdiff_t input_seg_bstride = (ptrdiff_t)(rsa * sizeof(uint32_t));

  size_t vl = 0;
  for (size_t ii = 0; ii + 7 < n; ii += 8) {
    // NOLINTBEGIN(clang-analyzer-deadcode.DeadStores)
    vuint32m1x8_t vcols = __riscv_vundefined_u32m1x8();
    // NOLINTEND(clang-analyzer-deadcode.DeadStores)

    const uint32_t *in_tile = a + ii;
    uint32_t *out_tile = at + ii * rsat;
    for (size_t jj = 0; jj < m; jj += vl) {
      vl = __riscv_vsetvl_e32m1(m - jj);

      vcols = __riscv_vlsseg8e32_v_u32m1x8(in_tile, input_seg_bstride, vl);

      uint32_t *write_ptr = out_tile;
      const size_t output_seg_stride = rsat;
      // store each segment continuously along m
      __riscv_vse32_v_u32m1(write_ptr, __riscv_vget_v_u32m1x8_u32m1(vcols, 0),
                            vl);
      write_ptr += output_seg_stride;
      __riscv_vse32_v_u32m1(write_ptr, __riscv_vget_v_u32m1x8_u32m1(vcols, 1),
                            vl);
      write_ptr += output_seg_stride;
      __riscv_vse32_v_u32m1(write_ptr, __riscv_vget_v_u32m1x8_u32m1(vcols, 2),
                            vl);
      write_ptr += output_seg_stride;
      __riscv_vse32_v_u32m1(write_ptr, __riscv_vget_v_u32m1x8_u32m1(vcols, 3),
                            vl);
      write_ptr += output_seg_stride;
      __riscv_vse32_v_u32m1(write_ptr, __riscv_vget_v_u32m1x8_u32m1(vcols, 4),
                            vl);
      write_ptr += output_seg_stride;
      __riscv_vse32_v_u32m1(write_ptr, __riscv_vget_v_u32m1x8_u32m1(vcols, 5),
                            vl);
      write_ptr += output_seg_stride;
      __riscv_vse32_v_u32m1(write_ptr, __riscv_vget_v_u32m1x8_u32m1(vcols, 6),
                            vl);
      write_ptr += output_seg_stride;
      __riscv_vse32_v_u32m1(write_ptr, __riscv_vget_v_u32m1x8_u32m1(vcols, 7),
                            vl);

      in_tile += vl * rsa;
      out_tile += vl;
    }
  }
}

/* Transposes an M x N row-major matrix (pointed by `a`) to an N x M row-major
 * matrix (pointed by `at`) using strided segment-4 loads and unit-strided
 * stores. Vectorization is performed along the M dimension, and N is expected
 * to be a multiple of 4.
 */
static void
pacc_transpose_mvec_x4_e32_zve32x(size_t m, size_t n,
                                 const uint32_t *GGML_RESTRICT a, size_t rsa,
                                 uint32_t *GGML_RESTRICT at, size_t rsat) {

  const ptrdiff_t input_seg_bstride = (ptrdiff_t)(rsa * sizeof(uint32_t));

  size_t vl = 0;

  for (size_t ii = 0; ii + 3 < n; ii += 4) {

    // NOLINTBEGIN(clang-analyzer-deadcode.DeadStores)
    vuint32m2x4_t vcols = __riscv_vundefined_u32m2x4();
    // NOLINTEND(clang-analyzer-deadcode.DeadStores)
    const uint32_t *in_tile = a + ii;
    uint32_t *out_tile = at + ii * rsat;
    for (size_t jj = 0; jj < m; jj += vl) {
      vl = __riscv_vsetvl_e32m2(m - jj);

      vcols = __riscv_vlsseg4e32_v_u32m2x4(in_tile, input_seg_bstride, vl);

      uint32_t *write_ptr = out_tile;
      const size_t output_seg_stride = rsat;
      // store each segment continuously along m
      __riscv_vse32_v_u32m2(write_ptr, __riscv_vget_v_u32m2x4_u32m2(vcols, 0),
                            vl);
      write_ptr += output_seg_stride;
      __riscv_vse32_v_u32m2(write_ptr, __riscv_vget_v_u32m2x4_u32m2(vcols, 1),
                            vl);
      write_ptr += output_seg_stride;
      __riscv_vse32_v_u32m2(write_ptr, __riscv_vget_v_u32m2x4_u32m2(vcols, 2),
                            vl);
      write_ptr += output_seg_stride;
      __riscv_vse32_v_u32m2(write_ptr, __riscv_vget_v_u32m2x4_u32m2(vcols, 3),
                            vl);

      in_tile += vl * rsa;
      out_tile += vl;
    }
  }
}

/* Transposes an M x N row-major matrix (pointed by `a`) to an N x M row-major
 * matrix (pointed by `at`) using strided segment-2 loads and unit-strided
 * stores. Vectorization is performed along the M dimension, and N is expected
 * to be a multiple of 2.
 */
static void
pacc_transpose_mvec_x2_e32_zve32x(size_t m, size_t n,
                                 const uint32_t *GGML_RESTRICT a, size_t rsa,
                                 uint32_t *GGML_RESTRICT at, size_t rsat) {

  const ptrdiff_t input_seg_bstride = (ptrdiff_t)(rsa * sizeof(uint32_t));

  size_t vl = 0;

  for (size_t ii = 0; ii + 1 < n; ii += 2) {

    // NOLINTBEGIN(clang-analyzer-deadcode.DeadStores)
    vuint32m4x2_t vcols = __riscv_vundefined_u32m4x2();
    // NOLINTEND(clang-analyzer-deadcode.DeadStores)
    const uint32_t *in_tile = a + ii;
    uint32_t *out_tile = at + ii * rsat;
    for (size_t jj = 0; jj < m; jj += vl) {
      vl = __riscv_vsetvl_e32m4(m - jj);

      vcols = __riscv_vlsseg2e32_v_u32m4x2(in_tile, input_seg_bstride, vl);

      uint32_t *write_ptr = out_tile;
      const size_t output_seg_stride = rsat;
      // store each segment continuously along m
      __riscv_vse32_v_u32m4(write_ptr, __riscv_vget_v_u32m4x2_u32m4(vcols, 0),
                            vl);
      write_ptr += output_seg_stride;
      __riscv_vse32_v_u32m4(write_ptr, __riscv_vget_v_u32m4x2_u32m4(vcols, 1),
                            vl);

      in_tile += vl * rsa;
      out_tile += vl;
    }
  }
}

/* Transposes an M x N row-major matrix (pointed by `a`) to an N x M row-major
 * matrix (pointed by `at`) using strided loads and unit-strided stores.
 * Vectorization is performed along the M dimension.
 */
static void
pacc_transpose_mvec_x1_e32_zve32x(size_t m, size_t n,
                                 const uint32_t *GGML_RESTRICT a, size_t rsa,
                                 uint32_t *GGML_RESTRICT at, size_t rsat) {

  const ptrdiff_t input_bstride = (ptrdiff_t)(rsa * sizeof(uint32_t));

  size_t vl = 0;

  for (size_t ii = 0; ii < n; ii += 1) {
    const uint32_t *in_tile = a + ii;
    uint32_t *out_tile = at + ii * rsat;
    for (size_t jj = 0; jj < m; jj += vl) {
      vl = __riscv_vsetvl_e32m8(m - jj);
      vuint32m8_t v_data = __riscv_vlse32_v_u32m8(in_tile, input_bstride, vl);
      __riscv_vse32_v_u32m8(out_tile, v_data, vl);
      in_tile += vl * rsa;
      out_tile += vl;
    }
  }
}

/* Transposes an M x N row-major matrix (pointed by `a`) to an N x M row-major
 * matrix (pointed by `at`) with vectorization along the M dimension.
 */
static void
pacc_transpose_mvec_e32_zve32x(size_t m, size_t n,
                              const uint32_t *GGML_RESTRICT a, size_t rsa,
                              uint32_t *GGML_RESTRICT at, size_t rsat) {

  size_t n_begin = 0;
  size_t n_end = n_begin + ((n - n_begin) / 8) * 8;

  pacc_transpose_mvec_x8_e32_zve32x(m, n_end - n_begin, a + n_begin, rsa,
                                   at + n_begin * rsat, rsat);

  n_begin = n_end;
  n_end = n_begin + ((n - n_begin) / 4) * 4;

  pacc_transpose_mvec_x4_e32_zve32x(m, n_end - n_begin, a + n_begin, rsa,
                                   at + n_begin * rsat, rsat);

  n_begin = n_end;
  n_end = n_begin + ((n - n_begin) / 2) * 2;

  pacc_transpose_mvec_x2_e32_zve32x(m, n_end - n_begin, a + n_begin, rsa,
                                   at + n_begin * rsat, rsat);

  n_begin = n_end;
  n_end = n;

  pacc_transpose_mvec_x1_e32_zve32x(m, n_end - n_begin, a + n_begin, rsa,
                                   at + n_begin * rsat, rsat);
}

/* Transposes an M x N row-major matrix (pointed by `a`) to an N x M row-major
 * matrix (pointed by `at`) using unit-strided loads and strided segment-8
 * stores. Vectorization is performed along the N dimension, and M is expected
 * to be a multiple of 8.
 */
static void
pacc_transpose_nvec_x8_e32_zve32x(size_t m, size_t n,
                                 const uint32_t *GGML_RESTRICT a, size_t rsa,
                                 uint32_t *GGML_RESTRICT at, size_t rsat) {
  size_t vl = 0;
  const ptrdiff_t output_seg_bstride = (ptrdiff_t)(rsat * sizeof(uint32_t));

  // NOLINTBEGIN(clang-analyzer-deadcode.DeadStores)
  vuint32m1_t vrow0 = __riscv_vundefined_u32m1();
  vuint32m1_t vrow1 = __riscv_vundefined_u32m1();
  vuint32m1_t vrow2 = __riscv_vundefined_u32m1();
  vuint32m1_t vrow3 = __riscv_vundefined_u32m1();
  vuint32m1_t vrow4 = __riscv_vundefined_u32m1();
  vuint32m1_t vrow5 = __riscv_vundefined_u32m1();
  vuint32m1_t vrow6 = __riscv_vundefined_u32m1();
  vuint32m1_t vrow7 = __riscv_vundefined_u32m1();
  // NOLINTEND(clang-analyzer-deadcode.DeadStores)

  for (size_t ii = 0; ii + 7 < m; ii += 8) {
    for (size_t jj = 0; jj < n; jj += vl) {
      const uint32_t *read_ptr = a + ii * rsa + jj;
      vl = __riscv_vsetvl_e32m1(n - jj);

      vrow0 = __riscv_vle32_v_u32m1(read_ptr, vl);
      read_ptr += rsa;
      vrow1 = __riscv_vle32_v_u32m1(read_ptr, vl);
      read_ptr += rsa;
      vrow2 = __riscv_vle32_v_u32m1(read_ptr, vl);
      read_ptr += rsa;
      vrow3 = __riscv_vle32_v_u32m1(read_ptr, vl);
      read_ptr += rsa;
      vrow4 = __riscv_vle32_v_u32m1(read_ptr, vl);
      read_ptr += rsa;
      vrow5 = __riscv_vle32_v_u32m1(read_ptr, vl);
      read_ptr += rsa;
      vrow6 = __riscv_vle32_v_u32m1(read_ptr, vl);
      read_ptr += rsa;
      vrow7 = __riscv_vle32_v_u32m1(read_ptr, vl);

      vuint32m1x8_t vrows = __riscv_vcreate_v_u32m1x8(
          vrow0, vrow1, vrow2, vrow3, vrow4, vrow5, vrow6, vrow7);

      __riscv_vssseg8e32_v_u32m1x8(at + (jj * rsat) + ii, output_seg_bstride,
                                   vrows, vl);
    }
  }
}

/* Transposes an M x N row-major matrix (pointed by `a`) to an N x M row-major
 * matrix (pointed by `at`) using unit-strided loads and strided segment-4
 * stores. Vectorization is performed along the N dimension, and M is expected
 * to be a multiple of 4.
 */
static void
pacc_transpose_nvec_x4_e32_zve32x(size_t m, size_t n,
                                 const uint32_t *GGML_RESTRICT a, size_t rsa,
                                 uint32_t *GGML_RESTRICT at, size_t rsat) {
  size_t vl = 0;
  const ptrdiff_t output_seg_bstride = (ptrdiff_t)(rsat * sizeof(uint32_t));

  // NOLINTBEGIN(clang-analyzer-deadcode.DeadStores)
  vuint32m2_t vrow0 = __riscv_vundefined_u32m2();
  vuint32m2_t vrow1 = __riscv_vundefined_u32m2();
  vuint32m2_t vrow2 = __riscv_vundefined_u32m2();
  vuint32m2_t vrow3 = __riscv_vundefined_u32m2();
  // NOLINTEND(clang-analyzer-deadcode.DeadStores)

  for (size_t ii = 0; ii + 3 < m; ii += 4) {
    for (size_t jj = 0; jj < n; jj += vl) {
      const uint32_t *read_ptr = a + ii * rsa + jj;
      vl = __riscv_vsetvl_e32m2(n - jj);
      vrow0 = __riscv_vle32_v_u32m2(read_ptr, vl);
      read_ptr += rsa;
      vrow1 = __riscv_vle32_v_u32m2(read_ptr, vl);
      read_ptr += rsa;
      vrow2 = __riscv_vle32_v_u32m2(read_ptr, vl);
      read_ptr += rsa;
      vrow3 = __riscv_vle32_v_u32m2(read_ptr, vl);

      vuint32m2x4_t vrows =
          __riscv_vcreate_v_u32m2x4(vrow0, vrow1, vrow2, vrow3);
      __riscv_vssseg4e32_v_u32m2x4(at + (jj * rsat) + ii, output_seg_bstride,
                                   vrows, vl);
    }
  }
}

/* Transposes an M x N row-major matrix (pointed by `a`) to an N x M row-major
 * matrix (pointed by `at`) using unit-strided loads and strided segment-2
 * stores. Vectorization is performed along the N dimension, and M is expected
 * to be a multiple of 2.
 */
static void
pacc_transpose_nvec_x2_e32_zve32x(size_t m, size_t n,
                                 const uint32_t *GGML_RESTRICT a, size_t rsa,
                                 uint32_t *GGML_RESTRICT at, size_t rsat) {
  size_t vl = 0;
  const ptrdiff_t output_seg_bstride = (ptrdiff_t)(rsat * sizeof(uint32_t));

  // NOLINTBEGIN(clang-analyzer-deadcode.DeadStores)
  vuint32m4_t vrow0 = __riscv_vundefined_u32m4();
  vuint32m4_t vrow1 = __riscv_vundefined_u32m4();
  // NOLINTEND(clang-analyzer-deadcode.DeadStores)

  for (size_t ii = 0; ii + 1 < m; ii += 2) {
    for (size_t jj = 0; jj < n; jj += vl) {
      const uint32_t *read_ptr = a + ii * rsa + jj;
      vl = __riscv_vsetvl_e32m4(n - jj);
      vrow0 = __riscv_vle32_v_u32m4(read_ptr, vl);
      read_ptr += rsa;
      vrow1 = __riscv_vle32_v_u32m4(read_ptr, vl);

      vuint32m4x2_t vrows = __riscv_vcreate_v_u32m4x2(vrow0, vrow1);
      __riscv_vssseg2e32_v_u32m4x2(at + (jj * rsat) + ii, output_seg_bstride,
                                   vrows, vl);
    }
  }
}

/* Transposes an M x N row-major matrix (pointed by `a`) to an N x M row-major
 * matrix (pointed by `at`) using unit-strided loads and strided stores.
 * Vectorization is performed along the N dimension.
 */
static void
pacc_transpose_nvec_x1_e32_zve32x(size_t m, size_t n,
                                 const uint32_t *GGML_RESTRICT a, size_t rsa,
                                 uint32_t *GGML_RESTRICT at, size_t rsat) {
  size_t vl = 0;
  const ptrdiff_t output_bstride = (ptrdiff_t)(rsat * sizeof(uint32_t));

  // NOLINTBEGIN(clang-analyzer-deadcode.DeadStores)
  vuint32m8_t vrow0 = __riscv_vundefined_u32m8();
  // NOLINTEND(clang-analyzer-deadcode.DeadStores)

  for (size_t ii = 0; ii < m; ii++) {
    for (size_t jj = 0; jj < n; jj += vl) {
      vl = __riscv_vsetvl_e32m8(n - jj);
      vrow0 = __riscv_vle32_v_u32m8(a + (ii + 0) * rsa + jj, vl);
      __riscv_vsse32_v_u32m8(at + (jj * rsat) + ii, output_bstride, vrow0, vl);
    }
  }
}

/* Transposes an M x N row-major matrix (pointed by `a`) to an N x M row-major
 * matrix (pointed by `at`) with vectorization along the N dimension.
 */
static void
pacc_transpose_nvec_e32_zve32x(size_t m, size_t n,
                              const uint32_t *GGML_RESTRICT a, size_t rsa,
                              uint32_t *GGML_RESTRICT at, size_t rsat) {

  size_t m_begin = 0;
  size_t m_end = m_begin + ((m - m_begin) / 8) * 8;

  pacc_transpose_nvec_x8_e32_zve32x(m_end - m_begin, n, a + m_begin * rsa, rsa,
                                   at + m_begin, rsat);

  m_begin = m_end;
  m_end = m_begin + ((m - m_begin) / 4) * 4;

  pacc_transpose_nvec_x4_e32_zve32x(m_end - m_begin, n, a + m_begin * rsa, rsa,
                                   at + m_begin, rsat);

  m_begin = m_end;
  m_end = m_begin + ((m - m_begin) / 2) * 2;

  pacc_transpose_nvec_x2_e32_zve32x(m_end - m_begin, n, a + m_begin * rsa, rsa,
                                   at + m_begin, rsat);

  m_begin = m_end;
  m_end = m;

  pacc_transpose_nvec_x1_e32_zve32x(m_end - m_begin, n, a + m_begin * rsa, rsa,
                                   at + m_begin, rsat);
}

void pacc_transpose_e32_zve32x(size_t m, size_t n,
                                       const uint32_t *GGML_RESTRICT a,
                                       size_t rsa, uint32_t *GGML_RESTRICT at,
                                       size_t rsat) {
  if (pacc_transpose_e32_is_mvec(m, n)) {
    pacc_transpose_mvec_e32_zve32x(m, n, a, rsa, at, rsat);
  } else {
    pacc_transpose_nvec_e32_zve32x(m, n, a, rsa, at, rsat);
  }
}

static inline void pacc_bf16_outer_tile32(size_t K, const __bf16 * GGML_RESTRICT a16,
                                          const __bf16 * GGML_RESTRICT b_tile, size_t row,
                                          size_t c0, size_t vl, float * GGML_RESTRICT out) {
    const int64_t k_tiles = 16;
    const int64_t k_step = ((int64_t) K + k_tiles - 1) / k_tiles;
    vfloat32m8_t acc = __riscv_vfmv_v_f_f32m8(0.0f, vl);
    for (int64_t k0 = 0; k0 < (int64_t) K; k0 += k_step) {
        const int64_t k1 = (k0 + k_step < (int64_t) K) ? (k0 + k_step) : (int64_t) K;
        vfloat32m8_t t = __riscv_vfmv_v_f_f32m8(0.0f, vl);
        for (int64_t k = k0; k < k1; k++) {
            const __bf16 a_s = a16[k];
            t = __riscv_vfwmaccbf16_vf_f32m8(t, a_s, __riscv_vle16_v_bf16m4(b_tile + k * row + c0, vl), vl);
        }
        acc = __riscv_vfadd_vv_f32m8(acc, t, vl);
    }
    __riscv_vse32_v_f32m8(out, acc, vl);
}

// bf16 packed outer (d128 structure): scalar a broadcast x packed columns, K-tiled,
// pure vector stores (no horizontal reduction). packed = [tile][K][tile_w] over the
// in-place repacked dense weight; full tiles are 64 wide.
// Processes the column range [g0, g0+w); g0 must lie inside one tile (tile start =
// g0 - g0%64) whose width is tile_w. w <= tile_w - g0%64.
void pacc_bf16_outer_packed(size_t K, const uint16_t * a,
                            const void * packed, float * out, size_t g0, size_t w, size_t tile_w) {
    const size_t vl = 32;
    const __bf16 * a16 = (const __bf16 *) a;
    // every tile before the last is 64 wide, so the tile base offset is unchanged
    const __bf16 * b0 = (const __bf16 *) packed + (g0 / 64) * K * 64;
    const size_t c0 = g0 % 64;
    if (tile_w == 64 && c0 == 0 && w == 64) {
        const int64_t k_tiles = 16;
        const int64_t k_step = ((int64_t) K + k_tiles - 1) / k_tiles;
        vfloat32m8_t acc0 = __riscv_vfmv_v_f_f32m8(0.0f, vl);
        vfloat32m8_t acc1 = __riscv_vfmv_v_f_f32m8(0.0f, vl);
        for (int64_t k0 = 0; k0 < (int64_t) K; k0 += k_step) {
            const int64_t k1 = (k0 + k_step < (int64_t) K) ? (k0 + k_step) : (int64_t) K;
            vfloat32m8_t t0 = __riscv_vfmv_v_f_f32m8(0.0f, vl);
            vfloat32m8_t t1 = __riscv_vfmv_v_f_f32m8(0.0f, vl);
            for (int64_t k = k0; k < k1; k++) {
                const __bf16 a_s = a16[k];
                const __bf16 * ba = b0 + k * 64;
                t0 = __riscv_vfwmaccbf16_vf_f32m8(t0, a_s, __riscv_vle16_v_bf16m4(ba, vl), vl);
                t1 = __riscv_vfwmaccbf16_vf_f32m8(t1, a_s, __riscv_vle16_v_bf16m4(ba + 32, vl), vl);
            }
            acc0 = __riscv_vfadd_vv_f32m8(acc0, t0, vl);
            acc1 = __riscv_vfadd_vv_f32m8(acc1, t1, vl);
        }
        __riscv_vse32_v_f32m8(out + g0,      acc0, vl);
        __riscv_vse32_v_f32m8(out + g0 + 32, acc1, vl);
        return;
    }
    for (size_t c = 0; c < w; c += vl) {
        const size_t v = MIN(vl, w - c);
        pacc_bf16_outer_tile32(K, a16, b0, tile_w, c0 + c, v, out + g0 + c);
    }
}
