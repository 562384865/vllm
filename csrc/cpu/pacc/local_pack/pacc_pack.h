// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#pragma once

#include <cstddef>
#include <cstdint>

void pacc_transpose_e16_zve32x(size_t m, size_t n, const uint16_t* a,
                               size_t rsa, uint16_t* at, size_t rsat);

void pacc_transpose_e32_zve32x(size_t m, size_t n, const uint32_t* a,
                               size_t rsa, uint32_t* at, size_t rsat);

void pacc_gather_transpose_e16_zve32x(size_t m, size_t n,
                                      const uint16_t* const* rows, uint16_t* at,
                                      size_t rsat);

void pacc_bf16_outer_packed(size_t K, const uint16_t* a, const void* packed,
                            float* out, size_t g0, size_t w, size_t tile_w);
