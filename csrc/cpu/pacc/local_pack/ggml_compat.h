// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Minimal ggml compatibility layer for the imported PACC local-pack kernels.
#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#define GGML_RESTRICT __restrict

#define GGML_ASSERT(x)                                                     \
  do {                                                                     \
    if (!(x)) {                                                            \
      std::fprintf(                                                        \
          stderr, "GGML_ASSERT(%s) failed at %s:%d\n", #x, __FILE__,       \
          __LINE__);                                                       \
      std::abort();                                                        \
    }                                                                      \
  } while (0)

#define GGML_ABORT(...)                                                    \
  do {                                                                     \
    std::fprintf(stderr, __VA_ARGS__);                                     \
    std::fprintf(stderr, "\n");                                            \
    std::abort();                                                          \
  } while (0)

#define GGML_UNUSED(x) (void)(x)

#define GGML_LOG_DEBUG(...) \
  do {                      \
  } while (0)
#define GGML_LOG_INFO(...) \
  do {                     \
  } while (0)

#ifndef MIN
#define MIN(a, b) ((a) < (b) ? (a) : (b))
#endif
#ifndef MAX
#define MAX(a, b) ((a) > (b) ? (a) : (b))
#endif

enum ggml_type {
  GGML_TYPE_F32 = 0,
  GGML_TYPE_F16 = 1,
  GGML_TYPE_Q4_0 = 2,
  GGML_TYPE_Q8_0 = 3,
  GGML_TYPE_BF16 = 4,
  GGML_TYPE_COUNT = 5,
};

static inline std::size_t ggml_type_size(enum ggml_type type) {
  switch (type) {
    case GGML_TYPE_F32:
      return 4;
    case GGML_TYPE_F16:
    case GGML_TYPE_BF16:
      return 2;
    case GGML_TYPE_Q4_0:
      return 18;
    case GGML_TYPE_Q8_0:
      return 34;
    default:
      return 0;
  }
}

static inline int64_t ggml_time_us() {
  using namespace std::chrono;
  return duration_cast<microseconds>(steady_clock::now().time_since_epoch())
      .count();
}
