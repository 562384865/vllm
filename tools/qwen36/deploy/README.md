# Unified address-space PACC dependencies

The unified PACC library is built from two external source trees:

- `llama-library` branch `unified-addr-async`, commit
  `adc63da5ee86b65c1338bb64f654feb7b490f66b` (base `1905175` plus unified async changes).
  No local patch is required.
- `runtime` commit `f78a64300c5093042800b27a75d0b0f93590f5c4`
  (`runtime/pacc` provides `pacc_control.c` and the kernel-submit runtime)

Check out the exact commits before building:

```bash
git clone -b unified-addr-async https://github.com/562384865/llama-library.git \
  /path/to/llama-library
git -C /path/to/llama-library checkout adc63da5ee86b65c1338bb64f654feb7b490f66b
```

Build the PIC static library:

```bash
LLAMA_LIBRARY_DIR=/path/to/unified_addr_space/llama-library \
PACC_RUNTIME_DIR=/path/to/unified_addr_space/runtime/pacc \
OUT=/path/to/output \
CLANG=/path/to/riscv-clang \
AR=/path/to/riscv-ar \
bash tools/qwen36/deploy/build_pacc_library.sh
```

Expected patched header:

```text
a47aa0f9db14904a8be93d612422fdf85fa5e460def94e78f749bbd77d5d08d3  pacc_matmul.h
```

The deployed unified artifact (`b2p02` `primary-unified-all` / `pacc-upgrade-45`
`libpacc_async.a`) has archive SHA-256:

```text
bc66707546a0c881c82f04ebd6abac336dfbbf1008e1da990cd2d0e6df674737  libpacc_library_pic.a
```

`ar` stores object timestamps, so a local rebuild can produce identical object
files but a different archive byte hash; compare object hashes or the patched
header when rebuilding.

The unified scheme uses the kernel driver (`/dev/pacc0..3`, ioctl
`PACC_IOC_INIT_SCHEDULE` / `PACC_IOC_CREATE_BO_NEW` / `PACC_IOC_GET_SIGNAL`) and
does not use the legacy `pacc_runnerd` / `send_pacc_runnerd.sh` workflow.
