# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import ctypes
from pathlib import Path

import torch

from vllm import _cpu_ops as ops
from vllm.v1.attention.backends.utils import PAD_SLOT_ID

_FAST_LIB_PATH = Path(__file__).with_name("libdecodeblocks.so")
_FAST_LIB = None
_FAST_LIB_LOADED = False


def _fast_decode_lib():
    global _FAST_LIB, _FAST_LIB_LOADED
    if _FAST_LIB_LOADED:
        return _FAST_LIB
    _FAST_LIB_LOADED = True
    if not _FAST_LIB_PATH.is_file():
        return None
    try:
        lib = ctypes.CDLL(str(_FAST_LIB_PATH))
        i64p = ctypes.POINTER(ctypes.c_longlong)
        i32p = ctypes.POINTER(ctypes.c_int)
        lib.decode_blocks_create.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            i64p, i64p, i32p, i32p, i32p,
            ctypes.c_longlong, ctypes.c_longlong, i32p, i32p,
        ]
        lib.decode_blocks_create.restype = ctypes.c_void_p
        lib.decode_blocks_step.argtypes = [
            ctypes.c_void_p, ctypes.c_longlong, ctypes.c_longlong,
            ctypes.c_longlong, ctypes.c_longlong,
        ]
        lib.decode_blocks_destroy.argtypes = [ctypes.c_void_p]
        _FAST_LIB = lib
    except Exception:
        _FAST_LIB = None
    return _FAST_LIB


class CPUBlockTables:
    # Set by the elastic EP warmup so KV writes land in the null block.
    redirect_writes_to_null_block = False

    def __init__(
        self,
        block_sizes: list[int],
        max_num_reqs: int,
        max_num_batched_tokens: int,
        max_num_blocks_per_group: list[int],
        device: torch.device,
        slot_mapping_enabled: list[bool] | None = None,
        sliding_window_reach: list[int] | None = None,
    ):
        self.block_sizes = block_sizes
        self.max_num_reqs = max_num_reqs
        self.max_num_batched_tokens = max_num_batched_tokens
        self.device = device
        self.num_kv_cache_groups = len(self.block_sizes)
        assert len(max_num_blocks_per_group) == self.num_kv_cache_groups
        if slot_mapping_enabled is None:
            slot_mapping_enabled = [True] * self.num_kv_cache_groups
        assert len(slot_mapping_enabled) == self.num_kv_cache_groups
        self._slot_mapping_enabled = slot_mapping_enabled
        if sliding_window_reach is None:
            sliding_window_reach = [0] * self.num_kv_cache_groups
        assert len(sliding_window_reach) == self.num_kv_cache_groups
        self._sliding_window_reach = sliding_window_reach
        self.has_sliding_window_groups = any(r > 0 for r in sliding_window_reach)

        # num_kv_cache_groups x [max_num_reqs, max_num_blocks]
        self.block_tables: list[torch.Tensor] = []
        for max_num_blocks in max_num_blocks_per_group:
            block_table = torch.zeros(
                (self.max_num_reqs, max_num_blocks),
                dtype=torch.int32,
                device=device,
            )
            self.block_tables.append(block_table)
        self.block_tables_np = [table.numpy() for table in self.block_tables]
        self.num_blocks = torch.zeros(
            (self.num_kv_cache_groups, self.max_num_reqs),
            dtype=torch.int32,
            device=device,
        )
        self.num_blocks_np = self.num_blocks.numpy()

        # Block tables used for model's forward pass.
        # num_kv_cache_groups x [max_num_reqs, max_num_blocks]
        self.input_block_tables: list[torch.Tensor] = [
            torch.zeros_like(block_table) for block_table in self.block_tables
        ]
        self.input_block_tables_np = [t.numpy() for t in self.input_block_tables]
        self._decode_bt_views = None
        self._decode_slot_view = None
        self._fast_decode_ctx = None
        self._num_dirty_rows = 0
        self.slot_mappings = torch.zeros(
            self.num_kv_cache_groups,
            self.max_num_batched_tokens,
            dtype=torch.int64,
            device=self.device,
        )
        self.slot_mappings.fill_(PAD_SLOT_ID)
        self._slot_mappings_np = self.slot_mappings.numpy()
        self._slot_dirty_end = [0] * self.num_kv_cache_groups
        self._table_version = 0
        self._gather_cache_key = None
        self._gather_cache_out = None

    def append_block_ids(
        self,
        req_index: int,
        new_block_ids: tuple[list[int], ...],
        overwrite: bool,
    ) -> None:
        if not overwrite and not any(new_block_ids):
            return
        self._table_version += 1
        for i in range(self.num_kv_cache_groups):
            start = self.num_blocks_np[i, req_index] if not overwrite else 0
            block_ids = new_block_ids[i]
            if self.redirect_writes_to_null_block:
                block_ids = [0] * len(block_ids)
            end = start + len(block_ids)
            row_capacity = self.block_tables[i].shape[1]
            if end > row_capacity:
                raise RuntimeError(
                    f"Block table write for request {req_index}, group {i} exceeds "
                    f"row capacity ({end} > {row_capacity})"
                )
            self.block_tables_np[i][req_index, start:end] = block_ids
            self.num_blocks_np[i, req_index] = end

    def gather_block_tables(
        self,
        idx_mapping: torch.Tensor,
        num_reqs_padded: int,
        out: tuple[torch.Tensor, ...] | None = None,
        num_computed_tokens: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, ...]:
        """Gather the batch's block-table rows into the forward-pass tables.

        When num_computed_tokens ([max_num_reqs], indexed like the block tables)
        is given, sliding-window groups get every entry wholly below the window
        of the request's first scheduled token replaced by the null block. Those
        blocks may already have been freed by the sliding-window manager and
        reused, while attention kernels can still load them as part of a KV
        tile that straddles the window start: masked-out NaN in such a tile
        propagates into the output.
        """
        if self.num_kv_cache_groups == 0:
            return ()
        mask_sliding_window = (
            self.has_sliding_window_groups and num_computed_tokens is not None
        )
        num_reqs = idx_mapping.shape[0]
        num_rows = num_reqs_padded
        if out is None:
            if not mask_sliding_window and num_reqs == 1:
                cache_key = (
                    int(idx_mapping[0]),
                    self._table_version,
                    num_reqs_padded,
                    self._num_dirty_rows,
                )
                if self._gather_cache_key == cache_key:
                    if num_reqs_padded == 1:
                        views = self._decode_bt_views
                        if views is None:
                            views = tuple(
                                table[:1] for table in self.input_block_tables
                            )
                            self._decode_bt_views = views
                        return views
                    return tuple(
                        table[:num_reqs_padded] for table in self._gather_cache_out
                    )
            out = tuple(self.input_block_tables)
            if num_reqs == 1 and num_reqs_padded == 1:
                req_idx = int(idx_mapping.numpy()[0])
                computed_np = (
                    num_computed_tokens.numpy()
                    if mask_sliding_window and num_computed_tokens is not None
                    else None
                )
                for group_id in range(self.num_kv_cache_groups):
                    dst = self.input_block_tables_np[group_id][0]
                    dst[:] = 0
                    n = int(self.num_blocks_np[group_id][req_idx])
                    if n > 0:
                        dst[:n] = self.block_tables_np[group_id][req_idx, :n]
                    reach = self._sliding_window_reach[group_id]
                    if mask_sliding_window and reach > 0 and computed_np is not None:
                        first = int(computed_np[req_idx]) - reach
                        masked = (first if first > 0 else 0) // self.block_sizes[group_id]
                        if masked > 0:
                            dst[: min(masked, dst.shape[0])] = 0
                self._num_dirty_rows = 1
                if not mask_sliding_window:
                    self._gather_cache_key = (
                        req_idx,
                        self._table_version,
                        num_reqs_padded,
                        self._num_dirty_rows,
                    )
                    self._gather_cache_out = out
                views = self._decode_bt_views
                if views is None:
                    views = tuple(table[:1] for table in self.input_block_tables)
                    self._decode_bt_views = views
                return views
            num_rows = max(num_rows, self._num_dirty_rows)
            self._num_dirty_rows = num_reqs
            if not mask_sliding_window and num_reqs == 1:
                self._gather_cache_key = (
                    int(idx_mapping[0]),
                    self._table_version,
                    num_reqs_padded,
                    self._num_dirty_rows,
                )
                self._gather_cache_out = out
        else:
            assert len(out) == self.num_kv_cache_groups

        for group_id, output in enumerate(out):
            output[:num_rows].zero_()
            ops.gather_block_table_cpu(
                self.block_tables[group_id],
                output,
                idx_mapping,
                self.num_blocks[group_id],
                num_rows,
            )
            reach = self._sliding_window_reach[group_id]
            if mask_sliding_window and reach > 0 and num_reqs > 0:
                assert num_computed_tokens is not None
                first_positions = num_computed_tokens[idx_mapping].sub(reach)
                num_masked_blocks = first_positions.clamp_min_(0).div(
                    self.block_sizes[group_id], rounding_mode="floor"
                )
                block_indices = torch.arange(
                    output.shape[1], dtype=torch.int32, device=output.device
                )
                output[:num_reqs].masked_fill_(
                    block_indices.unsqueeze(0) < num_masked_blocks.unsqueeze(1), 0
                )
        return tuple(block_table[:num_reqs_padded] for block_table in out)

    def get_dummy_block_tables(self, num_reqs: int) -> tuple[torch.Tensor, ...]:
        # Zero the rows so dummy runs write mamba state to the reserved null
        # block rather than through the previous real step's (stale) block
        # ids, which may point at blocks since freed and reallocated.
        num_rows = max(num_reqs, self._num_dirty_rows)
        for block_table in self.input_block_tables:
            block_table[:num_rows].zero_()
        # Profiling may populate the returned rows with valid block IDs.
        self._num_dirty_rows = num_reqs
        return tuple(block_table[:num_reqs] for block_table in self.input_block_tables)

    def fast_decode_gather_slots(
        self,
        idx_mapping: torch.Tensor | None = None,
        positions: torch.Tensor | None = None,
        req_state_idx: int | None = None,
        position: int | None = None,
    ):
        if self.num_kv_cache_groups == 0 or self.has_sliding_window_groups:
            return None
        if req_state_idx is None or position is None:
            if idx_mapping is None or positions is None or idx_mapping.shape[0] != 1:
                return None
        lib = _fast_decode_lib()
        if lib is None:
            return None
        if self._fast_decode_ctx is None:
            groups = self.num_kv_cache_groups
            src_ptrs = (ctypes.c_longlong * groups)(
                *[int(t.ctypes.data) for t in self.block_tables_np]
            )
            dst_ptrs = (ctypes.c_longlong * groups)(
                *[int(t.ctypes.data) for t in self.input_block_tables_np]
            )
            src_strides = (ctypes.c_int * groups)(
                *[int(t.strides[0] // 4) for t in self.block_tables_np]
            )
            dst_strides = (ctypes.c_int * groups)(
                *[int(t.strides[0] // 4) for t in self.input_block_tables_np]
            )
            widths = (ctypes.c_int * groups)(
                *[int(t.shape[1]) for t in self.block_tables_np]
            )
            block_sizes = (ctypes.c_int * groups)(*[int(x) for x in self.block_sizes])
            enabled = (ctypes.c_int * groups)(
                *[1 if x else 0 for x in self._slot_mapping_enabled]
            )
            ctx = lib.decode_blocks_create(
                groups,
                self.max_num_reqs,
                self.max_num_batched_tokens,
                src_ptrs,
                dst_ptrs,
                src_strides,
                dst_strides,
                widths,
                int(self.num_blocks_np.ctypes.data),
                int(self._slot_mappings_np.ctypes.data),
                block_sizes,
                enabled,
            )
            if not ctx:
                return None
            self._fast_decode_ctx = ctx
        if req_state_idx is None or position is None:
            idx_mapping_np = idx_mapping.numpy()
            positions_np = positions.numpy()
            req_state_idx = int(idx_mapping_np[0])
            position = int(positions_np[0])
        prev_end = self._slot_dirty_end[0]
        lib.decode_blocks_step(
            self._fast_decode_ctx,
            req_state_idx,
            position,
            prev_end,
            PAD_SLOT_ID,
        )
        self._slot_dirty_end = [1] * self.num_kv_cache_groups
        if self._decode_bt_views is None:
            self._decode_bt_views = tuple(
                table[:1] for table in self.input_block_tables
            )
        if self._decode_slot_view is None:
            self._decode_slot_view = self.slot_mappings[:, :1]
        self._gather_cache_key = None
        return self._decode_bt_views, self._decode_slot_view

    def compute_slot_mappings(
        self,
        idx_mapping: torch.Tensor,
        query_start_loc: torch.Tensor,
        positions: torch.Tensor,
        num_tokens_padded: int,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.num_kv_cache_groups == 0:
            return (self.slot_mappings if out is None else out)[:, :num_tokens_padded]
        slot_mappings = self.slot_mappings if out is None else out
        if (
            out is None
            and self.num_kv_cache_groups > 0
            and idx_mapping.shape[0] == 1
            and num_tokens_padded >= 1
        ):
            query_start_loc_np = query_start_loc.numpy()
            num_tokens = int(query_start_loc_np[1])
            if int(query_start_loc_np[0]) == 0 and num_tokens == 1:
                idx_mapping_np = idx_mapping.numpy()
                positions_np = positions.numpy()
                slots_np = self._slot_mappings_np
                req_state_idx = int(idx_mapping_np[0])
                position = int(positions_np[0])
                version = self._table_version
                block_cache = getattr(self, "_decode_slot_block_cache", None)
                if block_cache is None:
                    block_cache = [None] * self.num_kv_cache_groups
                    self._decode_slot_block_cache = block_cache
                for group_id in range(self.num_kv_cache_groups):
                    slots = slots_np[group_id]
                    prev_end = self._slot_dirty_end[group_id]
                    if prev_end > 1:
                        slots[1:prev_end] = PAD_SLOT_ID
                    if not self._slot_mapping_enabled[group_id] or req_state_idx < 0:
                        slots[0] = PAD_SLOT_ID
                    else:
                        block_size = self.block_sizes[group_id]
                        block_idx = position // block_size
                        block_offset = position - block_idx * block_size
                        cached_block = block_cache[group_id]
                        if (
                            cached_block is not None
                            and cached_block[0] == version
                            and cached_block[1] == req_state_idx
                            and cached_block[2] == block_idx
                        ):
                            block_number = cached_block[3]
                        else:
                            block_number = int(
                                self.block_tables_np[group_id][req_state_idx, block_idx]
                            )
                            block_cache[group_id] = (
                                version,
                                req_state_idx,
                                block_idx,
                                block_number,
                            )
                        slots[0] = block_number * block_size + block_offset
                    self._slot_dirty_end[group_id] = 1
                view = getattr(self, "_decode_slot_view", None)
                if view is None or view.shape[1] != num_tokens_padded:
                    view = self.slot_mappings[:, :num_tokens_padded]
                    self._decode_slot_view = view
                return view
        for group_id in range(self.num_kv_cache_groups):
            ops.compute_slot_mapping_cpu(
                self.block_tables[group_id],
                slot_mappings[group_id],
                idx_mapping,
                query_start_loc,
                positions,
                self.block_sizes[group_id],
                self._slot_mapping_enabled[group_id],
                PAD_SLOT_ID,
            )
        if slot_mappings is self.slot_mappings:
            num_tokens = int(query_start_loc.numpy()[idx_mapping.shape[0]])
            self._slot_dirty_end = [num_tokens] * self.num_kv_cache_groups
        return slot_mappings[:, :num_tokens_padded]

    def get_dummy_slot_mappings(self, num_tokens: int) -> torch.Tensor:
        # Fill the entire slot_mappings tensor, not just the first `num_tokens` entries.
        # This is because the padding logic is complex and kernels may access beyond
        # the requested range.
        self.slot_mappings.fill_(PAD_SLOT_ID)
        return self.slot_mappings[:, :num_tokens]
