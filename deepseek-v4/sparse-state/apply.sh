#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Installer for YuanHua010808/codex-flow-notes. Embedded modifications to
# vllm-project/vllm-ascend v0.25.1rc1 are licensed under Apache-2.0.
# The patch modifies state allocation, registry, model selection, AscendStore
# null-page handling and unit tests. See LICENSE-APACHE-2.0 in this directory.
set -euo pipefail

usage() {
    echo 'Usage: bash apply.sh [--check | --revert] [vllm-ascend-source-dir] [-- command args...]'
}
fail() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }
mode=apply
case "${1:-}" in
    --check) mode=check; shift ;;
    --revert) mode=revert; shift ;;
    --help|-h) usage; exit 0 ;;
    --) ;;
    -*) usage >&2; exit 2 ;;
esac
target=.
if (( $# )) && [[ $1 != -- ]]; then target=$1; shift; fi
if (( $# )); then
    [[ $mode == apply && $1 == -- && $# -ge 2 ]] || { usage >&2; exit 2; }
    shift
fi
target=$(cd -- "$target" && pwd -P) || fail "Cannot open $target"
git_repo() { git -C "$target" "$@"; }
base=9bf964cb4b87c8cd0d6852c41a55b3c29711fa95
[[ $(git_repo rev-parse --show-toplevel) == "$target" ]] || fail "Pass the root of the vllm-ascend Git checkout"
[[ $(git_repo rev-parse HEAD) == "$base" ]] || fail "Expected vllm-ascend v0.25.1rc1 ($base)"
# Require the entire affected set to match either the base or this release.
# No resets, automatic stashing, fetching, package installs or index writes.
manifest() {
cat <<'FILES'
missing a5f172b503c8381ccb1e70aafa6ae3a261f739ae tests/ut/core/test_sparse_compressor_state.py
2243bd42b37814935304f24c6f16a20dd5f05651 ec9db2cfd0a8bc8cd30d3a04a08482eef88f0eac vllm_ascend/core/kv_cache_interface.py
missing 35825737b29c3f3b5fb0b94845c0baa3dcc94047 vllm_ascend/core/sparse_compressor_state.py
e9ec4cb29e48c3ed4eac0604470e6d7668d7fcc5 ae2ba69476ff92e8b7e4a33ff82e45008cf985a0 vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/config_data.py
9091be63b6de65ced5fcfdf31a4ae61a6557be90 1116d5d810e69c4dc2baecb98e02cccf78b3af5c vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/pool_worker.py
f6a111d5c97292a9a69d1179da9978101e80b55c 1974dcb48bb5b26a41d136b2390e59c4c97744d8 vllm_ascend/envs.py
c306278fd48de9db09bbc8534cc9a557d19408fc b07b0e5ed356a0af71871e15a283bb8366204d14 vllm_ascend/models/deepseek_v4.py
FILES
}
patch_data() {
cat <<'DSV4_PATCH'
diff --git a/tests/ut/core/test_sparse_compressor_state.py b/tests/ut/core/test_sparse_compressor_state.py
new file mode 100644
index 0000000000000000000000000000000000000000..a5f172b503c8381ccb1e70aafa6ae3a261f739ae
--- /dev/null
+++ b/tests/ut/core/test_sparse_compressor_state.py
@@ -0,0 +1,197 @@
+# SPDX-License-Identifier: Apache-2.0
+"""Exercise the real vLLM block pool and both compressor layouts."""
+
+import random
+import unittest
+from types import SimpleNamespace
+
+import torch
+from vllm.utils.math_utils import cdiv
+from vllm.v1.core.block_pool import BlockPool
+from vllm.v1.core.kv_cache_coordinator import KVCacheCoordinator
+from vllm.v1.core.single_type_kv_cache_manager import SlidingWindowManager
+from vllm.v1.kv_cache_spec_registry import KVCacheSpecRegistry
+
+from vllm_ascend.core.kv_cache_interface import (
+    AscendCompressorStateSpec,
+    AscendMLAAttentionSpec,
+    AscendSlidingWindowMLASpec,
+    register_ascend_kv_cache_specs,
+)
+from vllm_ascend.core.sparse_compressor_state import CompressorStateManager, state_ranges
+from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.config_data import ChunkedTokenDatabase
+
+
+class TestSparseState(unittest.TestCase):
+    def manager(self, size, caching=False, capacity=256):
+        window = 8 if size == 2 else 128
+        spec = AscendCompressorStateSpec(
+            block_size=size,
+            sliding_window=window,
+            num_kv_heads=1,
+            head_size=2048 if size == 2 else 1024,
+            dtype=torch.float32,
+        )
+        pool = BlockPool(num_gpu_blocks=capacity + 1, enable_caching=caching, hash_block_size=size)
+        return CompressorStateManager(
+            spec,
+            block_pool=pool,
+            enable_caching=caching,
+            kv_cache_group_id=0,
+            scheduler_block_size=4096,
+            max_admission_blocks_per_request=cdiv(4096 + window - 1, size) + 1,
+        )
+
+    def test_registry(self):
+        register_ascend_kv_cache_specs()
+        state = self.manager(2).kv_cache_spec
+        swa = AscendSlidingWindowMLASpec(
+            block_size=32, sliding_window=128, num_kv_heads=1, head_size=512, dtype=torch.bfloat16
+        )
+        self.assertIs(KVCacheSpecRegistry.get_manager_class(state.merge([state])), CompressorStateManager)
+        self.assertIs(KVCacheSpecRegistry.get_manager_class(swa), SlidingWindowManager)
+
+    def test_six_group_allocation(self):
+        register_ascend_kv_cache_specs()
+        common = dict(block_size=32, num_kv_heads=1, head_size=512, dtype=torch.bfloat16)
+        swa = AscendSlidingWindowMLASpec(**common, sliding_window=128)
+        for sparse, expected in ((False, 2849), (True, 309)):
+            spec_type = AscendCompressorStateSpec if sparse else AscendSlidingWindowMLASpec
+            specs = [
+                AscendMLAAttentionSpec(**common, compress_ratio=4),
+                AscendMLAAttentionSpec(**common, compress_ratio=128),
+                swa,
+                swa,
+                spec_type(block_size=2, sliding_window=8, num_kv_heads=1, head_size=2048, dtype=torch.float32),
+                spec_type(block_size=8, sliding_window=128, num_kv_heads=1, head_size=1024, dtype=torch.float32),
+            ]
+            pool = BlockPool(num_gpu_blocks=3001, enable_caching=False, hash_block_size=2)
+            managers = [
+                KVCacheSpecRegistry.get_manager_class(spec)(
+                    spec, block_pool=pool, enable_caching=False, kv_cache_group_id=i, scheduler_block_size=4096
+                )
+                for i, spec in enumerate(specs)
+            ]
+            coordinator = SimpleNamespace(single_type_managers=managers)
+            estimate = KVCacheCoordinator.get_num_blocks_to_allocate(
+                coordinator, "r", 4096, tuple([] for _ in specs), 0, 0, 4096
+            )
+            tables = KVCacheCoordinator.allocate_new_blocks(coordinator, "r", 4096, 4096)
+            self.assertEqual([len(t) for t in tables], [32, 1, 128, 128, 2048, 512])
+            self.assertEqual(estimate, expected)
+            self.assertEqual(3000 - pool.get_num_free_blocks(), expected)
+            for manager in managers:
+                manager.free("r")
+            self.assertEqual(pool.get_num_free_blocks(), 3000)
+
+    def test_first_4k(self):
+        for size, count in [(2, 4), (8, 16)]:
+            m = self.manager(size, capacity=count)
+            self.assertEqual(m.get_num_blocks_to_allocate("r", 4096, [], 0, 4096), count)
+            new = m.allocate_new_blocks("r", 4096, 4096)
+            self.assertEqual([b.is_null for b in new], [True] * (4096 // size - count) + [False] * count)
+            self.assertEqual(m.block_pool.get_num_free_blocks(), 0)
+            m.free("r")
+            self.assertEqual(m.block_pool.get_num_free_blocks(), count)
+
+    def test_mixed_async(self):
+        # Keep the preceding forward in flight. Independently check every page
+        # needed by the arch32 history loads and each crossed store boundary.
+        for size in (2, 8):
+            m = self.manager(size)
+            rng = random.Random(1234)
+            endpoints = {"a": (0, 0), "b": (0, 0)}
+            steps = [3001, 5, 1089, 1, 1, 4095, 3, 128, 127, 1, 7, 11] + [rng.randint(1, 4096) for _ in range(100)]
+            for step in steps:
+                for rid in endpoints:
+                    settled, start = endpoints[rid]
+                    end = start + (step if rid == "a" else rng.randint(1, 65))
+                    m.remove_skipped_blocks(rid, settled)
+                    old = m.req_to_blocks[rid]
+                    ratio = 4 if size == 2 else 128
+                    read_start = max(0, start // ratio * ratio - (4 if size == 2 else 0))
+                    for i in range(read_start // size, cdiv(start, size)):
+                        self.assertGreater(old[i].block_id, 0)
+                    predicted = m.get_num_blocks_to_allocate(rid, end, [], start, end)
+                    admission = m.get_num_blocks_to_allocate(rid, end, [], start, end, apply_admission_cap=True)
+                    self.assertGreaterEqual(admission, predicted)
+                    before = m.block_pool.get_num_free_blocks()
+                    new = m.allocate_new_blocks(rid, end, end)
+                    self.assertEqual(predicted, before - m.block_pool.get_num_free_blocks())
+                    self.assertEqual(len(new), cdiv(end, size) - cdiv(start, size))
+                    self.assertEqual(len(old), cdiv(end, size))
+                    stops = [start, end, *range((start // 4096 + 1) * 4096, end, 4096)]
+                    for stop in stops:
+                        left = max(0, stop - m.sliding_window + 1) // size
+                        self.assertTrue(all(b.block_id > 0 and b.ref_cnt == 1 for b in old[left : cdiv(stop, size)]))
+                    endpoints[rid] = (start, end)
+            for rid in endpoints:
+                m.free(rid)
+                m.free(rid)
+            self.assertEqual(m.block_pool.get_num_free_blocks(), 256)
+            self.assertTrue(all(b.ref_cnt == 0 for b in m.block_pool.blocks))
+
+    def test_apc_replay(self):
+        for size in (2, 8):
+            m = self.manager(size, True)
+            hashes = [i.to_bytes(8, "big") for i in range(8192 // size)]
+            req = SimpleNamespace(request_id="r", num_prompt_tokens=8193, block_hashes=hashes)
+            for end in (3000, 5000, 8192):
+                m.allocate_new_blocks("r", end, end)
+                m.cache_blocks(req, end)
+                m.remove_skipped_blocks("r", end)
+            m.free("r")
+            for length in (4096, 8192):
+                (hits,) = m.find_longest_cache_hit(hashes, length, [0], m.block_pool, m.kv_cache_spec, False, 4096)
+                self.assertEqual(len(hits), length // size)
+                before = m.block_pool.get_num_free_blocks()
+                estimate = m.get_num_blocks_to_allocate("r", length + 3001, hits, length, length + 3001)
+                m.add_local_computed_blocks("r", hits, length, 0)
+                m.allocate_new_blocks("r", length + 3001, length + 3001)
+                self.assertEqual(before - m.block_pool.get_num_free_blocks(), estimate)
+                m.free("r")
+                self.assertEqual(m.block_pool.get_num_free_blocks(), 256)
+
+    def test_external_prefix(self):
+        for size in (2, 8):
+            for length in (4095, 4096, 8191, 8192):
+                m = self.manager(size)
+                end = length + 3001
+                estimate = m.get_num_blocks_to_allocate("r", end, [], length, end)
+                m.add_local_computed_blocks("r", [], 0, length)
+                m.allocate_external_computed_blocks("r", 0, length)
+                m.allocate_new_blocks("r", end, end)
+                self.assertEqual(256 - m.block_pool.get_num_free_blocks(), estimate)
+                first = max(0, length - m.sliding_window + 1) // size
+                self.assertTrue(all(not b.is_null for b in m.req_to_blocks["r"][first : cdiv(length, size)]))
+                m.free("r")
+                self.assertEqual(m.block_pool.get_num_free_blocks(), 256)
+
+    def test_store_masks_and_null_guard(self):
+        for size in (2, 8):
+            m = self.manager(size)
+            blocks = m.allocate_new_blocks("r", 8192, 8192)
+            db = ChunkedTokenDatabase([], [size], None, True, size)
+            db.sparse_state_groups = {0}
+            hashes = [str(i) for i in range(len(blocks))]
+            mask = m.reachable_block_mask(0, len(blocks), 4096, m.kv_cache_spec, False)
+            ids = [b.block_id for b in blocks]
+
+            def chunks(db=db, hashes=hashes, ids=ids, **kw):
+                return list(db._iter_token_chunks(8192, hashes, block_ids=ids, **kw))
+
+            expected = [i for i in ids if i]
+            self.assertEqual(
+                [x[-1] for x in chunks(chunk_filter=lambda i, mask=mask, size=size: mask[i // size])], expected
+            )
+            self.assertEqual([x[-1] for x in chunks(skip_null_blocks=True)], expected)
+            with self.assertRaises(RuntimeError):
+                chunks()
+
+    def test_guard(self):
+        with self.assertRaises(ValueError):
+            state_ranges(0, 4096, 8, 128, 33)
+        m = self.manager(2)
+        m.use_eagle = True
+        with self.assertRaises(RuntimeError):
+            m.allocate_new_blocks("r", 4096, 4096)
diff --git a/vllm_ascend/core/kv_cache_interface.py b/vllm_ascend/core/kv_cache_interface.py
index 2243bd42b37814935304f24c6f16a20dd5f05651..ec9db2cfd0a8bc8cd30d3a04a08482eef88f0eac 100644
--- a/vllm_ascend/core/kv_cache_interface.py
+++ b/vllm_ascend/core/kv_cache_interface.py
@@ -13,6 +13,7 @@ from vllm.v1.kv_cache_interface import FullAttentionSpec, MLAAttentionSpec, Slid
 from vllm.v1.kv_cache_spec_registry import KVCacheSpecRegistry

 from vllm_ascend.core.single_type_kv_cache_manager import CompressAttentionManager
+from vllm_ascend.core.sparse_compressor_state import CompressorStateManager


 @dataclass(frozen=True, kw_only=True)
@@ -204,7 +205,17 @@ class AscendSlidingWindowMLASpec(SlidingWindowMLASpec):
         )


+@dataclass(frozen=True, kw_only=True)
+class AscendCompressorStateSpec(AscendSlidingWindowMLASpec):
+    """Preserve the SWA layout while selecting a dedicated state manager."""
+
+
 def register_ascend_kv_cache_specs() -> None:
+    KVCacheSpecRegistry.register(
+        kvcache_spec_cls=AscendCompressorStateSpec,
+        manager_class=CompressorStateManager,
+        uniform_type_base_spec=SlidingWindowMLASpec,
+    )
     KVCacheSpecRegistry.register(
         kvcache_spec_cls=AscendMLAAttentionSpec,
         manager_class=CompressAttentionManager,
diff --git a/vllm_ascend/core/sparse_compressor_state.py b/vllm_ascend/core/sparse_compressor_state.py
new file mode 100644
index 0000000000000000000000000000000000000000..35825737b29c3f3b5fb0b94845c0baa3dcc94047
--- /dev/null
+++ b/vllm_ascend/core/sparse_compressor_state.py
@@ -0,0 +1,144 @@
+# SPDX-License-Identifier: Apache-2.0
+"""Sparse physical pages for DeepSeek V4 compressor state only."""
+
+from collections import deque
+from collections.abc import Sequence
+from itertools import chain
+
+from vllm.utils.math_utils import cdiv
+from vllm.v1.core.kv_cache_utils import KVCacheBlock
+from vllm.v1.core.single_type_kv_cache_manager import SlidingWindowManager
+from vllm.v1.kv_cache_interface import SlidingWindowSpec
+
+
+def state_ranges(first: int, end: int, size: int, window: int, alignment: int) -> list[tuple[int, int]]:
+    """Absolute, non-overlapping page intervals to back in the appended suffix."""
+    if end <= first * size:
+        return []
+    if not alignment or alignment % size:
+        raise ValueError("Compressor state requires a page-aligned hybrid coordinator")
+    # Save every potential APC/Store checkpoint, including those inside a
+    # chunk. The last (possibly partial) window feeds the next forward.
+    checkpoints = range((first * size // alignment + 1) * alignment, end, alignment)
+    ranges = []
+    for stop in chain(checkpoints, (end,)):
+        lo = max(first, (stop - window + 1) // size)
+        hi = cdiv(stop, size)
+        if lo < hi:
+            ranges.append((lo, hi))
+            first = hi
+    return ranges
+
+
+class CompressorStateManager(SlidingWindowManager):
+    """Use the original logical table and track physical pages across holes."""
+
+    def __init__(self, kv_cache_spec: SlidingWindowSpec, **kwargs) -> None:
+        super().__init__(kv_cache_spec, **kwargs)
+        if self._null_block.block_id != 0 or (self.block_size, self.sliding_window) not in ((2, 8), (8, 128)):
+            raise ValueError("Unexpected DeepSeek V4 compressor state layout")
+        self._live: dict[str, deque[int]] = {}
+
+    def _plan(self, first: int, end: int) -> list[tuple[int, int]]:
+        if self.use_eagle:
+            raise RuntimeError("Sparse compressor state cannot be used with speculative decoding")
+        return state_ranges(first, end, self.block_size, self.sliding_window, self.scheduler_block_size)
+
+    def get_num_blocks_to_allocate(
+        self,
+        request_id: str,
+        num_tokens: int,
+        new_computed_blocks: Sequence[KVCacheBlock],
+        total_computed_tokens: int,
+        num_tokens_main_model: int,
+        apply_admission_cap: bool = False,
+    ) -> int:
+        # Keep the parent's evictable-hit charges and external-load allocation.
+        # Only replace its dense estimate for the *new* forward suffix.
+        dense = super().get_num_blocks_to_allocate(
+            request_id,
+            num_tokens,
+            new_computed_blocks,
+            total_computed_tokens,
+            num_tokens_main_model,
+            apply_admission_cap=False,
+        )
+        size = self.block_size
+        first = max(
+            len(self.req_to_blocks.get(request_id, ())) + len(new_computed_blocks), cdiv(total_computed_tokens, size)
+        )
+        extra = max(0, cdiv(num_tokens, size) - first)
+        if not extra:
+            return dense
+        if apply_admission_cap:
+            # Full-sequence admission is a peak estimate, not a single chunk.
+            # Bound a settled tail + two asynchronous forwards, allowing every
+            # crossed checkpoint and page rounding at each chunk end.
+            cap = self._max_admission_blocks_per_request
+            span = min(extra, cap) if cap is not None else extra
+            checkpoints = cdiv(2 * span * size, self.scheduler_block_size)
+            physical = min(extra, (3 + checkpoints) * (cdiv(self.sliding_window - 1, size) + 1))
+        else:
+            physical = sum(hi - lo for lo, hi in self._plan(first, num_tokens))
+        return dense - extra + physical
+
+    def add_local_computed_blocks(
+        self,
+        request_id: str,
+        new_computed_blocks: Sequence[KVCacheBlock],
+        num_local_computed_tokens: int,
+        num_external_computed_tokens: int,
+    ) -> None:
+        super().add_local_computed_blocks(
+            request_id, new_computed_blocks, num_local_computed_tokens, num_external_computed_tokens
+        )
+        start = self.get_num_skipped_tokens(num_local_computed_tokens + num_external_computed_tokens) // self.block_size
+        blocks = self.req_to_blocks[request_id]
+        self._live[request_id] = deque(i for i in range(start, len(blocks)) if not blocks[i].is_null)
+
+    def allocate_external_computed_blocks(
+        self, request_id: str, num_local_computed_tokens: int, num_external_computed_tokens: int
+    ) -> None:
+        blocks = self.req_to_blocks[request_id]
+        first = len(blocks)
+        super().allocate_external_computed_blocks(request_id, num_local_computed_tokens, num_external_computed_tokens)
+        self._live[request_id].extend(range(first, len(blocks)))
+
+    def allocate_new_blocks(self, request_id: str, num_tokens: int, num_tokens_main_model: int) -> list[KVCacheBlock]:
+        blocks = self.req_to_blocks[request_id]
+        first = len(blocks)
+        if first * self.block_size >= num_tokens:
+            return []
+        ranges = self._plan(first, num_tokens)
+        pages = self.block_pool.get_new_blocks(sum(hi - lo for lo, hi in ranges))
+        new = [self._null_block] * (cdiv(num_tokens, self.block_size) - first)
+        live = self._live.setdefault(request_id, deque())
+        offset = 0
+        for lo, hi in ranges:
+            new[lo - first : hi - first] = pages[offset : offset + hi - lo]
+            offset += hi - lo
+            live.extend(range(lo, hi))
+        blocks.extend(new)
+        return new
+
+    def remove_skipped_blocks(
+        self, request_id: str, total_computed_tokens: int, num_prompt_tokens: int | None = None
+    ) -> None:
+        # The Ascend inflight backport supplies *processed* tokens here.
+        # A backwards walk stopping at the first null would leak older tails.
+        live = self._live.get(request_id)
+        if not live:
+            return
+        cutoff = self.get_num_skipped_tokens(total_computed_tokens) // self.block_size
+        blocks = self.req_to_blocks[request_id]
+        freed = []
+        while live and live[0] < cutoff:
+            index = live.popleft()
+            freed.append(blocks[index])
+            blocks[index] = self._null_block
+        if freed:
+            self.block_pool.free_blocks(reversed(freed))
+
+    def pop_blocks_for_free(self, request_id: str) -> list[KVCacheBlock]:
+        blocks = super().pop_blocks_for_free(request_id)
+        return [blocks[i] for i in self._live.pop(request_id, ())]
diff --git a/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/config_data.py b/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/config_data.py
index e9ec4cb29e48c3ed4eac0604470e6d7668d7fcc5..ae2ba69476ff92e8b7e4a33ff82e45008cf985a0 100644
--- a/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/config_data.py
+++ b/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/config_data.py
@@ -279,6 +279,7 @@ class ChunkedTokenDatabase:
         self.hash_block_size = self.block_size[0] if hash_block_size is None else hash_block_size
         self._key_prefix_cache: dict[tuple[int, str, str], str] = {}
         self.cache_coordinator: Any | None = None
+        self.sparse_state_groups: set[int] = set()

     def _get_key_prefix(
         self,
@@ -509,6 +510,8 @@ class ChunkedTokenDatabase:
                 block_id = block_ids[block_idx]
                 if skip_null_blocks and block_id <= 0:
                     continue
+                if block_id <= 0 and kv_cache_group_id in self.sparse_state_groups:
+                    raise RuntimeError("Cannot transfer sparse compressor state through a null page")
             shard_allows = (
                 shard_rank is None
                 or shard_size is None
diff --git a/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/pool_worker.py b/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/pool_worker.py
index 9091be63b6de65ced5fcfdf31a4ae61a6557be90..1116d5d810e69c4dc2baecb98e02cccf78b3af5c 100644
--- a/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/pool_worker.py
+++ b/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/pool_worker.py
@@ -25,6 +25,7 @@ from vllm.v1.kv_cache_interface import (
     UniformTypeKVCacheSpecs,
 )

+from vllm_ascend.core.kv_cache_interface import AscendCompressorStateSpec
 from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend import (
     backend_map,
 )
@@ -290,6 +291,14 @@ class KVPoolWorker:
         )
         self.cache_coordinator = self._build_cache_coordinator(vllm_config)
         self.token_database.cache_coordinator = self.cache_coordinator
+        if self.cache_coordinator is not None:
+            self.token_database.sparse_state_groups = {
+                i
+                for i, spec in enumerate(self.cache_coordinator.group_effective_specs)
+                if isinstance(spec, AscendCompressorStateSpec)
+            }
+            if self.token_database.sparse_state_groups and self.cache_transfer_granularity != 4096:
+                raise ValueError("Sparse compressor state requires 4096-token AscendStore checkpoints")

     def _init_backend(self, parallel_config, extra_config) -> None:
         backend = backend_map.get(self.backend.lower())
@@ -1506,7 +1515,12 @@ class KVPoolWorker:
             if current_event is None:
                 current_event = torch.npu.Event()
                 current_event.record()
-            request.skip_null_blocks_by_group = self.group_uses_align_state
+            # Historical APC hits can have holes at earlier checkpoints.
+            # Skip them on save only. A selected load must have a real destination.
+            request.skip_null_blocks_by_group = [
+                aligned or i in self.token_database.sparse_state_groups
+                for i, aligned in enumerate(self.group_uses_align_state)
+            ]
             request.current_event = current_event
             send_thread.add_stored_request(request.req_id)
             send_thread.add_request(request)
diff --git a/vllm_ascend/envs.py b/vllm_ascend/envs.py
index f6a111d5c97292a9a69d1179da9978101e80b55c..1974dcb48bb5b26a41d136b2390e59c4c97744d8 100644
--- a/vllm_ascend/envs.py
+++ b/vllm_ascend/envs.py
@@ -28,6 +28,8 @@ from typing import Any
 # begin-env-vars-definition

 env_variables: dict[str, Callable[[], Any]] = {
+    # Opt in to sparse DeepSeek V4 compressor state pages on Ascend A3.
+    "VLLM_ASCEND_SPARSE_COMPRESSOR_STATE": lambda: bool(int(os.getenv("VLLM_ASCEND_SPARSE_COMPRESSOR_STATE", "0"))),
     # max compile thread number for package building. Usually, it is set to
     # the number of CPU cores. If not set, the default value is None, which
     # means all number of CPU cores will be used.
diff --git a/vllm_ascend/models/deepseek_v4.py b/vllm_ascend/models/deepseek_v4.py
index c306278fd48de9db09bbc8534cc9a557d19408fc..b07b0e5ed356a0af71871e15a283bb8366204d14 100644
--- a/vllm_ascend/models/deepseek_v4.py
+++ b/vllm_ascend/models/deepseek_v4.py
@@ -43,6 +43,7 @@ from vllm.distributed import (
     get_tensor_model_parallel_world_size,
     tensor_model_parallel_all_gather,
 )
+from vllm.logger import init_logger
 from vllm.model_executor.layers.activation import SiluAndMul, SiluAndMulWithClamp
 from vllm.model_executor.layers.fused_moe import FusedMoE, fused_moe_make_expert_params_mapping
 from vllm.model_executor.layers.layernorm import RMSNorm
@@ -78,8 +79,9 @@ from vllm.transformers_utils.configs.deepseek_v4 import DeepseekV4Config
 from vllm.v1.attention.backends.mla.sparse_swa import DeepseekV4SWACache as VllmDeepseekV4SWACache
 from vllm.v1.kv_cache_interface import KVCacheSpec

+from vllm_ascend import envs as ascend_envs
 from vllm_ascend.ascend_config import get_ascend_config
-from vllm_ascend.core.kv_cache_interface import AscendSlidingWindowMLASpec
+from vllm_ascend.core.kv_cache_interface import AscendCompressorStateSpec, AscendSlidingWindowMLASpec
 from vllm_ascend.ops.dsa import AscendDeepseekSparseAttention, DSAModules
 from vllm_ascend.ops.rope_dsv4 import ComplexExpRotaryEmbedding
 from vllm_ascend.ops.triton.mul_add import muls_add_triton
@@ -89,8 +91,43 @@ from vllm_ascend.utils import (
     extract_dsv4_layer_index,
     get_ascend_device_type,
     get_dsv4_compress_ratio,
+    vllm_version_is,
 )

+logger = init_logger(__name__)
+
+
+def _use_sparse_state(config: VllmConfig) -> bool:
+    if not ascend_envs.VLLM_ASCEND_SPARSE_COMPRESSOR_STATE:
+        return False
+    pc = config.parallel_config
+    transfer = config.kv_transfer_config
+    extra = transfer.kv_connector_extra_config if transfer is not None else {}
+    supported = (
+        vllm_version_is("0.25.1")
+        and get_ascend_device_type() == AscendDeviceType.A3
+        and config.cache_config.block_size == 32
+        and not config.scheduler_config.disable_hybrid_kv_cache_manager
+        and config.speculative_config is None
+        and pc.pipeline_parallel_size == pc.decode_context_parallel_size == pc.prefill_context_parallel_size == 1
+        and not (config.additional_config or {}).get("enable_dsa_cp", False)
+        and (
+            transfer is None
+            or (
+                transfer.kv_connector in ("AscendStoreConnector", "MooncakeConnectorStoreV1")
+                and transfer.kv_load_failure_policy == "fail"
+                and extra.get("backend", "mooncake").lower() == "mooncake"
+                and not extra.get("use_layerwise", False)
+                and extra.get("discard_partial_chunks", True) is True
+            )
+        )
+    )
+    if supported:
+        logger.info_once("DeepSeek V4 sparse compressor state enabled (experimental)")
+    else:
+        logger.warning_once("Unsupported sparse compressor state configuration, using dense allocation")
+    return supported
+

 def _get_ascend_dsa_backend():
     # Keep this lazy to avoid vLLM model-inspection circular imports.
@@ -124,7 +161,8 @@ class AscendCompressorStateCache(CompressorStateCache):
         pads = _dsv4_block_sizes()[vllm_config.cache_config.block_size][1]
         page_size_padded = pads[0] if self.state_dim == 2 * 256 and self.compress_ratio == 4 else pads[1]

-        return AscendSlidingWindowMLASpec(
+        spec = AscendCompressorStateSpec if _use_sparse_state(vllm_config) else AscendSlidingWindowMLASpec
+        return spec(
             block_size=self.block_size,
             num_kv_heads=1,
             head_size=self.state_dim,
DSV4_PATCH
}
detect_state() {
    local before after file path sha state= current
    while read -r before after file; do
        path="$target/$file"
        [[ ! -L $path && $(realpath -m -- "$path") == "$path" ]] || fail "Unexpected link in $file"
        git_repo diff --cached --quiet HEAD -- "$file" || fail "Staged edits in $file"
        sha=missing
        if [[ -e $path ]]; then
            [[ -f $path ]] || fail "Not a regular file: $file"
            sha=$(git_repo hash-object --no-filters -- "$file")
        fi
        if [[ $sha == "$before" ]]; then current=original
        elif [[ $sha == "$after" ]]; then current=patched
        else fail "Local edits or different patch in $file. No overwrite."
        fi
        [[ -z $state || $state == "$current" ]] || fail "Mixed patch state at $file. No overwrite."
        state=$current
    done < <(manifest)
    [[ -n $state ]] || fail "Empty manifest"
    printf '%s\n' "$state"
}
state=$(detect_state)
direction=()
if [[ $state == patched ]]; then direction=(--reverse); fi
patch_data | git_repo apply --check "${direction[@]}" -
if [[ $mode == check ]]; then
    echo "OK: $state (vllm-ascend v0.25.1rc1). Runtime requires vllm v0.25.1."
    exit 0
fi
desired=patched
if [[ $mode == revert ]]; then desired=original; fi
if [[ $state != "$desired" ]]; then
    patch_data | git_repo apply "${direction[@]}" -
    [[ $(detect_state) == "$desired" ]] || fail "Unexpected file contents after patch"
fi
echo "OK: $desired ($target)"
if [[ $desired == patched ]]; then
    if (( $# )); then
        export VLLM_ASCEND_SPARSE_COMPRESSOR_STATE=1
        exec "$@"
    fi
    echo 'Before restarting a service using this checkout, run:'
    echo 'export VLLM_ASCEND_SPARSE_COMPRESSOR_STATE=1'
fi
