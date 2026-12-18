#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""CPU smoke tests. Only use trusted source trees. This executes selected Python definitions."""

from __future__ import annotations

import argparse
import ast
import subprocess
import unittest
from functools import wraps
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("vllm", type=Path)
    parser.add_argument("ascend", type=Path)
    args = parser.parse_args()
    for repo, revision in (
        (args.vllm, "752a3a504485790a2e8491cacbb35c137339ad34"),
        (args.ascend, "9bf964cb4b87c8cd0d6852c41a55b3c29711fa95"),
    ):
        if subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip() != revision:
            parser.error(f"Expected {revision} in {repo}")
    if not __debug__:
        parser.error("Run without -O")
    v = args.vllm / "vllm"
    a = args.ascend / "vllm_ascend"
    ns = {"__name__": __name__}
    # Use dtype labels and the pinned version predicate without importing torch or the platform.
    exec(
        """
from abc import ABC, abstractmethod
from collections import defaultdict, deque
from collections.abc import Sequence
from dataclasses import dataclass, replace
from enum import IntEnum
from itertools import chain
from types import SimpleNamespace
import itertools, random, unittest
torch=SimpleNamespace(float32="float32", bfloat16="bfloat16", int8="int8", float16="float16")
BlockHashWithGroupId=BlockHash=bytes
_REGISTRY_KVCACHESPEC_LIST={}
def vllm_version_is(version): return version=="0.25.1"
""",
        ns,
    )

    def load(path, names):
        tree = ast.parse(path.read_text(), str(path))
        wanted = set(names.split())
        tree.body = [x for x in tree.body if isinstance(x, (ast.FunctionDef, ast.ClassDef)) and x.name in wanted]
        missing = wanted.difference(x.name for x in tree.body)
        if missing:
            raise RuntimeError(f"{path}: missing {missing}")
        exec(compile(tree, str(path), "exec"), ns)

    load(v / "utils/math_utils.py", "cdiv")
    load(
        v / "v1/kv_cache_interface.py",
        "_apply_alignment_padding KVQuantMode KVCacheSpec AttentionSpec FullAttentionSpec MLAAttentionSpec "
        "SlidingWindowSpec SlidingWindowMLASpec TQFullAttentionSpec HiddenStateCacheSpec",
    )
    load(v / "v1/kv_cache_spec_registry.py", "KVCacheSpecMetadata KVCacheSpecRegistry")
    load(v / "v1/core/kv_cache_utils.py", "KVCacheBlock FreeKVCacheBlockQueue make_block_hash_with_group_id")
    load(v / "v1/core/block_pool.py", "BlockHashToBlockMap BlockPool")
    load(
        v / "v1/core/single_type_kv_cache_manager.py",
        "SingleTypeKVCacheManager SlidingWindowManager FullAttentionManager CrossAttentionManager",
    )
    load(v / "v1/core/kv_cache_coordinator.py", "KVCacheCoordinator")
    load(a / "core/single_type_kv_cache_manager.py", "CompressAttentionManager")
    load(a / "core/sparse_compressor_state.py", "state_ranges CompressorStateManager")
    load(
        a / "core/kv_cache_interface.py",
        "AscendMLAAttentionSpec AscendSFAIndexerCacheSpec AscendSlidingWindowMLASpec "
        "AscendCompressorStateSpec register_ascend_kv_cache_specs",
    )
    load(
        a / "distributed/kv_transfer/kv_pool/ascend_store/config_data.py",
        "ChunkedTokenDatabase get_block_hashes infer_cache_family_ratio",
    )
    load(args.ascend / "tests/ut/core/test_sparse_compressor_state.py", "TestSparseState")
    tests = unittest.defaultTestLoader.loadTestsFromTestCase(ns["TestSparseState"])
    load(a / "models/deepseek_v4.py", "_use_sparse_state")
    # Run the pinned async backport with synthetic schedule/settle events.
    path = a / "patch/platform/patch_swa_inflight_free.py"
    tree = ast.parse(path.read_text(), str(path))
    tree.body = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef)
        and node.name in {"_remove_skipped_blocks", "_update_after_schedule", "_update_from_output"}
    ]
    ns.update(
        wraps=wraps,
        _inflight={},
        _orig_remove_skipped_blocks=ns["KVCacheCoordinator"].remove_skipped_blocks,
        _orig_update_after_schedule=Mock(),
        _orig_update_from_output=Mock(),
    )
    exec(compile(tree, str(path), "exec"), ns)

    class Wiring(unittest.TestCase):
        def test_inflight_reclaim(self):
            for size, count in [(2, 4), (8, 16)]:
                m = ns["TestSparseState"]().manager(size)
                coordinator = SimpleNamespace(single_type_managers=[m])
                batch = SimpleNamespace(num_scheduled_tokens={"q": 4096})
                for end in [4096, 8192]:
                    m.allocate_new_blocks("q", end, end)
                    ns["_update_after_schedule"](None, batch)
                for held in (2, 1):
                    ns["_update_from_output"](None, batch, None)
                    ns["_remove_skipped_blocks"](coordinator, "q", 8192)
                    self.assertEqual(256 - m.block_pool.get_num_free_blocks(), held * count)
                m.free("q")
                self.assertEqual(m.block_pool.get_num_free_blocks(), 256)

        def test_opt_in_and_fallback(self):
            flags = SimpleNamespace(VLLM_ASCEND_SPARSE_COMPRESSOR_STATE=False)
            ns.update(
                ascend_envs=flags,
                AscendDeviceType=SimpleNamespace(A3="A3"),
                get_ascend_device_type=lambda: "A3",
                logger=Mock(),
            )
            pc = SimpleNamespace(
                pipeline_parallel_size=1, decode_context_parallel_size=1, prefill_context_parallel_size=1
            )
            cfg = SimpleNamespace(
                cache_config=SimpleNamespace(block_size=32),
                additional_config={},
                scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=False),
                parallel_config=pc,
                kv_transfer_config=None,
                speculative_config=None,
            )
            enabled = ns["_use_sparse_state"]
            self.assertFalse(enabled(cfg))
            flags.VLLM_ASCEND_SPARSE_COMPRESSOR_STATE = True
            self.assertTrue(enabled(cfg))
            for component, attr, value in [
                (cfg, "speculative_config", object()),
                (pc, "pipeline_parallel_size", 2),
                (cfg, "additional_config", {"enable_dsa_cp": True}),
                (cfg.cache_config, "block_size", 64),
            ]:
                original = getattr(component, attr)
                setattr(component, attr, value)
                self.assertFalse(enabled(cfg))
                setattr(component, attr, original)
            t = SimpleNamespace(
                kv_connector="AscendStoreConnector",
                kv_load_failure_policy="fail",
                kv_connector_extra_config={"backend": "mooncake"},
            )
            cfg.kv_transfer_config = t
            self.assertTrue(enabled(cfg))
            for extra in ({"use_layerwise": True}, {"discard_partial_chunks": False}, {"backend": "memcache"}):
                t.kv_connector_extra_config = extra
                self.assertFalse(enabled(cfg))
            t.kv_connector_extra_config = {}
            t.kv_load_failure_policy = "recompute"
            self.assertFalse(enabled(cfg))
            t.kv_load_failure_policy = "fail"
            t.kv_connector = "MooncakeHybridConnector"
            self.assertFalse(enabled(cfg))

    tests.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(Wiring))
    result = unittest.TextTestRunner(verbosity=2).run(tests)
    if not result.wasSuccessful():
        raise SystemExit(1)
    print("CPU source tests only. No NPU, runtime imports, distributed scheduler or Mooncake service.")


if __name__ == "__main__":
    main()
