import importlib.util
import ast
import os
from pathlib import Path
import sys
import unittest
from unittest import mock

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SAE_PROBE_PATH = PROJECT_ROOT / "sae_probe.py"
EVALUATION_PATH = PROJECT_ROOT / "Evaluation.py"
_DISTRIBUTED_PATH = Path(__file__).resolve().parents[1] / "SAESTEER" / "distributed.py"
_SPEC = importlib.util.spec_from_file_location("saesteer_distributed_under_test", _DISTRIBUTED_PATH)
_DISTRIBUTED = importlib.util.module_from_spec(_SPEC)
assert _SPEC.loader is not None
sys.modules[_SPEC.name] = _DISTRIBUTED
_SPEC.loader.exec_module(_DISTRIBUTED)

DistributedContext = _DISTRIBUTED.DistributedContext
build_torchrun_command = _DISTRIBUTED.build_torchrun_command
build_torchrun_env = _DISTRIBUTED.build_torchrun_env
in_torchrun = _DISTRIBUTED.in_torchrun
parse_gpu_list = _DISTRIBUTED.parse_gpu_list
probe_ids_for_rank = _DISTRIBUTED.probe_ids_for_rank
rank_shard = _DISTRIBUTED.rank_shard
relaunch_with_torchrun_if_needed = _DISTRIBUTED.relaunch_with_torchrun_if_needed
resolve_requested_gpus = _DISTRIBUTED.resolve_requested_gpus
stack_indexed_latents = _DISTRIBUTED.stack_indexed_latents
should_relaunch_with_torchrun = (
    _DISTRIBUTED.should_relaunch_with_torchrun
)


class _FakeArray:
    def __init__(self, values):
        self._values = values

    def __getitem__(self, key):
        if isinstance(key, tuple):
            rows, column = key
            if rows != slice(None):
                raise AssertionError(f"Unsupported fake array slice: {key!r}")
            return _FakeArray([row[column] for row in self._values])
        return self._values[key]

    def tolist(self):
        return self._values


class _FakeNumpy:
    float32 = "float32"
    int64 = "int64"

    @staticmethod
    def asarray(values, dtype=None):
        del dtype
        if isinstance(values, _FakeArray):
            return values
        return _FakeArray(list(values))

    @staticmethod
    def stack(values):
        return _FakeArray([value.tolist() for value in values])


class DistributedUtilsTests(unittest.TestCase):
    def test_parse_gpu_list_accepts_commas_and_spaces(self):
        self.assertEqual(parse_gpu_list("0,1"), ["0", "1"])
        self.assertEqual(parse_gpu_list("0, 1,2"), ["0", "1", "2"])

    def test_parse_gpu_list_drops_empty_and_duplicates(self):
        self.assertEqual(parse_gpu_list("0,,1,0, 2 "), ["0", "1", "2"])

    def test_parse_gpu_list_rejects_negative_ids(self):
        with self.assertRaises(ValueError):
            parse_gpu_list("0,-1")

    @mock.patch.dict(os.environ, {"SAE_SSV_GPUS": "2,3", "SAE_SSV_GPU": "5"}, clear=True)
    def test_resolve_requested_gpus_prefers_multi_gpu_env(self):
        self.assertEqual(resolve_requested_gpus(cli_gpus=None, cli_gpu=None), ["2", "3"])

    @mock.patch.dict(os.environ, {"SAE_SSV_GPU": "5"}, clear=True)
    def test_resolve_requested_gpus_keeps_single_gpu_env(self):
        self.assertEqual(resolve_requested_gpus(cli_gpus=None, cli_gpu=None), ["5"])

    @mock.patch.dict(os.environ, {"SAE_SSV_GPUS": "2,3"}, clear=True)
    def test_resolve_requested_gpus_prefers_cli_gpus(self):
        self.assertEqual(resolve_requested_gpus(cli_gpus="0,1", cli_gpu=None), ["0", "1"])

    @mock.patch.dict(os.environ, {}, clear=True)
    def test_resolve_requested_gpus_uses_cli_gpu(self):
        self.assertEqual(resolve_requested_gpus(cli_gpus=None, cli_gpu="4"), ["4"])

    @mock.patch.dict(os.environ, {"SAE_SSV_GPUS": "0,1"}, clear=True)
    def test_resolve_requested_gpus_prefers_cli_gpu_over_multi_gpu_env(self):
        self.assertEqual(resolve_requested_gpus(cli_gpus=None, cli_gpu="5"), ["5"])

    def test_pre_torch_gpu_bootstrap_prefers_cli_gpu_over_multi_gpu_env(self):
        source = SAE_PROBE_PATH.read_text(encoding="utf-8")
        gpus_index = source.index('_pre_torch_parse_gpu_arg("--gpus")')
        gpu_index = source.index('_pre_torch_parse_gpu_arg("--gpu")')
        env_multi_index = source.index('os.environ.get("SAE_SSV_GPUS")')
        env_single_index = source.index('os.environ.get("SAE_SSV_GPU", "5")')

        self.assertLess(gpus_index, gpu_index)
        self.assertLess(gpu_index, env_multi_index)
        self.assertLess(env_multi_index, env_single_index)

    def test_tokenlevel_distributed_guard_runs_before_dataset_loading(self):
        source = SAE_PROBE_PATH.read_text(encoding="utf-8")
        tree = ast.parse(source)
        main_fn = next(
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.FunctionDef) and node.name == "main"
        )
        load_dataset_line = next(
            node.lineno
            for node in ast.walk(main_fn)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "load_task_datasets"
        )
        guard_lines = [
            node.lineno
            for node in ast.walk(main_fn)
            if isinstance(node, ast.Raise)
            and "Token-level and PSR training are not supported with multi-GPU yet"
            in ast.get_source_segment(source, node)
        ]

        self.assertTrue(guard_lines)
        self.assertLess(min(guard_lines), load_dataset_line)

    def test_skip_generation_flag_controls_final_generation(self):
        source = SAE_PROBE_PATH.read_text(encoding="utf-8")

        self.assertIn('"--skip-generation"', source)
        self.assertIn('"SAE_SSV_SKIP_GENERATION"', source)
        self.assertIn('"skip_generation": SKIP_GENERATION', source)
        self.assertIn("if not SKIP_GENERATION:\n        generate_and_save_outputs(", source)
        self.assertIn("if SKIP_GENERATION:\n        source_test_texts = []", source)

    def test_reuse_ssv_and_skip_generation_are_rejected_before_dataset_loading(self):
        source = SAE_PROBE_PATH.read_text(encoding="utf-8")
        tree = ast.parse(source)
        main_fn = next(
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.FunctionDef) and node.name == "main"
        )
        load_dataset_line = next(
            node.lineno
            for node in ast.walk(main_fn)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "load_task_datasets"
        )
        guard_lines = [
            node.lineno
            for node in ast.walk(main_fn)
            if isinstance(node, ast.Raise)
            and "--reuse-ssv only regenerates outputs from a checkpoint"
            in ast.get_source_segment(source, node)
        ]

        self.assertTrue(guard_lines)
        self.assertLess(min(guard_lines), load_dataset_line)

    def test_generation_outputs_are_sharded_and_merged_across_ranks(self):
        source = SAE_PROBE_PATH.read_text(encoding="utf-8")
        generation_source = source[
            source.index("def generate_and_save_outputs("):source.index("def load_trained_ssv_payload(")
        ]

        self.assertIn("rank_shard(", generation_source)
        self.assertIn("assigned_indices", generation_source)
        self.assertIn("DIST_CTX.all_gather_object(indexed_results)", generation_source)
        self.assertIn("_merge_indexed_generation_results(gathered_results)", generation_source)
        self.assertNotIn("if not DIST_CTX.is_main:\n        return", generation_source)

    def test_tokenlevel_reuse_generation_can_run_distributed(self):
        source = SAE_PROBE_PATH.read_text(encoding="utf-8")

        self.assertIn(
            'if STEERING_METHOD in {"tokenlevel", "psr"} and DIST_CTX.is_distributed and not REUSE_SSV:',
            source,
        )

    def test_evaluation_supports_sample_sharded_multi_gpu_workers(self):
        source = EVALUATION_PATH.read_text(encoding="utf-8")

        self.assertIn('"--gpus"', source)
        self.assertIn("SAE_SSV_EVAL_WORKER", source)
        self.assertIn("spawn_evaluation_workers", source)
        self.assertIn("merge_worker_outputs", source)
        self.assertIn("sample_indices=sample_indices", source)
        self.assertIn("resolve_vllm_gpu_memory_utilization", source)
        self.assertIn("SAE_SSV_EVAL_GPU_MEMORY_MARGIN_GIB", source)
        self.assertNotIn("tensor_parallel_size=len", source)

    def test_rank_shard_covers_every_item_once(self):
        shards = [rank_shard(list(range(10)), rank=rank, world_size=3) for rank in range(3)]
        flattened = sorted(item for shard in shards for item in shard)
        self.assertEqual(flattened, list(range(10)))
        self.assertEqual(shards[0], [0, 3, 6, 9])
        self.assertEqual(shards[1], [1, 4, 7])
        self.assertEqual(shards[2], [2, 5, 8])

    def test_probe_ids_for_rank_shards_by_probe_id(self):
        self.assertEqual(probe_ids_for_rank(num_probes=7, rank=0, world_size=3), [0, 3, 6])
        self.assertEqual(probe_ids_for_rank(num_probes=7, rank=1, world_size=3), [1, 4])
        self.assertEqual(probe_ids_for_rank(num_probes=7, rank=2, world_size=3), [2, 5])

    def test_stack_indexed_latents_sorts_by_index(self):
        numpy_module = _DISTRIBUTED.np or _FakeNumpy()
        with mock.patch.object(_DISTRIBUTED, "np", numpy_module):
            latents, labels = stack_indexed_latents(
                [
                    (2, [2.0, 20.0], 1),
                    (0, [0.0, 10.0], 0),
                    (1, [1.0, 15.0], 1),
                ]
            )
        self.assertEqual(labels.tolist(), [0, 1, 1])
        self.assertEqual(latents[:, 0].tolist(), [0.0, 1.0, 2.0])

    def test_context_defaults_to_single_process(self):
        ctx = DistributedContext.single_process(device="cuda:0")
        self.assertEqual(ctx.rank, 0)
        self.assertEqual(ctx.local_rank, 0)
        self.assertEqual(ctx.world_size, 1)
        self.assertEqual(ctx.device, "cuda:0")
        self.assertTrue(ctx.is_main)
        self.assertFalse(ctx.is_distributed)

    def test_context_rank_properties(self):
        main = DistributedContext(rank=0, local_rank=0, world_size=2, device="cuda:0")
        worker = DistributedContext(rank=1, local_rank=1, world_size=2, device="cuda:1")
        self.assertTrue(main.is_main)
        self.assertFalse(worker.is_main)
        self.assertTrue(main.is_distributed)
        self.assertTrue(worker.is_distributed)

    def test_cuda_barrier_uses_local_rank_device_id(self):
        class FakeDistributed:
            def __init__(self):
                self.calls = []

            @staticmethod
            def is_initialized():
                return True

            def barrier(self, **kwargs):
                self.calls.append(kwargs)

        class FakeTorch:
            distributed = FakeDistributed()

        ctx = DistributedContext(rank=1, local_rank=1, world_size=2, device="cuda:1")
        with mock.patch.object(_DISTRIBUTED, "torch", FakeTorch):
            ctx.barrier()

        self.assertEqual(FakeTorch.distributed.calls, [{"device_ids": [1]}])

    def test_cpu_barrier_omits_device_id(self):
        class FakeDistributed:
            def __init__(self):
                self.calls = []

            @staticmethod
            def is_initialized():
                return True

            def barrier(self, **kwargs):
                self.calls.append(kwargs)

        class FakeTorch:
            distributed = FakeDistributed()

        ctx = DistributedContext(rank=1, local_rank=1, world_size=2, device="cpu")
        with mock.patch.object(_DISTRIBUTED, "torch", FakeTorch):
            ctx.barrier()

        self.assertEqual(FakeTorch.distributed.calls, [{}])

    @mock.patch.dict(os.environ, {}, clear=True)
    def test_in_torchrun_false_without_rank_env(self):
        self.assertFalse(in_torchrun())

    @mock.patch.dict(os.environ, {"LOCAL_RANK": "1", "RANK": "1", "WORLD_SIZE": "2"}, clear=True)
    def test_in_torchrun_true_with_rank_env(self):
        self.assertTrue(in_torchrun())

    @mock.patch.dict(os.environ, {}, clear=True)
    def test_should_relaunch_only_for_multi_gpu_outside_torchrun(self):
        self.assertTrue(should_relaunch_with_torchrun(["0", "1"]))
        self.assertFalse(should_relaunch_with_torchrun(["0"]))

    @mock.patch.dict(os.environ, {"LOCAL_RANK": "0", "RANK": "0", "WORLD_SIZE": "2"}, clear=True)
    def test_should_not_relaunch_inside_torchrun(self):
        self.assertFalse(should_relaunch_with_torchrun(["0", "1"]))

    def test_build_torchrun_command_preserves_user_args(self):
        command = build_torchrun_command(
            script_path="sae_probe.py",
            nproc_per_node=2,
            argv=["sae_probe.py", "--dataset-type", "sentiment", "--gpus", "0,1"],
        )
        self.assertEqual(command[:4], ["torchrun", "--standalone", "--nproc_per_node", "2"])
        self.assertEqual(command[4:], ["sae_probe.py", "--dataset-type", "sentiment", "--gpus", "0,1"])

    def test_build_torchrun_env_sets_requested_physical_gpus(self):
        env = build_torchrun_env(["2", "3"], base_env={"EXISTING": "1"})
        self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "2,3")
        self.assertEqual(env["EXISTING"], "1")

    @mock.patch.dict(os.environ, {}, clear=True)
    def test_relaunch_passes_requested_gpu_env_to_torchrun(self):
        completed = mock.Mock(returncode=7)
        with mock.patch.object(_DISTRIBUTED.sys, "argv", ["sae_probe.py", "--gpus", "2,3"]):
            with mock.patch.object(_DISTRIBUTED.subprocess, "run", return_value=completed) as run:
                with self.assertRaises(SystemExit) as raised:
                    relaunch_with_torchrun_if_needed(["2", "3"], script_path="sae_probe.py")

        self.assertEqual(raised.exception.code, 7)
        run.assert_called_once()
        _, kwargs = run.call_args
        self.assertEqual(kwargs["env"]["CUDA_VISIBLE_DEVICES"], "2,3")
        self.assertFalse(kwargs["check"])

    @mock.patch.dict(os.environ, {"LOCAL_RANK": "0", "RANK": "0", "WORLD_SIZE": "1"}, clear=True)
    def test_context_from_environment_world_size_one_does_not_require_torch(self):
        with mock.patch.object(_DISTRIBUTED, "torch", None):
            ctx = DistributedContext.from_environment(default_device="cuda:0")

        self.assertEqual(ctx.rank, 0)
        self.assertEqual(ctx.local_rank, 0)
        self.assertEqual(ctx.world_size, 1)
        self.assertEqual(ctx.device, "cuda:0")
        self.assertFalse(ctx.is_distributed)


if __name__ == "__main__":
    unittest.main()
