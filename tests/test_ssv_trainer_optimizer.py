import ast
from pathlib import Path
import unittest

try:
    import numpy as np
except ModuleNotFoundError:
    np = None


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TRAINER_PATH = PROJECT_ROOT / "SAESTEER" / "trainer.py"


def _baseline_train_function():
    tree = ast.parse(TRAINER_PATH.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == "SSVTrainer":
            for child in node.body:
                if isinstance(child, ast.FunctionDef) and child.name == "train":
                    return child
    raise AssertionError("Could not find SSVTrainer.train")


def _trainer_function(function_name):
    tree = ast.parse(TRAINER_PATH.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == "SSVTrainer":
            for child in node.body:
                if isinstance(child, ast.FunctionDef) and child.name == function_name:
                    return child
    raise AssertionError(f"Could not find SSVTrainer.{function_name}")


def _load_reduce_stage2_contributions_with_fakes(fake_np, fake_torch):
    source = TRAINER_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "reduce_stage2_contributions":
            function_source = ast.get_source_segment(source, node)
            break
    else:
        raise AssertionError("Could not find reduce_stage2_contributions")

    namespace = {"Dict": dict, "np": fake_np, "torch": fake_torch}
    exec(function_source, namespace)
    return namespace["reduce_stage2_contributions"]


def _load_stage2_local_batch_size():
    source = TRAINER_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "stage2_local_batch_size":
            function_source = ast.get_source_segment(source, node)
            break
    else:
        raise AssertionError("Could not find stage2_local_batch_size")

    namespace = {}
    exec(function_source, namespace)
    return namespace["stage2_local_batch_size"]


def _load_stage2_rank_seed():
    source = TRAINER_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "stage2_rank_seed":
            function_source = ast.get_source_segment(source, node)
            break
    else:
        raise AssertionError("Could not find stage2_rank_seed")

    namespace = {}
    exec(function_source, namespace)
    return namespace["stage2_rank_seed"]


class SSVTrainerOptimizerTests(unittest.TestCase):
    def test_baseline_train_uses_manual_sgd_not_adam(self):
        train_fn = _baseline_train_function()
        adam_calls = [
            node
            for node in ast.walk(train_fn)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "Adam"
            and isinstance(node.func.value, ast.Attribute)
            and node.func.value.attr == "optim"
        ]
        manual_sgd_updates = [
            node
            for node in ast.walk(train_fn)
            if isinstance(node, ast.AugAssign)
            and isinstance(node.op, ast.Sub)
            and isinstance(node.target, ast.Name)
            and node.target.id == "ssv"
        ]

        self.assertEqual(adam_calls, [])
        self.assertEqual(len(manual_sgd_updates), 1)

    def test_baseline_train_accepts_dist_ctx_argument(self):
        train_fn = _baseline_train_function()
        keyword_only = [arg.arg for arg in train_fn.args.kwonlyargs]
        self.assertIn("dist_ctx", keyword_only)

    def test_tokenlevel_stage3_optimizer_trains_only_scorer(self):
        train_fn = _trainer_function("train_tokenlevel_stage3")
        source = ast.get_source_segment(
            TRAINER_PATH.read_text(encoding="utf-8"), train_fn
        )

        self.assertIn("fixed_ssv_selected", source)
        self.assertIn('"params": scorer.parameters()', source)
        self.assertNotIn("nn.Parameter", source)
        self.assertNotIn('"params": [ssv_selected]', source)
        self.assertNotIn("list(scorer.parameters()) + [ssv_selected]", source)

    def test_stage2_local_batch_size_splits_non_divisible_batch_exactly(self):
        stage2_local_batch_size = _load_stage2_local_batch_size()

        shares = [stage2_local_batch_size(65, 4, rank) for rank in range(4)]

        self.assertEqual(shares, [17, 16, 16, 16])
        self.assertEqual(sum(shares), 65)

    def test_stage2_local_batch_size_allows_zero_share_ranks(self):
        stage2_local_batch_size = _load_stage2_local_batch_size()

        shares = [stage2_local_batch_size(2, 4, rank) for rank in range(4)]

        self.assertEqual(shares, [1, 1, 0, 0])
        self.assertEqual(sum(shares), 2)

    def test_stage2_local_batch_size_clamps_invalid_global_and_world_values(self):
        stage2_local_batch_size = _load_stage2_local_batch_size()

        self.assertEqual(stage2_local_batch_size(0, 4, 0), 1)
        self.assertEqual(stage2_local_batch_size(4, 0, 0), 4)
        self.assertEqual(stage2_local_batch_size(-5, -2, 0), 1)

    def test_stage2_rank_seed_is_reproducible_and_rank_distinct(self):
        stage2_rank_seed = _load_stage2_rank_seed()

        rank_seeds = [stage2_rank_seed(10_000_000, 3, 4, rank) for rank in range(4)]
        next_iter_seed = stage2_rank_seed(10_000_000, 4, 4, 0)

        self.assertEqual(rank_seeds, [10_000_012, 10_000_013, 10_000_014, 10_000_015])
        self.assertEqual(stage2_rank_seed(10_000_000, 3, 4, 2), rank_seeds[2])
        self.assertNotIn(next_iter_seed, rank_seeds)

    def test_baseline_train_uses_rank_distinct_stage2_rng_when_distributed(self):
        train_fn = _baseline_train_function()
        source = ast.get_source_segment(
            TRAINER_PATH.read_text(encoding="utf-8"), train_fn
        )

        self.assertIn("stage2_rank_seed", source)
        self.assertIn("np.random.default_rng", source)
        self.assertIn("rng.choice", source)

    @unittest.skipUnless(
        np is not None,
        "numpy is required for reduce_stage2_contributions test",
    )
    def test_reduce_stage2_contributions_sums_losses_and_gradients(self):
        try:
            from SAESTEER.trainer import reduce_stage2_contributions
        except ModuleNotFoundError as exc:
            if exc.name == "torch":
                self.skipTest("torch is required for reduce_stage2_contributions test")
            raise

        class FakeContext:
            is_distributed = False

            def all_reduce_tensor(self, tensor):
                return tensor

        payload = reduce_stage2_contributions(
            dist_loss=1.5,
            lm_loss=2.5,
            dist_grad=np.array([1.0, 2.0], dtype=np.float32),
            lm_grad=np.array([3.0, 4.0], dtype=np.float32),
            processed=7,
            dist_ctx=FakeContext(),
        )
        self.assertEqual(payload["dist_loss"], 1.5)
        self.assertEqual(payload["lm_loss"], 2.5)
        self.assertEqual(payload["processed"], 7)
        np.testing.assert_allclose(
            payload["dist_grad"], np.array([1.0, 2.0], dtype=np.float32)
        )
        np.testing.assert_allclose(
            payload["lm_grad"], np.array([3.0, 4.0], dtype=np.float32)
        )

    def test_reduce_stage2_contributions_all_reduces_distributed_values_without_numpy(self):
        class FakeNumpy:
            float32 = "float32"
            ndarray = list

            @staticmethod
            def asarray(values, dtype=None):
                return [float(value) for value in values]

        class FakeScalar:
            def __init__(self, value):
                self.value = value

            def item(self):
                return self.value

        class FakeTensor:
            def __init__(self, values, dtype=None, device=None):
                self.values = [float(value) for value in values]
                self.dtype = dtype
                self.device = device

            def __getitem__(self, index):
                return FakeScalar(self.values[index])

            def detach(self):
                return self

            def cpu(self):
                return self

            def numpy(self):
                return list(self.values)

        class FakeTorch:
            float64 = "float64"
            float32 = "float32"

            @staticmethod
            def tensor(values, dtype=None, device=None):
                return FakeTensor(values, dtype=dtype, device=device)

        class FakeContext:
            is_distributed = True
            device = "cuda:0"

            def __init__(self):
                self.calls = []

            def all_reduce_tensor(self, tensor):
                self.calls.append(tensor)
                tensor.values = [value * 2 for value in tensor.values]
                return tensor

        reduce_stage2_contributions = _load_reduce_stage2_contributions_with_fakes(
            FakeNumpy, FakeTorch
        )
        dist_ctx = FakeContext()

        payload = reduce_stage2_contributions(
            dist_loss=1.5,
            lm_loss=2.5,
            dist_grad=[1.0, 2.0],
            lm_grad=[3.0, 4.0],
            processed=7,
            dist_ctx=dist_ctx,
        )

        self.assertEqual(len(dist_ctx.calls), 3)
        self.assertEqual([call.device for call in dist_ctx.calls], ["cuda:0"] * 3)
        self.assertEqual(payload["dist_loss"], 3.0)
        self.assertEqual(payload["lm_loss"], 5.0)
        self.assertEqual(payload["processed"], 14)
        self.assertEqual(payload["dist_grad"], [2.0, 4.0])
        self.assertEqual(payload["lm_grad"], [6.0, 8.0])


if __name__ == "__main__":
    unittest.main()
