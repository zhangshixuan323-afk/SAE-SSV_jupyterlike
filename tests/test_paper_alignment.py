import ast
from pathlib import Path
import unittest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = PROJECT_ROOT / "SAESTEER" / "dataset.py"
EXTRACTOR_PATH = PROJECT_ROOT / "SAESTEER" / "extractor.py"
SAE_PROBE_PATH = PROJECT_ROOT / "sae_probe.py"
TRAINER_PATH = PROJECT_ROOT / "SAESTEER" / "trainer.py"


def _source(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _function_source(path: Path, function_name: str, *, class_name: str | None = None) -> str:
    source = _source(path)
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if class_name is not None:
            if isinstance(node, ast.ClassDef) and node.name == class_name:
                for child in node.body:
                    if isinstance(child, ast.FunctionDef) and child.name == function_name:
                        return ast.get_source_segment(source, child)
        elif isinstance(node, ast.FunctionDef) and node.name == function_name:
            return ast.get_source_segment(source, node)
    raise AssertionError(f"Could not find {function_name}")


class PaperAlignmentTests(unittest.TestCase):
    def test_main_flow_uses_gemma2_task_specific_sae_layers(self):
        source = _source(SAE_PROBE_PATH)
        resolve_config_source = _function_source(SAE_PROBE_PATH, "resolve_task_sae_config")

        self.assertIn('MODEL_NAME = "gemma-2-9b"', source)
        self.assertIn('SAE_RELEASE = "gemma-scope-9b-pt-res-canonical"', source)
        self.assertIn('"sentiment": 20', source)
        self.assertIn('"truthfulness": 26', source)
        self.assertIn('"politics": 20', source)
        self.assertIn('f"layer_{target_layer}/width_16k/canonical"', resolve_config_source)
        self.assertIn("TARGET_LAYER, SAE_ID = resolve_task_sae_config(DATASET_TYPE)", source)
        self.assertNotIn('MODEL_NAME = "meta-llama/Llama-3.1-8B"', source)
        self.assertNotIn('SAE_RELEASE = "llama_scope_lxr_8x"', source)

    def test_truthfulness_loader_labels_false_as_source_and_truth_as_target(self):
        load_truthfulness_source = _function_source(DATASET_PATH, "load_truthfulness")

        self.assertIn('"text": item["truth"], "label": 1', load_truthfulness_source)
        self.assertIn('"text": item["falsehood"], "label": 0', load_truthfulness_source)
        self.assertLess(
            load_truthfulness_source.index("true_texts ="),
            load_truthfulness_source.index("false_texts ="),
        )
        self.assertIn("return train, test, true_texts, false_texts", load_truthfulness_source)

    def test_truthfulness_main_flow_steers_false_to_true(self):
        load_task_source = _function_source(SAE_PROBE_PATH, "load_task_datasets")

        self.assertIn('train_dataset, test_dataset, target_train, source_train = load_truthfulness()', load_task_source)
        self.assertIn('source_name, target_name = "false", "true"', load_task_source)

    def test_dataset_loaders_default_to_notebook_test_split(self):
        for loader_name in ("load_sentiment", "load_truthfulness", "load_politics"):
            loader_source = _function_source(DATASET_PATH, loader_name)
            self.assertIn(f"def {loader_name}(test_size=0.1, seed=42):", loader_source)

    def test_generation_defaults_match_reference_python_flow(self):
        source = _source(SAE_PROBE_PATH)

        self.assertIn('default=_env_int("SAE_SSV_GENERATION_TEST_SAMPLES", 0)', source)
        self.assertIn("GENERATION_TEST_SAMPLES = ARGS.generation_test_samples", source)
        self.assertIn("GENERATION_TEMPERATURE = 0.7", source)
        self.assertIn("STEER_SCALES = [4.0, 6.0, -4.0, -6.0]", source)
        self.assertIn('GENERATION_OUTPUT_FILE = "generation_results.json"', source)
        self.assertNotIn("SAE_SSV_GENERATION_TEMPERATURE", source)
        self.assertNotIn("SAE_SSV_GENERATION_TOP_P", source)
        self.assertNotIn("SAE_SSV_STEER_SCALES", source)
        self.assertNotIn("SAE_SSV_GENERATION_OUTPUT_FILE", source)

    def test_generation_saves_full_decoded_text_like_reference(self):
        generate_steered_source = _function_source(TRAINER_PATH, "generate_steered", class_name="SSVTrainer")
        generate_baseline_source = _function_source(TRAINER_PATH, "generate_baseline", class_name="SSVTrainer")

        self.assertIn("return self.model.to_string(current)", generate_steered_source)
        self.assertIn("return self.model.to_string(current)", generate_baseline_source)
        self.assertNotIn("return self._decode_continuation(current, tokens.shape[1])", generate_steered_source)
        self.assertNotIn("return self._decode_continuation(current, tokens.shape[1])", generate_baseline_source)

    def test_generation_does_not_stop_or_ban_eos_like_notebook(self):
        for function_name in ("generate_steered", "generate_steered_tokenlevel", "generate_baseline"):
            function_source = _function_source(
                TRAINER_PATH,
                function_name,
                class_name="SSVTrainer",
            )
            self.assertNotIn("eos_token_ids", function_source)
            self.assertNotIn("banned_token_ids", function_source)
            self.assertNotIn("if int(next_token.item()) in", function_source)
            self.assertNotIn("break", function_source)

    def test_stage1_standardizes_topk_latents_before_probe_training_and_sweep(self):
        refit_source = _function_source(SAE_PROBE_PATH, "refit_final_model")

        self.assertIn("standardized_selected_latents", refit_source)
        self.assertIn("extractor.standardize_latents(selected_latents)", refit_source)
        self.assertIn("latents=standardized_selected_latents", refit_source)
        self.assertIn("extractor.select_dims_by_separability(\n            standardized_selected_latents", refit_source)

    def test_probe_selection_uses_weight_difference_for_importance_and_positive_weight_for_direction(self):
        train_multiple_source = _function_source(
            EXTRACTOR_PATH,
            "train_multiple_linear_classifiers",
            class_name="LinearConceptExtractor",
        )
        aggregate_source = _function_source(
            EXTRACTOR_PATH,
            "aggregate_probe_vectors",
            class_name="LinearConceptExtractor",
        )

        self.assertIn("importance_vector = self.extract_difference_vector(classifier)", train_multiple_source)
        self.assertIn(
            "direction_vector = self.extract_concept_vector(classifier, class_idx=1)",
            train_multiple_source,
        )
        self.assertIn("importance_probe_vectors", aggregate_source)
        self.assertIn("direction_probe_vectors", aggregate_source)
        self.assertIn("importance = np.mean(np.abs(importance_vectors_np), axis=0)", aggregate_source)
        self.assertIn("signed_vector = np.mean(direction_vectors_np, axis=0)", aggregate_source)


if __name__ == "__main__":
    unittest.main()
