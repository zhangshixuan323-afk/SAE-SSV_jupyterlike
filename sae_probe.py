#!/usr/bin/env python3
"""
SAE-SSV pipeline with paper-aligned feature selection.
"""

import gc
import argparse
import json
import os
import re
from datetime import datetime
from typing import Dict, List, Tuple


def _pre_torch_parse_gpu_arg(flag_name: str):
    prefix = f"{flag_name}="
    for index, arg in enumerate(os.sys.argv[1:], start=1):
        if arg == flag_name and index + 1 < len(os.sys.argv):
            return os.sys.argv[index + 1]
        if arg.startswith(prefix):
            return arg[len(prefix):]
    return None


REQUESTED_GPUS_RAW = (
    _pre_torch_parse_gpu_arg("--gpus")
    or _pre_torch_parse_gpu_arg("--gpu")
    or os.environ.get("SAE_SSV_GPUS")
    or os.environ.get("SAE_SSV_GPU", "5")
)
REQUESTED_GPU_IDS = [part.strip() for part in REQUESTED_GPUS_RAW.split(",") if part.strip()]
if not REQUESTED_GPU_IDS:
    REQUESTED_GPU_IDS = ["5"]
PHYSICAL_GPU_ID = REQUESTED_GPU_IDS[0]
os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(REQUESTED_GPU_IDS)


def _env_int(name: str, default: int) -> int:
    return int(os.environ.get(name, str(default)))


def _env_float(name: str, default: float) -> float:
    return float(os.environ.get(name, str(default)))


def _env_bool(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in {"1", "true", "yes", "on"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train SAE-SSV with paper-aligned feature selection."
    )
    parser.add_argument(
        "--dataset-type",
        choices=["sentiment", "truthfulness", "politics"],
        default=os.environ.get("SAE_SSV_DATASET_TYPE", "sentiment"),
        help="Task dataset to train on. Env: SAE_SSV_DATASET_TYPE.",
    )
    parser.add_argument(
        "--pipeline-mode",
        default=os.environ.get("SAE_SSV_PIPELINE_MODE", "paper_baseline"),
        help=(
            "Pipeline mode, e.g. paper_baseline, paper_tokenlevel, or "
            "paper_tokenlevel_stage3. Env: SAE_SSV_PIPELINE_MODE."
        ),
    )
    parser.add_argument(
        "--experiment-tag",
        default=os.environ.get("SAE_SSV_EXPERIMENT_TAG", "001_llama_sentiment_paper_baseline"),
        help="Run tag used under runs/<tag>/. Env: SAE_SSV_EXPERIMENT_TAG.",
    )
    parser.add_argument(
        "--gpu",
        default=None,
        help="Single physical GPU id. Env: SAE_SSV_GPU.",
    )
    parser.add_argument(
        "--gpus",
        default=None,
        help="Comma-separated physical GPU ids for one-run multi-GPU training. Env: SAE_SSV_GPUS.",
    )
    parser.add_argument(
        "--tokenlevel-batch-size",
        type=int,
        default=_env_int("SAE_SSV_TOKENLEVEL_BATCH_SIZE", 1),
        help="Token-level Stage 2 batch size. Default is conservative for 23GB GPUs. Env: SAE_SSV_TOKENLEVEL_BATCH_SIZE.",
    )
    parser.add_argument(
        "--tokenlevel-max-train-steps",
        type=int,
        default=_env_int("SAE_SSV_TOKENLEVEL_MAX_TRAIN_STEPS", 12),
        help="Teacher-forcing steps per token-level sample. Env: SAE_SSV_TOKENLEVEL_MAX_TRAIN_STEPS.",
    )
    parser.add_argument(
        "--psr-lambda-coeff-coverage",
        type=float,
        default=_env_float("SAE_SSV_PSR_LAMBDA_COEFF_COVERAGE", 0.1),
        help=(
            "PSR coefficient coverage regularization weight. "
            "Env: SAE_SSV_PSR_LAMBDA_COEFF_COVERAGE."
        ),
    )
    parser.add_argument(
        "--reuse-ssv",
        action="store_true",
        default=_env_bool("SAE_SSV_REUSE_SSV"),
        help="Skip Stage 1/Stage 2 and regenerate from a saved SSV checkpoint. Env: SAE_SSV_REUSE_SSV.",
    )
    parser.add_argument(
        "--skip-generation",
        action="store_true",
        default=_env_bool("SAE_SSV_SKIP_GENERATION"),
        help="Run Stage 1/Stage 2 training only and skip final generation. Env: SAE_SSV_SKIP_GENERATION.",
    )
    parser.add_argument(
        "--generation-test-samples",
        type=int,
        default=_env_int("SAE_SSV_GENERATION_TEST_SAMPLES", 0),
        help=(
            "Limit generation to the first N source-class test samples. "
            "Use 0 for all source-class test samples. Env: SAE_SSV_GENERATION_TEST_SAMPLES."
        ),
    )
    parser.add_argument(
        "--ssv-checkpoint",
        default=os.environ.get("SAE_SSV_CHECKPOINT"),
        help="Path to a saved *_ssv_results.pt checkpoint. Defaults to this run's dataset checkpoint.",
    )
    parser.add_argument(
        "--stage3-ssv-checkpoint",
        default=os.environ.get("SAE_SSV_STAGE3_SSV_CHECKPOINT"),
        help=(
            "Baseline Stage 2 SSV checkpoint to freeze for paper_tokenlevel_stage3. "
            "Env: SAE_SSV_STAGE3_SSV_CHECKPOINT."
        ),
    )
    parser.add_argument(
        "--stage1-artifact-dir",
        default=os.environ.get("SAE_SSV_STAGE1_ARTIFACT_DIR"),
        help=(
            "Stage 1 artifact directory used as fallback for important_dims in "
            "paper_tokenlevel_stage3. Env: SAE_SSV_STAGE1_ARTIFACT_DIR."
        ),
    )
    args = parser.parse_args()
    if args.generation_test_samples < 0:
        parser.error("--generation-test-samples must be >= 0")
    return args


ARGS = parse_args()

import numpy as np
import torch
from sae_lens import SAE
from transformer_lens import HookedTransformer

from SAESTEER.dataset import load_politics, load_sentiment, load_truthfulness
from SAESTEER.distributed import (
    DistributedContext,
    probe_ids_for_rank,
    rank_shard,
    relaunch_with_torchrun_if_needed,
    resolve_requested_gpus,
    stack_indexed_latents,
)
from SAESTEER.extractor import LinearConceptExtractor
from SAESTEER.trainer import PSRScorer, SSVTrainer, TokenLevelScorer
from SAESTEER.utils import clear_memory, compile_enabled, configure_torch_performance, setup_environment

# ==================== Config ====================
TASK_GEMMA_SAE_LAYERS = {
    "sentiment": 20,
    "truthfulness": 26,
    "politics": 20,
}

PIPELINE_MODE_ALIASES = {
    "paper_baseline": "paper_baseline",
    "paper-baseline": "paper_baseline",
    "paper": "paper_baseline",
    "paper_tokenlevel": "paper_tokenlevel",
    "paper-tokenlevel": "paper_tokenlevel",
    "paper_psr_ll": "paper_psr_ll",
    "paper-psr-ll": "paper_psr_ll",
    "psr_ll": "paper_psr_ll",
    "psr-ll": "paper_psr_ll",
    "paper_tokenlevel_stage3": "paper_tokenlevel_stage3",
    "paper-tokenlevel-stage3": "paper_tokenlevel_stage3",
    "tokenlevel_stage3": "paper_tokenlevel_stage3",
    "tokenlevel-stage3": "paper_tokenlevel_stage3",
    "mode2": "fixed_threshold_tokenlevel",
    "fixed_threshold_tokenlevel": "fixed_threshold_tokenlevel",
    "fixed-threshold-tokenlevel": "fixed_threshold_tokenlevel",
    "fixed_threshold_baseline": "fixed_threshold_baseline",
    "fixed-threshold-baseline": "fixed_threshold_baseline",
}


def resolve_task_sae_config(task_type: str) -> Tuple[int, str]:
    target_layer = TASK_GEMMA_SAE_LAYERS[task_type]
    return target_layer, f"layer_{target_layer}/width_16k/canonical"


def resolve_pipeline_mode(raw_mode: str) -> str:
    normalized = raw_mode.strip().lower()
    pipeline_mode = PIPELINE_MODE_ALIASES.get(normalized)
    if pipeline_mode is None:
        supported = ", ".join(sorted(set(PIPELINE_MODE_ALIASES.values())))
        raise ValueError(
            f"Unsupported SAE_SSV_PIPELINE_MODE={raw_mode!r}. Supported values: {supported}"
        )
    return pipeline_mode


REQUESTED_GPUS = resolve_requested_gpus(cli_gpus=ARGS.gpus, cli_gpu=ARGS.gpu)
relaunch_with_torchrun_if_needed(REQUESTED_GPUS, script_path=os.path.basename(__file__))
DIST_CTX = DistributedContext.from_environment(default_device="cuda:0")
DEVICE = DIST_CTX.device
MODEL_NAME = "gemma-2-9b"
SAE_RELEASE = "gemma-scope-9b-pt-res-canonical"
DATASET_TYPE = ARGS.dataset_type  # "politics", "truthfulness", or "sentiment"
TARGET_LAYER, SAE_ID = resolve_task_sae_config(DATASET_TYPE)
EXPERIMENT_TAG = ARGS.experiment_tag
PIPELINE_MODE = resolve_pipeline_mode(ARGS.pipeline_mode)
TOP_K_DIMS = 128
COARSE_TOP_K = TOP_K_DIMS
DSTEER_MIN = 1
DSTEER_MAX = COARSE_TOP_K
DSTEER_STEP = 1
DSTEER_SELECTION_EPS = 1e-3
DSTEER_SELECTION_FRACTION = 0.99

LEGACY_USE_L1 = True
LEGACY_L1_LAMBDA = 1e-2
DEFAULT_STAGE1_PROBE_EPOCHS = 20
DEFAULT_STAGE2_LR = 0.01
DEFAULT_STAGE2_BATCH_SIZE = 32
DEFAULT_STAGE2_MAX_ITER = 100
STAGE2_LAMBDA_DIST = 1.0
STAGE2_LAMBDA_REG = 0.01
STAGE2_LAMBDA_LM = 0.5
STAGE2_SKIP_NORMALIZATION = True
STEER_SCALES = [4.0, 6.0, -4.0, -6.0]
GENERATION_TEMPERATURE = 0.7
GENERATION_TOP_P = 1.0
GENERATION_OUTPUT_FILE = "generation_results.json"
DEFAULT_MAX_NEW_TOKENS = 120
GENERATION_TEST_SAMPLES = ARGS.generation_test_samples
MIN_NEW_TOKENS = 0
REUSE_SSV = bool(ARGS.reuse_ssv)
SKIP_GENERATION = bool(ARGS.skip_generation)
SSV_CHECKPOINT = ARGS.ssv_checkpoint
STAGE3_SSV_CHECKPOINT = ARGS.stage3_ssv_checkpoint
STAGE1_ARTIFACT_DIR = ARGS.stage1_artifact_dir
TOKENLEVEL_BATCH_SIZE = ARGS.tokenlevel_batch_size
TOKENLEVEL_SCORER_HIDDEN_DIM = 128
TOKENLEVEL_SCORER_DROPOUT = 0.1
TOKENLEVEL_LAMBDA_ENTROPY = 0.01
TOKENLEVEL_LAMBDA_SCORER_L2 = 1e-4
TOKENLEVEL_MAX_TRAIN_STEPS = ARGS.tokenlevel_max_train_steps
TOKENLEVEL_GRAD_CLIP = 1.0
TOKENLEVEL_METADATA_TOP_K = 5
TOKENLEVEL_METADATA_MAX_STEPS = 40
PSR_LAMBDA_DIRECTION_L2 = 1e-4
PSR_LAMBDA_SCORER_L2 = 1e-4
PSR_LAMBDA_COEFF_COVERAGE = ARGS.psr_lambda_coeff_coverage
PSR_METADATA_TOP_K = 5
PSR_METADATA_MAX_STEPS = 40
RANDOM_SEED = 42

STAGE1_NUM_PROBES = 50
STAGE1_SUBSET_FRACTION = 0.5
STAGE1_SEED = RANDOM_SEED

STAGE1_PROBE_EPOCHS = DEFAULT_STAGE1_PROBE_EPOCHS
STAGE2_LR = DEFAULT_STAGE2_LR
STAGE2_BATCH_SIZE = DEFAULT_STAGE2_BATCH_SIZE
STAGE2_MAX_ITER = DEFAULT_STAGE2_MAX_ITER
MAX_NEW_TOKENS = DEFAULT_MAX_NEW_TOKENS


# ==================== Setup ====================
setup_environment()
clear_memory()
RUNTIME_DTYPE = configure_torch_performance(DEVICE)
torch.set_grad_enabled(True)


def _json_default(obj):
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu().tolist()
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def save_json(path: str, payload: Dict, *, dist_ctx: DistributedContext | None = None) -> None:
    ctx = dist_ctx or DIST_CTX
    if not ctx.is_main:
        return
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, default=_json_default)


def sanitize_experiment_tag(raw_tag: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", raw_tag.strip())
    return cleaned or "unnamed_experiment"


def resolve_steering_method(raw_mode: str) -> str:
    pipeline_mode = resolve_pipeline_mode(raw_mode)
    tokenlevel_modes = {
        "fixed_threshold_tokenlevel",
        "paper_tokenlevel",
        "paper_tokenlevel_stage3",
    }
    if pipeline_mode == "paper_psr_ll":
        return "psr"
    return "tokenlevel" if pipeline_mode in tokenlevel_modes else "baseline"


def get_runtime_metadata() -> Dict[str, object]:
    return {
        "model_name": MODEL_NAME,
        "target_layer": TARGET_LAYER,
        "sae_release": SAE_RELEASE,
        "sae_id": SAE_ID,
        "task_gemma_sae_layers": TASK_GEMMA_SAE_LAYERS,
        "pipeline_mode": PIPELINE_MODE,
        "steering_method": STEERING_METHOD,
        "top_k_dims": TOP_K_DIMS,
        "coarse_top_k": COARSE_TOP_K,
        "dsteer_min": DSTEER_MIN,
        "dsteer_max": DSTEER_MAX,
        "dsteer_step": DSTEER_STEP,
        "dsteer_selection_eps": DSTEER_SELECTION_EPS,
        "dsteer_selection_fraction": DSTEER_SELECTION_FRACTION,
        "stage1_num_probes": STAGE1_NUM_PROBES,
        "stage1_subset_fraction": STAGE1_SUBSET_FRACTION,
        "stage1_seed": STAGE1_SEED,
        "stage1_probe_epochs": STAGE1_PROBE_EPOCHS,
        "stage2_optimizer": "manual_sgd" if STEERING_METHOD == "baseline" else "AdamW",
        "stage2_lr": STAGE2_LR,
        "stage2_batch_size": STAGE2_BATCH_SIZE if STEERING_METHOD == "baseline" else None,
        "stage2_max_iter": STAGE2_MAX_ITER,
        "max_new_tokens": MAX_NEW_TOKENS,
        "min_new_tokens": MIN_NEW_TOKENS,
        "generation_test_samples": GENERATION_TEST_SAMPLES,
        "generation_temperature": GENERATION_TEMPERATURE,
        "generation_top_p": GENERATION_TOP_P,
        "steer_scales": STEER_SCALES,
        "requested_gpus": REQUESTED_GPUS,
        "distributed_world_size": int(DIST_CTX.world_size),
        "distributed_rank": int(DIST_CTX.rank),
        "distributed_local_rank": int(DIST_CTX.local_rank),
        "reuse_ssv": REUSE_SSV,
        "skip_generation": SKIP_GENERATION,
        "ssv_checkpoint": SSV_CHECKPOINT,
        "stage3_fixed_ssv": IS_TOKENLEVEL_STAGE3,
        "stage3_ssv_checkpoint": STAGE3_SSV_CHECKPOINT,
        "stage1_artifact_dir": STAGE1_ARTIFACT_DIR,
        "generation_output_file": GENERATION_OUTPUT_FILE,
        "tokenlevel_batch_size": TOKENLEVEL_BATCH_SIZE if STEERING_METHOD == "tokenlevel" else None,
        "tokenlevel_max_train_steps": TOKENLEVEL_MAX_TRAIN_STEPS if STEERING_METHOD == "tokenlevel" else None,
        "precision_dtype": str(RUNTIME_DTYPE),
        "small_module_compile": bool(compile_enabled()),
    }


def load_task_datasets(task_type: str):
    if task_type == "politics":
        train_dataset, test_dataset, target_train, source_train = load_politics()
        source_name, target_name = "left", "right"
    elif task_type == "truthfulness":
        train_dataset, test_dataset, target_train, source_train = load_truthfulness()
        source_name, target_name = "false", "true"
    elif task_type == "sentiment":
        train_dataset, test_dataset, target_train, source_train = load_sentiment()
        source_name, target_name = "negative", "positive"
    else:
        raise ValueError(f"Unsupported dataset type: {task_type}")

    return (
        train_dataset,
        test_dataset,
        source_train,
        target_train,
        source_name,
        target_name,
    )


def get_source_target_texts(dataset) -> Tuple[List[str], List[str]]:
    source_texts = [item["text"] for item in dataset if item["label"] == 0]
    target_texts = [item["text"] for item in dataset if item["label"] == 1]
    return source_texts, target_texts


def load_model_and_sae():
    print(f"Loading base model directly from Hugging Face: {MODEL_NAME} ...")
    model = HookedTransformer.from_pretrained(
        MODEL_NAME,
        device=DEVICE,
        torch_dtype=RUNTIME_DTYPE,
    )
    print("Model loaded.")

    print("Loading SAE directly from Hugging Face...")
    sae, _, _ = SAE.from_pretrained(release=SAE_RELEASE, sae_id=SAE_ID)
    sae = sae.to(DEVICE)
    print("SAE loaded.")
    return model, sae


def load_or_precompute_latents(
    extractor: LinearConceptExtractor,
    dataset,
    cache_dir: str,
    split_name: str,
) -> Tuple[np.ndarray, np.ndarray]:
    if DIST_CTX.is_main:
        os.makedirs(cache_dir, exist_ok=True)
    DIST_CTX.barrier()
    latents_path = os.path.join(cache_dir, f"{split_name}_latents.npy")
    labels_path = os.path.join(cache_dir, f"{split_name}_labels.npy")

    cache_payload = None
    if DIST_CTX.is_main and os.path.exists(latents_path) and os.path.exists(labels_path):
        print(f"Loading cached Stage 1 latents for {split_name} from {cache_dir}")
        cache_payload = (
            np.load(latents_path).astype(np.float32),
            np.load(labels_path).astype(np.int64),
        )
    cache_payload = DIST_CTX.broadcast_object(cache_payload, src=0)
    if cache_payload is not None:
        return cache_payload

    print(
        f"Rank {DIST_CTX.rank}/{DIST_CTX.world_size} precomputing Stage 1 latents "
        f"for {split_name} ..."
    )
    assigned_indices = rank_shard(
        list(range(len(dataset["text"]))),
        rank=DIST_CTX.rank,
        world_size=DIST_CTX.world_size,
    )
    local_records = extractor.precompute_latents_for_indices(
        text_dataset=dataset,
        indices=assigned_indices,
        batch_size=4,
    )
    gathered_records = DIST_CTX.all_gather_object(local_records)

    merged_payload = None
    if DIST_CTX.is_main:
        flat_records = [
            record
            for rank_records in gathered_records
            for record in rank_records
        ]
        latents_np, labels_np = stack_indexed_latents(flat_records)
        np.save(latents_path, latents_np)
        np.save(labels_path, labels_np)
        print(f"Saved latent cache for {split_name} to {cache_dir}")
        merged_payload = (latents_np, labels_np)

    merged_payload = DIST_CTX.broadcast_object(merged_payload, src=0)
    return merged_payload


def resolve_probe_output_path(file_name_or_path: str) -> str:
    if os.path.isabs(file_name_or_path):
        return file_name_or_path
    return os.path.join(OUTPUT_DIR, file_name_or_path)


def default_ssv_checkpoint_path() -> str:
    return os.path.join(OUTPUT_DIR, f"{DATASET_TYPE}_ssv_results.pt")


def resolve_ssv_checkpoint_path() -> str:
    return SSV_CHECKPOINT or default_ssv_checkpoint_path()


def metadata_output_path_for_generation(generation_path: str) -> str:
    default_generation_path = os.path.abspath(os.path.join(OUTPUT_DIR, "generation_results.json"))
    if os.path.abspath(generation_path) == default_generation_path:
        return os.path.join(OUTPUT_DIR, "tokenlevel_generation_metadata.json")
    root, _ = os.path.splitext(generation_path)
    return f"{root}_tokenlevel_generation_metadata.json"


def _strip_sample_index(record: Dict) -> Dict:
    return {key: value for key, value in record.items() if key != "_sample_index"}


def _index_generation_results(results: Dict, sample_indices: List[int]) -> Dict:
    indexed = {}
    for key, records in results.items():
        indexed[key] = [
            {"_sample_index": int(sample_index), **record}
            for sample_index, record in zip(sample_indices, records)
        ]
    return indexed


def _merge_indexed_generation_results(rank_payloads: List[Dict]) -> Dict:
    merged = {}
    key_order = ["baseline", *[float(scale) for scale in STEER_SCALES]]
    for key in key_order:
        records = []
        for payload in rank_payloads:
            records.extend(payload.get(key, []))
        records.sort(key=lambda item: int(item["_sample_index"]))
        merged[key] = [_strip_sample_index(record) for record in records]
    return merged


def _index_tokenlevel_metadata(metadata: Dict | None, sample_indices: List[int]) -> Dict | None:
    if metadata is None:
        return None
    indexed = {}
    for key, records in metadata.items():
        indexed[key] = [
            {"_sample_index": int(sample_index), **record}
            for sample_index, record in zip(sample_indices, records)
        ]
    return indexed


def _merge_indexed_tokenlevel_metadata(rank_payloads: List[Dict | None]) -> Dict | None:
    non_empty = [payload for payload in rank_payloads if payload]
    if not non_empty:
        return None

    merged = {}
    metadata_keys = sorted({key for payload in non_empty for key in payload.keys()})
    for key in metadata_keys:
        records = []
        for payload in non_empty:
            records.extend(payload.get(key, []))
        records.sort(key=lambda item: int(item["_sample_index"]))
        merged[key] = [_strip_sample_index(record) for record in records]
    return merged


def generate_and_save_outputs(
    trainer: SSVTrainer,
    test_dataset,
    source_name: str,
    ssv,
    *,
    steering_method: str,
    scorer=None,
    important_dims=None,
) -> Tuple[Dict, Dict | None, str]:
    all_source_test_texts = [item["text"] for item in test_dataset if item["label"] == 0]
    if GENERATION_TEST_SAMPLES > 0:
        source_test_texts = all_source_test_texts[:GENERATION_TEST_SAMPLES]
    else:
        source_test_texts = all_source_test_texts
    assigned_indices = rank_shard(
        list(range(len(source_test_texts))),
        rank=DIST_CTX.rank,
        world_size=DIST_CTX.world_size,
    )
    assigned_texts = [source_test_texts[index] for index in assigned_indices]
    print(
        f"Rank {DIST_CTX.rank}/{DIST_CTX.world_size} generating {len(assigned_texts)} "
        f"of {len(source_test_texts)} selected {source_name} samples..."
    )

    tokenlevel_metadata = None
    if steering_method == "tokenlevel":
        if scorer is None or important_dims is None:
            raise ValueError("Token-level generation requires scorer and important_dims.")
        generation_results, tokenlevel_metadata = trainer.test_tokenlevel(
            ssv=ssv,
            scorer=scorer,
            important_dims=important_dims,
            test_texts=assigned_texts,
            scale_factors=STEER_SCALES,
            max_new_tokens=MAX_NEW_TOKENS,
            temperature=GENERATION_TEMPERATURE,
            top_p=GENERATION_TOP_P,
            min_new_tokens=MIN_NEW_TOKENS,
            metadata_top_k=TOKENLEVEL_METADATA_TOP_K,
            max_metadata_steps=TOKENLEVEL_METADATA_MAX_STEPS,
        )
    elif steering_method == "psr":
        if scorer is None:
            raise ValueError("PSR generation requires a PSR scorer.")
        generation_results, tokenlevel_metadata = trainer.test_psr(
            direction=ssv,
            scorer=scorer,
            test_texts=assigned_texts,
            scale_factors=STEER_SCALES,
            max_new_tokens=MAX_NEW_TOKENS,
            temperature=GENERATION_TEMPERATURE,
            top_p=GENERATION_TOP_P,
            min_new_tokens=MIN_NEW_TOKENS,
            metadata_top_k=PSR_METADATA_TOP_K,
            max_metadata_steps=PSR_METADATA_MAX_STEPS,
        )
    else:
        generation_results = trainer.test(
            ssv=ssv,
            test_texts=assigned_texts,
            scale_factors=STEER_SCALES,
            max_new_tokens=MAX_NEW_TOKENS,
            temperature=GENERATION_TEMPERATURE,
            top_p=GENERATION_TOP_P,
            min_new_tokens=MIN_NEW_TOKENS,
        )

    generation_path = resolve_probe_output_path(GENERATION_OUTPUT_FILE)
    indexed_results = _index_generation_results(generation_results, assigned_indices)
    indexed_metadata = _index_tokenlevel_metadata(tokenlevel_metadata, assigned_indices)
    gathered_results = DIST_CTX.all_gather_object(indexed_results)
    gathered_metadata = DIST_CTX.all_gather_object(indexed_metadata)

    merged_results = {}
    merged_metadata = None
    if DIST_CTX.is_main:
        merged_results = _merge_indexed_generation_results(gathered_results)
        merged_metadata = _merge_indexed_tokenlevel_metadata(gathered_metadata)
        save_json(generation_path, merged_results)
        if merged_metadata is not None:
            save_json(metadata_output_path_for_generation(generation_path), merged_metadata)

    merged_results = DIST_CTX.broadcast_object(merged_results, src=0)
    merged_metadata = DIST_CTX.broadcast_object(merged_metadata, src=0)
    return merged_results, merged_metadata, generation_path


def load_trained_ssv_payload(checkpoint_path: str, expected_steering_method: str) -> Dict:
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(
            f"SSV checkpoint not found: {checkpoint_path}. "
            "Train first or pass --ssv-checkpoint PATH."
        )

    # PyTorch 2.6 changed torch.load's default to weights_only=True, which
    # rejects checkpoints containing numpy metadata. These checkpoints are
    # produced locally by this script and need the full payload.
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict):
        raise ValueError(f"SSV checkpoint must contain a dictionary payload: {checkpoint_path}")
    if "ssv" not in payload:
        raise ValueError(f"SSV checkpoint is missing required key 'ssv': {checkpoint_path}")

    checkpoint_dataset = payload.get("dataset_type")
    if checkpoint_dataset is not None and checkpoint_dataset != DATASET_TYPE:
        print(
            f"Warning: checkpoint dataset_type={checkpoint_dataset!r} differs from "
            f"current --dataset-type={DATASET_TYPE!r}; continuing."
        )

    checkpoint_method = payload.get("steering_method") or expected_steering_method
    if checkpoint_method != expected_steering_method:
        print(
            f"Warning: checkpoint steering_method={checkpoint_method!r} differs from "
            f"current pipeline steering_method={expected_steering_method!r}; "
            f"using checkpoint method {checkpoint_method!r} for generation."
        )

    if checkpoint_method == "tokenlevel":
        missing = [
            key
            for key in ("important_dims", "scorer_state_dict")
            if payload.get(key) is None
        ]
        if missing:
            raise ValueError(
                "Token-level SSV checkpoint is missing required key(s): "
                f"{', '.join(missing)}"
            )
    elif checkpoint_method == "psr":
        missing = [
            key
            for key in ("psr_direction", "psr_state_dict", "psr_hidden_dim")
            if payload.get(key) is None
        ]
        if missing:
            raise ValueError(
                "PSR checkpoint is missing required key(s): "
                f"{', '.join(missing)}"
            )

    payload["_checkpoint_steering_method"] = checkpoint_method
    return payload


def build_scorer_from_payload(payload: Dict):
    important_dims = np.asarray(payload["important_dims"], dtype=np.int64)
    scorer_state = payload.get("scorer_state_dict")
    scorer = TokenLevelScorer(
        input_dim=len(important_dims),
        hidden_dim=int(payload.get("scorer_hidden_dim") or TOKENLEVEL_SCORER_HIDDEN_DIM),
        dropout=float(payload.get("scorer_dropout") or TOKENLEVEL_SCORER_DROPOUT),
    ).to(DEVICE)
    scorer.load_state_dict(scorer_state)
    scorer.eval()
    return scorer, important_dims


def build_psr_scorer_from_payload(payload: Dict):
    scorer_state = payload.get("psr_state_dict")
    scorer = PSRScorer(hidden_dim=int(payload["psr_hidden_dim"])).to(DEVICE)
    scorer.load_state_dict(scorer_state)
    scorer.eval()
    return scorer


def validate_stage3_source_metadata(metadata: Dict, source_label: str) -> None:
    required = {
        "dataset_type": DATASET_TYPE,
        "model_name": MODEL_NAME,
        "target_layer": TARGET_LAYER,
        "sae_release": SAE_RELEASE,
        "sae_id": SAE_ID,
    }
    missing = [key for key in required if key not in metadata]
    if missing:
        raise ValueError(
            f"Stage3 {source_label} is missing required metadata key(s): "
            f"{', '.join(missing)}"
        )
    mismatches = [
        f"{key}: checkpoint={metadata.get(key)!r}, current={expected!r}"
        for key, expected in required.items()
        if metadata.get(key) != expected
    ]
    if mismatches:
        raise ValueError(
            f"Stage3 {source_label} metadata mismatch; refusing cross-task/cross-model reuse. "
            + "; ".join(mismatches)
        )


def load_stage3_checkpoint_payload() -> Tuple[Dict, str, str]:
    if not STAGE3_SSV_CHECKPOINT:
        raise ValueError(
            "paper_tokenlevel_stage3 requires --stage3-ssv-checkpoint "
            "or SAE_SSV_STAGE3_SSV_CHECKPOINT."
        )
    checkpoint_path = STAGE3_SSV_CHECKPOINT
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Stage3 SSV checkpoint not found: {checkpoint_path}")

    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict):
        raise ValueError(f"Stage3 SSV checkpoint must contain a dictionary payload: {checkpoint_path}")
    if "ssv" not in payload:
        raise ValueError(f"Stage3 SSV checkpoint is missing required key 'ssv': {checkpoint_path}")
    validate_stage3_source_metadata(payload, "SSV checkpoint")

    source_steering_method = payload.get("steering_method", "baseline")
    if source_steering_method != "baseline":
        raise ValueError(
            "paper_tokenlevel_stage3 expects a baseline Stage 2 checkpoint; "
            f"got steering_method={source_steering_method!r} from {checkpoint_path}"
        )
    return payload, os.path.abspath(checkpoint_path), source_steering_method


def load_stage3_artifact_important_dims() -> Tuple[np.ndarray, Dict, str]:
    if not STAGE1_ARTIFACT_DIR:
        raise ValueError(
            "Stage3 checkpoint does not contain important_dims; pass --stage1-artifact-dir "
            "or set SAE_SSV_STAGE1_ARTIFACT_DIR."
        )
    dims_path = os.path.join(STAGE1_ARTIFACT_DIR, f"{DATASET_TYPE}_important_dimensions.npy")
    metadata_path = os.path.join(STAGE1_ARTIFACT_DIR, "final_stage1_metadata.json")
    if not os.path.exists(dims_path):
        raise FileNotFoundError(f"Stage1 important dims not found: {dims_path}")
    if not os.path.exists(metadata_path):
        raise FileNotFoundError(
            f"Stage1 metadata not found for strict Stage3 validation: {metadata_path}"
        )

    with open(metadata_path, "r", encoding="utf-8") as handle:
        metadata = json.load(handle)
    validate_stage3_source_metadata(metadata, "Stage1 artifact")
    return np.load(dims_path).astype(np.int64), metadata, os.path.abspath(dims_path)


def load_stage3_sources() -> Tuple[np.ndarray, np.ndarray, Dict]:
    payload, checkpoint_path, source_steering_method = load_stage3_checkpoint_payload()
    checkpoint_dims = payload.get("important_dims")
    stage1_metadata = None
    stage1_dims_path = None
    if checkpoint_dims is not None:
        important_dims = np.asarray(checkpoint_dims, dtype=np.int64)
        important_dims_source = "checkpoint"
    else:
        important_dims, stage1_metadata, stage1_dims_path = load_stage3_artifact_important_dims()
        important_dims_source = "stage1_artifact"

    if important_dims.ndim != 1 or important_dims.size == 0:
        raise ValueError("Stage3 important_dims must be a non-empty 1D array.")

    fixed_ssv = np.asarray(payload["ssv"], dtype=np.float32)
    if fixed_ssv.ndim != 1:
        raise ValueError("Stage3 fixed SSV must be a 1D full SAE-space vector.")
    max_dim = int(np.max(important_dims))
    if max_dim >= fixed_ssv.shape[0]:
        raise ValueError(
            "Stage3 important_dims contain indices outside the fixed SSV: "
            f"max_dim={max_dim}, ssv_dim={fixed_ssv.shape[0]}"
        )

    metadata = {
        "stage": "tokenlevel_stage3",
        "source_checkpoint": checkpoint_path,
        "source_steering_method": source_steering_method,
        "important_dims_source": important_dims_source,
        "stage1_dims_path": stage1_dims_path,
        "checkpoint_metadata": {
            key: payload.get(key)
            for key in (
                "dataset_type",
                "experiment_tag",
                "model_name",
                "target_layer",
                "sae_release",
                "sae_id",
                "pipeline_mode",
                "steering_method",
                "d_steer",
            )
        },
        "stage1_artifact_metadata": stage1_metadata,
    }
    return fixed_ssv, important_dims, metadata


def save_tokenlevel_training_summary(
    *,
    losses: Dict,
    important_dims,
    training_time,
    scorer,
    stage3_source_metadata: Dict | None = None,
) -> None:
    if STEERING_METHOD != "tokenlevel":
        return

    def last_or_none(key: str):
        values = losses.get(key)
        if not values:
            return None
        return float(values[-1])

    scorer_parameter_count = None
    if scorer is not None:
        scorer_parameter_count = int(sum(param.numel() for param in scorer.parameters()))

    save_json(
        os.path.join(OUTPUT_DIR, "tokenlevel_training_summary.json"),
        {
            "experiment_tag": EXPERIMENT_TAG,
            "dataset_type": DATASET_TYPE,
            "pipeline_mode": PIPELINE_MODE,
            "steering_method": STEERING_METHOD,
            "stage": "tokenlevel_stage3" if IS_TOKENLEVEL_STAGE3 else "tokenlevel_stage2",
            "stage3_fixed_ssv": bool(IS_TOKENLEVEL_STAGE3),
            "source_checkpoint": (
                None if stage3_source_metadata is None else stage3_source_metadata.get("source_checkpoint")
            ),
            "trainable_parameters": (
                ["token_level_scorer"]
                if IS_TOKENLEVEL_STAGE3
                else ["token_level_scorer", "ssv_selected"]
            ),
            "training_time": str(training_time),
            "d_steer": int(len(important_dims)),
            "important_dims": np.asarray(important_dims, dtype=np.int64),
            "scorer": {
                "hidden_dim": int(TOKENLEVEL_SCORER_HIDDEN_DIM),
                "dropout": float(TOKENLEVEL_SCORER_DROPOUT),
                "parameter_count": scorer_parameter_count,
            },
            "optimization": {
                "optimizer": "AdamW",
                "stage2_lr": float(STAGE2_LR),
                "stage2_max_iter": int(STAGE2_MAX_ITER),
                "batch_size": int(TOKENLEVEL_BATCH_SIZE),
                "max_teacher_forcing_steps": int(TOKENLEVEL_MAX_TRAIN_STEPS),
                "lambda_dist": float(STAGE2_LAMBDA_DIST),
                "lambda_lm": float(STAGE2_LAMBDA_LM),
                "lambda_reg": float(STAGE2_LAMBDA_REG),
                "lambda_entropy": float(TOKENLEVEL_LAMBDA_ENTROPY),
                "lambda_scorer_l2": float(TOKENLEVEL_LAMBDA_SCORER_L2),
                "grad_clip": float(TOKENLEVEL_GRAD_CLIP),
                "skip_normalization": bool(STAGE2_SKIP_NORMALIZATION),
            },
            "final_metrics": {
                "total": last_or_none("total"),
                "distance": last_or_none("distance"),
                "lm": last_or_none("lm"),
                "reg": last_or_none("reg"),
                "entropy": last_or_none("entropy"),
                "processed_steps": last_or_none("processed_steps"),
            },
            "loss_history": losses,
            "checkpoint_file": f"{DATASET_TYPE}_ssv_results.pt",
            "scorer_state_dict_location": f"{DATASET_TYPE}_ssv_results.pt::scorer_state_dict",
        },
    )


def save_psr_training_summary(*, losses: Dict, training_time, scorer) -> None:
    if STEERING_METHOD != "psr":
        return

    def last_or_none(key: str):
        values = losses.get(key)
        if not values:
            return None
        return float(values[-1])

    scorer_parameter_count = None
    if scorer is not None:
        scorer_parameter_count = int(sum(param.numel() for param in scorer.parameters()))

    save_json(
        os.path.join(OUTPUT_DIR, "psr_training_summary.json"),
        {
            "experiment_tag": EXPERIMENT_TAG,
            "dataset_type": DATASET_TYPE,
            "pipeline_mode": PIPELINE_MODE,
            "steering_method": STEERING_METHOD,
            "stage": "psr_ll_single_layer",
            "training_time": str(training_time),
            "target_layer": int(TARGET_LAYER),
            "scorer": {
                "architecture": "Linear(hidden_dim, 1) + ReLU",
                "parameter_count": scorer_parameter_count,
            },
            "optimization": {
                "optimizer": "AdamW",
                "stage2_lr": float(STAGE2_LR),
                "stage2_max_iter": int(STAGE2_MAX_ITER),
                "batch_size": int(TOKENLEVEL_BATCH_SIZE),
                "max_teacher_forcing_steps": int(TOKENLEVEL_MAX_TRAIN_STEPS),
                "lambda_direction_l2": float(PSR_LAMBDA_DIRECTION_L2),
                "lambda_scorer_l2": float(PSR_LAMBDA_SCORER_L2),
                "lambda_coeff_coverage": float(PSR_LAMBDA_COEFF_COVERAGE),
                "grad_clip": float(TOKENLEVEL_GRAD_CLIP),
            },
            "final_metrics": {
                "total": last_or_none("total"),
                "lm": last_or_none("lm"),
                "reg": last_or_none("reg"),
                "coeff_mean": last_or_none("coeff_mean"),
                "coeff_max": last_or_none("coeff_max"),
                "processed_steps": last_or_none("processed_steps"),
            },
            "loss_history": losses,
            "checkpoint_file": f"{DATASET_TYPE}_ssv_results.pt",
            "psr_state_dict_location": f"{DATASET_TYPE}_ssv_results.pt::psr_state_dict",
            "psr_direction_location": f"{DATASET_TYPE}_ssv_results.pt::psr_direction",
        },
    )


def rerun_generation_from_checkpoint(test_dataset, source_name: str) -> None:
    checkpoint_path = resolve_ssv_checkpoint_path()
    print("\n========== REUSE TRAINED SSV ==========")
    print(f"Rank {DIST_CTX.rank}/{DIST_CTX.world_size} loading SSV checkpoint: {checkpoint_path}")
    payload = load_trained_ssv_payload(checkpoint_path, STEERING_METHOD)
    steering_method = payload["_checkpoint_steering_method"]

    model, sae = load_model_and_sae()
    trainer = SSVTrainer(model, sae, layer=TARGET_LAYER, device=DEVICE)

    scorer = None
    important_dims = payload.get("important_dims")
    if steering_method == "tokenlevel":
        scorer, important_dims = build_scorer_from_payload(payload)
    elif steering_method == "psr":
        scorer = build_psr_scorer_from_payload(payload)

    _, _, generation_path = generate_and_save_outputs(
        trainer=trainer,
        test_dataset=test_dataset,
        source_name=source_name,
        ssv=payload["psr_direction"] if steering_method == "psr" else payload["ssv"],
        steering_method=steering_method,
        scorer=scorer,
        important_dims=important_dims,
    )
    if DIST_CTX.is_main:
        print(f"Reused SSV generation saved to: {generation_path}")

    trainer.cleanup()
    del trainer, model, sae, scorer
    gc.collect()
    clear_memory()


def run_tokenlevel_stage3(
    *,
    source_train_full,
    target_train_full,
    test_dataset,
    source_name: str,
    target_name: str,
) -> None:
    print("\n========== TOKEN-LEVEL STAGE3 (FIXED SSV) ==========")
    fixed_ssv, important_dims, stage3_source_metadata = load_stage3_sources()
    print(
        f"Loaded fixed Stage2 SSV from {stage3_source_metadata['source_checkpoint']} "
        f"with d_steer={len(important_dims)} "
        f"(important_dims_source={stage3_source_metadata['important_dims_source']})."
    )

    model, sae = load_model_and_sae()
    trainer = SSVTrainer(model, sae, layer=TARGET_LAYER, device=DEVICE)
    start_time = datetime.now()
    (
        ssv,
        unnormalized_ssv,
        initial_ssv,
        losses,
        scorer,
    ) = trainer.train_tokenlevel_stage3(
        source_texts=source_train_full,
        target_texts=target_train_full,
        important_dims=important_dims,
        fixed_ssv=fixed_ssv,
        lambda_dist=STAGE2_LAMBDA_DIST,
        lambda_reg=STAGE2_LAMBDA_REG,
        lambda_lm=STAGE2_LAMBDA_LM,
        lr=STAGE2_LR,
        max_iter=STAGE2_MAX_ITER,
        batch_size=TOKENLEVEL_BATCH_SIZE,
        scorer_hidden_dim=TOKENLEVEL_SCORER_HIDDEN_DIM,
        scorer_dropout=TOKENLEVEL_SCORER_DROPOUT,
        lambda_entropy=TOKENLEVEL_LAMBDA_ENTROPY,
        lambda_scorer_l2=TOKENLEVEL_LAMBDA_SCORER_L2,
        max_teacher_forcing_steps=TOKENLEVEL_MAX_TRAIN_STEPS,
        grad_clip=TOKENLEVEL_GRAD_CLIP,
    )
    training_time = datetime.now() - start_time
    print(f"Token-level Stage3 training completed in: {training_time}")

    all_source_test_texts = [item["text"] for item in test_dataset if item["label"] == 0]
    if SKIP_GENERATION:
        source_test_texts = []
    elif GENERATION_TEST_SAMPLES > 0:
        source_test_texts = all_source_test_texts[:GENERATION_TEST_SAMPLES]
    else:
        source_test_texts = all_source_test_texts

    if DIST_CTX.is_main:
        save_json(
            os.path.join(OUTPUT_DIR, "stage3_source_metadata.json"),
            stage3_source_metadata,
        )
        checkpoint_path = os.path.join(OUTPUT_DIR, f"{DATASET_TYPE}_ssv_results.pt")
        torch.save(
            {
                "ssv": ssv,
                "unnormalized_ssv": unnormalized_ssv,
                "initial_ssv": initial_ssv,
                "losses": losses,
                "important_dims": important_dims,
                "training_time": str(training_time),
                "dataset_type": DATASET_TYPE,
                "experiment_tag": EXPERIMENT_TAG,
                "source_class": source_name,
                "target_class": target_name,
                "model_name": MODEL_NAME,
                "target_layer": TARGET_LAYER,
                "sae_release": SAE_RELEASE,
                "sae_id": SAE_ID,
                "pipeline_mode": PIPELINE_MODE,
                "steering_method": STEERING_METHOD,
                "stage": "tokenlevel_stage3",
                "stage3_fixed_ssv": True,
                "source_checkpoint": stage3_source_metadata["source_checkpoint"],
                "source_steering_method": stage3_source_metadata["source_steering_method"],
                "important_dims_source": stage3_source_metadata["important_dims_source"],
                "d_steer": int(len(important_dims)),
                "stage2_optimizer": "frozen_ssv_adamw_scorer_only",
                "stage2_lr": STAGE2_LR,
                "stage2_batch_size": None,
                "stage2_max_iter": STAGE2_MAX_ITER,
                "steer_scales": STEER_SCALES,
                "skip_generation": bool(SKIP_GENERATION),
                "generation_test_samples": int(GENERATION_TEST_SAMPLES),
                "generation_temperature": float(GENERATION_TEMPERATURE),
                "generation_top_p": float(GENERATION_TOP_P),
                "min_new_tokens": int(MIN_NEW_TOKENS),
                "generation_output_file": GENERATION_OUTPUT_FILE,
                "generated_sample_count": int(len(source_test_texts)),
                "available_source_test_count": int(len(all_source_test_texts)),
                "selected_indices_count": int(len(important_dims)),
                "selected_dim_count": int(len(important_dims)),
                "tokenlevel_batch_size": TOKENLEVEL_BATCH_SIZE,
                "tokenlevel_max_train_steps": TOKENLEVEL_MAX_TRAIN_STEPS,
                "scorer_hidden_dim": TOKENLEVEL_SCORER_HIDDEN_DIM,
                "scorer_dropout": TOKENLEVEL_SCORER_DROPOUT,
                "scorer_state_dict": scorer.state_dict(),
            },
            checkpoint_path,
        )
        print(f"Saved token-level Stage3 checkpoint to: {checkpoint_path}")

    if not SKIP_GENERATION:
        generate_and_save_outputs(
            trainer=trainer,
            test_dataset=test_dataset,
            source_name=source_name,
            ssv=ssv,
            steering_method=STEERING_METHOD,
            scorer=scorer,
            important_dims=important_dims,
        )
    elif DIST_CTX.is_main:
        print("Skipping final generation because --skip-generation is enabled.")

    save_tokenlevel_training_summary(
        losses=losses,
        important_dims=important_dims,
        training_time=training_time,
        scorer=scorer,
        stage3_source_metadata=stage3_source_metadata,
    )

    trainer.cleanup()
    del trainer, model, sae, scorer
    gc.collect()
    clear_memory()


def refit_final_model(
    top_k_dims: int,
    train_latents: np.ndarray,
    train_labels: np.ndarray,
    source_train_full: List[str],
    target_train_full: List[str],
    test_dataset,
    source_name: str,
    target_name: str,
) -> None:
    np.random.seed(RANDOM_SEED)
    torch.manual_seed(RANDOM_SEED)

    print("\n========== PAPER-ALIGNED FEATURE SELECTION ==========")
    print(
        f"Using F-statistic coarse top-k={COARSE_TOP_K}, "
        f"separability d range=[{DSTEER_MIN}, {DSTEER_MAX}] step={DSTEER_STEP}, "
        f"fraction={DSTEER_SELECTION_FRACTION:g}, eps={DSTEER_SELECTION_EPS:g}"
    )

    model, sae = load_model_and_sae()
    extractor = LinearConceptExtractor(
        sae=sae,
        language_model=model,
        target_layer=TARGET_LAYER,
        device=DEVICE,
        use_l1=LEGACY_USE_L1,
        lambda_l1=LEGACY_L1_LAMBDA,
    )
    trainer = SSVTrainer(model, sae, layer=TARGET_LAYER, device=DEVICE)

    selected_latents, selected_indices, f_scores = extractor.select_features_by_f_statistic(
        train_latents,
        train_labels,
        top_k=COARSE_TOP_K,
    )
    (
        standardized_selected_latents,
        stage1_standardization_mean,
        stage1_standardization_scale,
    ) = extractor.standardize_latents(selected_latents)
    assigned_probe_ids = probe_ids_for_rank(
        num_probes=STAGE1_NUM_PROBES,
        rank=DIST_CTX.rank,
        world_size=DIST_CTX.world_size,
    )
    (
        classifiers,
        local_importance_probe_vectors,
        local_direction_probe_vectors,
        local_probe_stats,
    ) = extractor.train_multiple_linear_classifiers(
        latents=standardized_selected_latents,
        labels=train_labels,
        num_probes=STAGE1_NUM_PROBES,
        probe_ids=assigned_probe_ids,
        subset_fraction=STAGE1_SUBSET_FRACTION,
        seed=STAGE1_SEED,
        val_size=0.0,
        batch_size=32,
        num_epochs=STAGE1_PROBE_EPOCHS,
        lr=1e-4,
        weight_decay=5e-2,
        use_l1=LEGACY_USE_L1,
        lambda_l1=LEGACY_L1_LAMBDA,
    )

    gathered_probe_payloads = DIST_CTX.all_gather_object(
        {
            "rank": int(DIST_CTX.rank),
            "importance_probe_vectors": local_importance_probe_vectors,
            "direction_probe_vectors": local_direction_probe_vectors,
            "probe_stats": local_probe_stats,
        }
    )
    importance_probe_vectors = None
    direction_probe_vectors = None
    probe_stats = None
    probe_error = None
    if DIST_CTX.is_main:
        stats_by_id = {}
        importance_vectors_by_id = {}
        direction_vectors_by_id = {}
        for payload in gathered_probe_payloads:
            for stat, importance_vector, direction_vector in zip(
                payload["probe_stats"],
                payload["importance_probe_vectors"],
                payload["direction_probe_vectors"],
            ):
                probe_id = int(stat["probe_id"])
                if probe_id in stats_by_id:
                    probe_error = f"Duplicate probe_id {probe_id} in gathered probe payloads"
                    break
                stats_by_id[probe_id] = stat
                importance_vectors_by_id[probe_id] = np.asarray(importance_vector, dtype=np.float32)
                direction_vectors_by_id[probe_id] = np.asarray(direction_vector, dtype=np.float32)
            if probe_error is not None:
                break
        ordered_ids = sorted(importance_vectors_by_id)
        if probe_error is None and ordered_ids != list(range(STAGE1_NUM_PROBES)):
            probe_error = (
                f"Expected probe ids 0..{STAGE1_NUM_PROBES - 1}, got {ordered_ids}"
            )
    probe_error = DIST_CTX.broadcast_object(probe_error, src=0)
    if probe_error is not None:
        raise RuntimeError(probe_error)

    if DIST_CTX.is_main:
        importance_probe_vectors = np.stack(
            [importance_vectors_by_id[probe_id] for probe_id in ordered_ids],
            axis=0,
        )
        direction_probe_vectors = np.stack(
            [direction_vectors_by_id[probe_id] for probe_id in ordered_ids],
            axis=0,
        )
        probe_stats = [stats_by_id[probe_id] for probe_id in ordered_ids]
    importance_probe_vectors = DIST_CTX.broadcast_object(importance_probe_vectors, src=0)
    direction_probe_vectors = DIST_CTX.broadcast_object(direction_probe_vectors, src=0)
    probe_stats = DIST_CTX.broadcast_object(probe_stats, src=0)

    importance_scores, concept_direction = extractor.aggregate_probe_vectors(
        importance_probe_vectors,
        direction_probe_vectors,
    )
    important_dims, best_separation, separability_sweep, probe_rank_order = (
        extractor.select_dims_by_separability(
            standardized_selected_latents,
            train_labels,
            selected_indices,
            importance_scores,
            concept_direction,
            d_min=DSTEER_MIN,
            d_max=min(DSTEER_MAX, len(selected_indices)),
            d_step=DSTEER_STEP,
            separation_tolerance=DSTEER_SELECTION_EPS,
            separation_fraction=DSTEER_SELECTION_FRACTION,
        )
    )

    if len(important_dims) == 0:
        raise RuntimeError(
            "No SAE dimensions selected by paper-aligned feature selection. "
            f"coarse_top_k={COARSE_TOP_K}, selected_indices_count={len(selected_indices)}"
        )

    primary_classifier = classifiers[0] if classifiers else None
    if DIST_CTX.is_main and primary_classifier is None:
        raise RuntimeError("Rank 0 did not train a primary classifier for probe_id=0")
    stage1_train_acc = float(np.mean([p["test_accuracy"] for p in probe_stats]))
    stage1_train_f1 = float(np.mean([p["test_f1"] for p in probe_stats]))
    model_info = {
        "model_name": MODEL_NAME,
        "sae_release": SAE_RELEASE,
        "sae_id": SAE_ID,
        "input_dim": int(selected_latents.shape[1]),
        "target_layer": TARGET_LAYER,
        "num_probes": int(STAGE1_NUM_PROBES),
        "subset_fraction": float(STAGE1_SUBSET_FRACTION),
        "coarse_selection_method": "f_statistic_topk",
        "coarse_top_k": int(COARSE_TOP_K),
        "ranking_method": "mean_abs_probe_vector",
        "stage1_latent_standardization": "zscore_after_f_stat_topk",
        "direction_source": "positive_class_weight",
        "dsteer_selection_method": "best_fraction_smallest_d",
        "dsteer_selection_eps": float(DSTEER_SELECTION_EPS),
        "dsteer_selection_fraction": float(DSTEER_SELECTION_FRACTION),
        "d_steer": int(len(important_dims)),
        "best_separation": best_separation,
        "test_accuracy_mean": stage1_train_acc,
        "test_f1_mean": stage1_train_f1,
        "test_accuracy_std": float(np.std([p["test_accuracy"] for p in probe_stats])),
        "test_f1_std": float(np.std([p["test_f1"] for p in probe_stats])),
    }

    if DIST_CTX.is_main:
        np.save(os.path.join(OUTPUT_DIR, "selected_indices.npy"), selected_indices)
        np.save(os.path.join(OUTPUT_DIR, "coarse_selected_indices.npy"), selected_indices)
        np.save(os.path.join(OUTPUT_DIR, "f_scores.npy"), f_scores)
        np.save(os.path.join(OUTPUT_DIR, "difference_vector.npy"), concept_direction)
        np.save(os.path.join(OUTPUT_DIR, "stage1_probe_vectors.npy"), importance_probe_vectors)
        np.save(os.path.join(OUTPUT_DIR, "stage1_importance.npy"), importance_scores)
        np.save(os.path.join(OUTPUT_DIR, "stage1_probe_rank_order.npy"), probe_rank_order)
    save_json(
        os.path.join(OUTPUT_DIR, "separability_sweep.json"),
        {
            "d_min": int(DSTEER_MIN),
            "d_max": int(min(DSTEER_MAX, len(selected_indices))),
            "d_step": int(DSTEER_STEP),
            "selection_eps": float(DSTEER_SELECTION_EPS),
            "selection_fraction": float(DSTEER_SELECTION_FRACTION),
            "best": best_separation,
            "sweep": separability_sweep,
        },
    )
    save_json(
        os.path.join(OUTPUT_DIR, "stage1_probe_stats.json"),
        {
            "num_probes": int(STAGE1_NUM_PROBES),
            "subset_fraction": float(STAGE1_SUBSET_FRACTION),
            "seed": int(STAGE1_SEED),
            "coarse_top_k": int(COARSE_TOP_K),
            "d_steer": int(len(important_dims)),
            "best_separation": best_separation,
            "coarse_selection_method": "f_statistic_topk",
            "ranking_method": "mean_abs_probe_vector",
            "stage1_latent_standardization": "zscore_after_f_stat_topk",
            "direction_source": "positive_class_weight",
            "dsteer_selection_method": "best_fraction_smallest_d",
            "dsteer_selection_eps": float(DSTEER_SELECTION_EPS),
            "dsteer_selection_fraction": float(DSTEER_SELECTION_FRACTION),
            "probe_stats": probe_stats,
        },
    )
    if DIST_CTX.is_main:
        np.save(
            os.path.join(OUTPUT_DIR, f"{DATASET_TYPE}_important_dimensions.npy"),
            important_dims,
        )
        torch.save(
            {
                "model_state_dict": primary_classifier.state_dict(),
                "model_info": model_info,
                "model_name": MODEL_NAME,
                "target_layer": TARGET_LAYER,
                "sae_release": SAE_RELEASE,
                "sae_id": SAE_ID,
                "coarse_top_k": int(COARSE_TOP_K),
                "d_steer": int(len(important_dims)),
                "stage1_num_probes": int(STAGE1_NUM_PROBES),
                "stage1_subset_fraction": float(STAGE1_SUBSET_FRACTION),
                "stage1_seed": int(STAGE1_SEED),
                "standardization_mean": stage1_standardization_mean,
                "standardization_scale": stage1_standardization_scale,
            },
            os.path.join(OUTPUT_DIR, f"linear_classifier_layer_{TARGET_LAYER}.pt"),
        )
    save_json(
        os.path.join(OUTPUT_DIR, "final_stage1_metadata.json"),
        {
            "experiment_tag": EXPERIMENT_TAG,
            "model_name": MODEL_NAME,
            "target_layer": TARGET_LAYER,
            "sae_release": SAE_RELEASE,
            "sae_id": SAE_ID,
            "pipeline_mode": PIPELINE_MODE,
            "steering_method": STEERING_METHOD,
            "top_k_dims": int(top_k_dims),
            "coarse_top_k": int(COARSE_TOP_K),
            "d_steer": int(len(important_dims)),
            "selection_source": "paper_aligned_f_stat_probe_separability",
            "selected_indices_count": int(len(selected_indices)),
            "selected_dim_count": int(len(important_dims)),
            "stage1_train_acc": float(stage1_train_acc),
            "stage1_train_f1": float(stage1_train_f1),
            "stage1_num_probes": int(STAGE1_NUM_PROBES),
            "stage1_subset_fraction": float(STAGE1_SUBSET_FRACTION),
            "stage1_seed": int(STAGE1_SEED),
            "stage1_selection_method": "f_statistic_topk_then_multi_probe_then_separability",
            "stage1_aggregation_method": "mean_abs_probe_vector",
            "stage1_latent_standardization": "zscore_after_f_stat_topk",
            "stage1_direction_source": "positive_class_weight",
            "dsteer_selection_method": "best_fraction_smallest_d",
            "dsteer_selection_fraction": float(DSTEER_SELECTION_FRACTION),
            "best_separation": best_separation,
            "model_info": model_info,
            **get_runtime_metadata(),
        },
    )

    print(
        f"Training final SSV with d_steer={len(important_dims)} "
        f"({len(important_dims)} dims)..."
    )
    start_time = datetime.now()
    scorer = None
    if STEERING_METHOD == "tokenlevel":
        if DIST_CTX.is_distributed:
            raise RuntimeError(
                "Token-level Stage 2 multi-GPU training is not supported yet. "
                "Use --gpu <id> for paper_tokenlevel, or use paper_baseline with --gpus."
            )
        (
            ssv,
            unnormalized_ssv,
            initial_ssv,
            losses,
            scorer,
        ) = trainer.train_tokenlevel(
            source_texts=source_train_full,
            target_texts=target_train_full,
            important_dims=important_dims,
            lambda_dist=STAGE2_LAMBDA_DIST,
            lambda_reg=STAGE2_LAMBDA_REG,
            lambda_lm=STAGE2_LAMBDA_LM,
            lr=STAGE2_LR,
            max_iter=STAGE2_MAX_ITER,
            batch_size=TOKENLEVEL_BATCH_SIZE,
            skip_normalization=STAGE2_SKIP_NORMALIZATION,
            scorer_hidden_dim=TOKENLEVEL_SCORER_HIDDEN_DIM,
            scorer_dropout=TOKENLEVEL_SCORER_DROPOUT,
            lambda_entropy=TOKENLEVEL_LAMBDA_ENTROPY,
            lambda_scorer_l2=TOKENLEVEL_LAMBDA_SCORER_L2,
            max_teacher_forcing_steps=TOKENLEVEL_MAX_TRAIN_STEPS,
            grad_clip=TOKENLEVEL_GRAD_CLIP,
        )
    elif STEERING_METHOD == "psr":
        if DIST_CTX.is_distributed:
            raise RuntimeError(
                "PSR-LL Stage 2 multi-GPU training is not supported yet. "
                "Use --gpu <id> for paper_psr_ll, or use paper_baseline with --gpus."
            )
        ssv, unnormalized_ssv, losses, scorer = trainer.train_psr_ll(
            source_texts=source_train_full,
            target_texts=target_train_full,
            lr=STAGE2_LR,
            max_iter=STAGE2_MAX_ITER,
            batch_size=TOKENLEVEL_BATCH_SIZE,
            lambda_direction_l2=PSR_LAMBDA_DIRECTION_L2,
            lambda_scorer_l2=PSR_LAMBDA_SCORER_L2,
            lambda_coeff_coverage=PSR_LAMBDA_COEFF_COVERAGE,
            max_teacher_forcing_steps=TOKENLEVEL_MAX_TRAIN_STEPS,
            grad_clip=TOKENLEVEL_GRAD_CLIP,
        )
        initial_ssv = unnormalized_ssv.copy()
    else:
        ssv, unnormalized_ssv, initial_ssv, losses = trainer.train(
            source_texts=source_train_full,
            target_texts=target_train_full,
            important_dims=important_dims,
            lambda_dist=STAGE2_LAMBDA_DIST,
            lambda_reg=STAGE2_LAMBDA_REG,
            lambda_lm=STAGE2_LAMBDA_LM,
            lr=STAGE2_LR,
            max_iter=STAGE2_MAX_ITER,
            batch_size=STAGE2_BATCH_SIZE,
            skip_normalization=STAGE2_SKIP_NORMALIZATION,
            dist_ctx=DIST_CTX,
        )
    training_time = datetime.now() - start_time
    print(f"Final training completed in: {training_time}")

    ssv_payload = {
        "ssv": ssv,
        "unnormalized_ssv": unnormalized_ssv,
        "initial_ssv": initial_ssv,
        "losses": losses,
    }
    ssv_payload = DIST_CTX.broadcast_object(ssv_payload, src=0)
    ssv = ssv_payload["ssv"]
    unnormalized_ssv = ssv_payload["unnormalized_ssv"]
    initial_ssv = ssv_payload["initial_ssv"]
    losses = ssv_payload["losses"]

    all_source_test_texts = [item["text"] for item in test_dataset if item["label"] == 0]
    if SKIP_GENERATION:
        source_test_texts = []
    elif GENERATION_TEST_SAMPLES > 0:
        source_test_texts = all_source_test_texts[:GENERATION_TEST_SAMPLES]
    else:
        source_test_texts = all_source_test_texts

    if DIST_CTX.is_main:
        checkpoint_path = os.path.join(OUTPUT_DIR, f"{DATASET_TYPE}_ssv_results.pt")
        torch.save(
            {
                "ssv": ssv,
                "unnormalized_ssv": unnormalized_ssv,
                "initial_ssv": initial_ssv,
                "losses": losses,
                "important_dims": important_dims,
                "training_time": str(training_time),
                "dataset_type": DATASET_TYPE,
                "experiment_tag": EXPERIMENT_TAG,
                "source_class": source_name,
                "target_class": target_name,
                "model_name": MODEL_NAME,
                "target_layer": TARGET_LAYER,
                "sae_release": SAE_RELEASE,
                "sae_id": SAE_ID,
                "pipeline_mode": PIPELINE_MODE,
                "top_k_dims": int(top_k_dims),
                "coarse_top_k": int(COARSE_TOP_K),
                "d_steer": int(len(important_dims)),
                "selection_source": "paper_aligned_f_stat_probe_separability",
                "legacy_use_l1": LEGACY_USE_L1,
                "legacy_l1_lambda": LEGACY_L1_LAMBDA,
                "stage1_num_probes": int(STAGE1_NUM_PROBES),
                "stage1_subset_fraction": float(STAGE1_SUBSET_FRACTION),
                "stage1_seed": int(STAGE1_SEED),
                "stage1_selection_method": "f_statistic_topk_then_multi_probe_then_separability",
                "stage1_aggregation_method": "mean_abs_probe_vector",
                "stage1_latent_standardization": "zscore_after_f_stat_topk",
                "stage1_direction_source": "positive_class_weight",
                "dsteer_selection_method": "best_fraction_smallest_d",
                "dsteer_selection_eps": float(DSTEER_SELECTION_EPS),
                "dsteer_selection_fraction": float(DSTEER_SELECTION_FRACTION),
                "best_separation": best_separation,
                "stage1_probe_epochs": STAGE1_PROBE_EPOCHS,
                "stage2_optimizer": "manual_sgd" if STEERING_METHOD == "baseline" else "AdamW",
                "stage2_lr": STAGE2_LR,
                "stage2_batch_size": (
                    TOKENLEVEL_BATCH_SIZE if STEERING_METHOD == "psr" else STAGE2_BATCH_SIZE
                ),
                "stage2_max_iter": STAGE2_MAX_ITER,
                "steer_scales": STEER_SCALES,
                "skip_generation": bool(SKIP_GENERATION),
                "generation_test_samples": int(GENERATION_TEST_SAMPLES),
                "generation_temperature": float(GENERATION_TEMPERATURE),
                "generation_top_p": float(GENERATION_TOP_P),
                "min_new_tokens": int(MIN_NEW_TOKENS),
                "generation_output_file": GENERATION_OUTPUT_FILE,
                "generated_sample_count": int(len(source_test_texts)),
                "available_source_test_count": int(len(all_source_test_texts)),
                "selected_indices_count": int(len(selected_indices)),
                "selected_dim_count": int(len(important_dims)),
                "stage1_train_acc": float(stage1_train_acc),
                "stage1_train_f1": float(stage1_train_f1),
                "steering_method": STEERING_METHOD,
                "tokenlevel_batch_size": TOKENLEVEL_BATCH_SIZE if STEERING_METHOD == "tokenlevel" else None,
                "tokenlevel_max_train_steps": TOKENLEVEL_MAX_TRAIN_STEPS if STEERING_METHOD == "tokenlevel" else None,
                "scorer_hidden_dim": TOKENLEVEL_SCORER_HIDDEN_DIM if STEERING_METHOD == "tokenlevel" else None,
                "scorer_dropout": TOKENLEVEL_SCORER_DROPOUT if STEERING_METHOD == "tokenlevel" else None,
                "scorer_state_dict": (
                    scorer.state_dict() if STEERING_METHOD == "tokenlevel" and scorer is not None else None
                ),
                "psr_direction": ssv if STEERING_METHOD == "psr" else None,
                "psr_state_dict": scorer.state_dict() if STEERING_METHOD == "psr" and scorer is not None else None,
                "psr_hidden_dim": int(len(ssv)) if STEERING_METHOD == "psr" else None,
                "psr_loss_history": losses if STEERING_METHOD == "psr" else None,
                "psr_lambda_direction_l2": PSR_LAMBDA_DIRECTION_L2 if STEERING_METHOD == "psr" else None,
                "psr_lambda_scorer_l2": PSR_LAMBDA_SCORER_L2 if STEERING_METHOD == "psr" else None,
                "psr_lambda_coeff_coverage": PSR_LAMBDA_COEFF_COVERAGE if STEERING_METHOD == "psr" else None,
            },
            checkpoint_path,
        )
        print(f"Saved SSV checkpoint before generation to: {checkpoint_path}")

    if not SKIP_GENERATION:
        generate_and_save_outputs(
            trainer=trainer,
            test_dataset=test_dataset,
            source_name=source_name,
            ssv=ssv,
            steering_method=STEERING_METHOD,
            scorer=scorer,
            important_dims=important_dims,
        )
    elif DIST_CTX.is_main:
        print("Skipping final generation because --skip-generation is enabled.")

    save_tokenlevel_training_summary(
        losses=losses,
        important_dims=important_dims,
        training_time=training_time,
        scorer=scorer,
    )
    save_psr_training_summary(
        losses=losses,
        training_time=training_time,
        scorer=scorer,
    )

    if DIST_CTX.is_main:
        torch.save(
            {
                "ssv": ssv,
                "unnormalized_ssv": unnormalized_ssv,
                "initial_ssv": initial_ssv,
                "losses": losses,
                "important_dims": important_dims,
                "training_time": str(training_time),
                "dataset_type": DATASET_TYPE,
                "experiment_tag": EXPERIMENT_TAG,
                "source_class": source_name,
                "target_class": target_name,
                "model_name": MODEL_NAME,
                "target_layer": TARGET_LAYER,
                "sae_release": SAE_RELEASE,
                "sae_id": SAE_ID,
                "pipeline_mode": PIPELINE_MODE,
                "top_k_dims": int(top_k_dims),
                "coarse_top_k": int(COARSE_TOP_K),
                "d_steer": int(len(important_dims)),
                "selection_source": "paper_aligned_f_stat_probe_separability",
                "legacy_use_l1": LEGACY_USE_L1,
                "legacy_l1_lambda": LEGACY_L1_LAMBDA,
                "stage1_num_probes": int(STAGE1_NUM_PROBES),
                "stage1_subset_fraction": float(STAGE1_SUBSET_FRACTION),
                "stage1_seed": int(STAGE1_SEED),
                "stage1_selection_method": "f_statistic_topk_then_multi_probe_then_separability",
                "stage1_aggregation_method": "mean_abs_probe_vector",
                "stage1_latent_standardization": "zscore_after_f_stat_topk",
                "stage1_direction_source": "positive_class_weight",
                "dsteer_selection_method": "best_fraction_smallest_d",
                "dsteer_selection_eps": float(DSTEER_SELECTION_EPS),
                "dsteer_selection_fraction": float(DSTEER_SELECTION_FRACTION),
                "best_separation": best_separation,
                "stage1_probe_epochs": STAGE1_PROBE_EPOCHS,
                "stage2_optimizer": "manual_sgd" if STEERING_METHOD == "baseline" else "AdamW",
                "stage2_lr": STAGE2_LR,
                "stage2_batch_size": (
                    TOKENLEVEL_BATCH_SIZE if STEERING_METHOD == "psr" else STAGE2_BATCH_SIZE
                ),
                "stage2_max_iter": STAGE2_MAX_ITER,
                "steer_scales": STEER_SCALES,
                "skip_generation": bool(SKIP_GENERATION),
                "generation_test_samples": int(GENERATION_TEST_SAMPLES),
                "generation_temperature": float(GENERATION_TEMPERATURE),
                "generation_top_p": float(GENERATION_TOP_P),
                "min_new_tokens": int(MIN_NEW_TOKENS),
                "generation_output_file": GENERATION_OUTPUT_FILE,
                "generated_sample_count": int(len(source_test_texts)),
                "available_source_test_count": int(len(all_source_test_texts)),
                "selected_indices_count": int(len(selected_indices)),
                "selected_dim_count": int(len(important_dims)),
                "stage1_train_acc": float(stage1_train_acc),
                "stage1_train_f1": float(stage1_train_f1),
                "steering_method": STEERING_METHOD,
                "tokenlevel_batch_size": TOKENLEVEL_BATCH_SIZE if STEERING_METHOD == "tokenlevel" else None,
                "tokenlevel_max_train_steps": TOKENLEVEL_MAX_TRAIN_STEPS if STEERING_METHOD == "tokenlevel" else None,
                "scorer_hidden_dim": TOKENLEVEL_SCORER_HIDDEN_DIM if STEERING_METHOD == "tokenlevel" else None,
                "scorer_dropout": TOKENLEVEL_SCORER_DROPOUT if STEERING_METHOD == "tokenlevel" else None,
                "scorer_state_dict": (
                    scorer.state_dict() if STEERING_METHOD == "tokenlevel" and scorer is not None else None
                ),
                "psr_direction": ssv if STEERING_METHOD == "psr" else None,
                "psr_state_dict": scorer.state_dict() if STEERING_METHOD == "psr" and scorer is not None else None,
                "psr_hidden_dim": int(len(ssv)) if STEERING_METHOD == "psr" else None,
                "psr_loss_history": losses if STEERING_METHOD == "psr" else None,
                "psr_lambda_direction_l2": PSR_LAMBDA_DIRECTION_L2 if STEERING_METHOD == "psr" else None,
                "psr_lambda_scorer_l2": PSR_LAMBDA_SCORER_L2 if STEERING_METHOD == "psr" else None,
                "psr_lambda_coeff_coverage": PSR_LAMBDA_COEFF_COVERAGE if STEERING_METHOD == "psr" else None,
            },
            os.path.join(OUTPUT_DIR, f"{DATASET_TYPE}_ssv_results.pt"),
        )

    trainer.cleanup()
    del classifiers, primary_classifier, extractor, trainer, model, sae
    gc.collect()
    clear_memory()


EXPERIMENT_TAG = sanitize_experiment_tag(EXPERIMENT_TAG)
STEERING_METHOD = resolve_steering_method(PIPELINE_MODE)
IS_TOKENLEVEL_STAGE3 = PIPELINE_MODE == "paper_tokenlevel_stage3"
OUTPUT_DIR = os.path.join("runs", EXPERIMENT_TAG, "probe_results")
LATENT_CACHE_DIR = os.path.join(OUTPUT_DIR, "latent_cache")


def main():
    np.random.seed(RANDOM_SEED)
    torch.manual_seed(RANDOM_SEED)

    print(
        f"Rank {DIST_CTX.rank}/{DIST_CTX.world_size} using physical GPUs "
        f"{','.join(REQUESTED_GPUS)} via logical device {DEVICE}."
    )
    print(f"Experiment tag: {EXPERIMENT_TAG}")
    print(f"Output directory: {OUTPUT_DIR}")
    print(f"Pipeline mode: {PIPELINE_MODE}")
    print(f"Steering method: {STEERING_METHOD}")
    print(f"Reuse SSV mode: {REUSE_SSV}")
    print(f"Skip generation: {SKIP_GENERATION}")
    print(f"Coarse top-k dims: {COARSE_TOP_K}")
    if STEERING_METHOD in {"tokenlevel", "psr"} and DIST_CTX.is_distributed and not REUSE_SSV:
        raise RuntimeError(
            "Token-level and PSR training are not supported with multi-GPU yet. "
            "Use --gpu <id> for paper_tokenlevel/paper_tokenlevel_stage3/paper_psr_ll, "
            "or use paper_baseline with --gpus."
        )
    if REUSE_SSV and SKIP_GENERATION:
        raise RuntimeError(
            "--reuse-ssv only regenerates outputs from a checkpoint; it cannot be "
            "combined with --skip-generation."
        )
    if DIST_CTX.is_main:
        os.makedirs(OUTPUT_DIR, exist_ok=True)
    DIST_CTX.barrier()

    print(f"Loading dataset: {DATASET_TYPE}...")
    (
        train_dataset,
        test_dataset,
        source_train_full,
        target_train_full,
        source_name,
        target_name,
    ) = load_task_datasets(DATASET_TYPE)
    print(f"Train: {len(train_dataset)}, Test: {len(test_dataset)}")
    print(f"Source ({source_name}): {len(source_train_full)}, Target ({target_name}): {len(target_train_full)}")

    if REUSE_SSV:
        rerun_generation_from_checkpoint(test_dataset, source_name)
        if DIST_CTX.is_main:
            print(f"\nAll regenerated outputs saved under {OUTPUT_DIR}/")
            print("REUSE SSV GENERATION COMPLETE!")
        return

    if IS_TOKENLEVEL_STAGE3:
        run_tokenlevel_stage3(
            source_train_full=source_train_full,
            target_train_full=target_train_full,
            test_dataset=test_dataset,
            source_name=source_name,
            target_name=target_name,
        )
        if DIST_CTX.is_main:
            print(f"\nAll Stage3 results saved to {OUTPUT_DIR}/")
            print("TOKEN-LEVEL STAGE3 PIPELINE COMPLETE!")
        return

    save_json(
        os.path.join(OUTPUT_DIR, "paper_selection_summary.json"),
        {
            "top_k_dims": int(TOP_K_DIMS),
            "coarse_top_k": int(COARSE_TOP_K),
            "selection_source": "paper_aligned_f_stat_probe_separability",
            **get_runtime_metadata(),
        },
    )

    print("\n========== STAGE 1 CACHE PREP ==========")
    model, sae = load_model_and_sae()
    extractor = LinearConceptExtractor(
        sae=sae,
        language_model=model,
        target_layer=TARGET_LAYER,
        device=DEVICE,
        use_l1=LEGACY_USE_L1,
        lambda_l1=LEGACY_L1_LAMBDA,
    )

    train_latents, train_labels = load_or_precompute_latents(
        extractor,
        train_dataset,
        LATENT_CACHE_DIR,
        "train_full",
    )

    del extractor, model, sae
    gc.collect()
    clear_memory()

    refit_final_model(
        top_k_dims=TOP_K_DIMS,
        train_latents=train_latents,
        train_labels=train_labels,
        source_train_full=source_train_full,
        target_train_full=target_train_full,
        test_dataset=test_dataset,
        source_name=source_name,
        target_name=target_name,
    )

    if DIST_CTX.is_main:
        print(f"\nAll results saved to {OUTPUT_DIR}/")
        print("PIPELINE COMPLETE!")


if __name__ == "__main__":
    try:
        main()
    finally:
        DIST_CTX.destroy()
