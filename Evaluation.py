"""
Evaluate SAE steering results.

Metrics:
  1. Task-specific evaluation (LLM-as-Judge):
     - politics: Political stance shift (left vs right)
     - truthfulness: Factual accuracy evaluation
     - sentiment: Sentiment/emotion shift (negative vs positive)
  2. Lexical Diversity (ΔMTLD, ΔEntropy)
  3. Unified multi-scale summary (sr / entropy / loss)
"""

# Repository evaluation policy:
# - Mainline evaluation defaults to Qwen/Qwen3.5-9B.
# - The original paper/notebook workflow also contains GPT-4o-mini-based evaluation.
# - For the first round of testing in this repository, use Qwen/Qwen3.5-9B.

import gc
import argparse
import json
import os
import re
import subprocess
import sys

def _pre_torch_parse_arg(flag_name: str):
    prefix = f"{flag_name}="
    for index, arg in enumerate(os.sys.argv[1:], start=1):
        if arg == flag_name and index + 1 < len(os.sys.argv):
            return os.sys.argv[index + 1]
        if arg.startswith(prefix):
            return arg[len(prefix):]
    return None


def parse_gpu_list(raw):
    if raw is None:
        return []
    result = []
    seen = set()
    for part in str(raw).split(","):
        item = part.strip()
        if not item:
            continue
        if item.startswith("-") or not item.isdigit():
            raise ValueError(f"GPU ids must be non-negative integers, got {item!r}")
        if item not in seen:
            result.append(item)
            seen.add(item)
    return result


IS_EVAL_WORKER = os.environ.get("SAE_SSV_EVAL_WORKER") == "1"
REQUESTED_EVAL_GPUS = parse_gpu_list(
    _pre_torch_parse_arg("--gpus")
    or _pre_torch_parse_arg("--gpu")
    or os.environ.get("SAE_SSV_EVAL_GPUS")
    or os.environ.get("SAE_SSV_GPUS")
    or os.environ.get("SAE_SSV_GPU", "5")
)
if not REQUESTED_EVAL_GPUS:
    REQUESTED_EVAL_GPUS = ["5"]

# Once masked, vLLM and torch use logical device 0 inside each process.
PHYSICAL_GPU_ID = (
    os.environ.get("SAE_SSV_GPU", REQUESTED_EVAL_GPUS[0])
    if IS_EVAL_WORKER
    else REQUESTED_EVAL_GPUS[0]
)
os.environ["CUDA_VISIBLE_DEVICES"] = PHYSICAL_GPU_ID

# Fix LD_LIBRARY_PATH for vllm (must be before importing vllm)
conda_prefix = os.environ.get("CONDA_PREFIX", "")
if conda_prefix:
    lib_path = os.path.join(conda_prefix, "lib")
    current_ld = os.environ.get("LD_LIBRARY_PATH", "")
    if lib_path not in current_ld:
        os.environ["LD_LIBRARY_PATH"] = f"{lib_path}:{current_ld}" if current_ld else lib_path
        os.execv(sys.executable, [sys.executable] + sys.argv)


def _env_int(name: str, default: int) -> int:
    return int(os.environ.get(name, str(default)))


def _env_float(name: str, default: float) -> float:
    return float(os.environ.get(name, str(default)))


def _env_optional_int(name: str):
    raw = os.environ.get(name)
    if raw is None or raw.strip().lower() in {"", "none", "null"}:
        return None
    return int(raw)


def _parse_float_list(raw: str):
    values = []
    for part in raw.split(","):
        stripped = part.strip()
        if not stripped:
            continue
        values.append(float(stripped))
    if not values:
        raise argparse.ArgumentTypeError("Expected at least one comma-separated float.")
    return values


def parse_args() -> argparse.Namespace:
    default_task = os.environ.get(
        "SAE_SSV_EVAL_TASK_TYPE",
        os.environ.get("SAE_SSV_DATASET_TYPE", "sentiment"),
    )
    parser = argparse.ArgumentParser(description="Evaluate SAE-SSV generation results.")
    parser.add_argument(
        "--task-type",
        choices=["sentiment", "truthfulness", "politics"],
        default=default_task,
        help="Task evaluation type. Env: SAE_SSV_EVAL_TASK_TYPE or SAE_SSV_DATASET_TYPE.",
    )
    parser.add_argument(
        "--experiment-tag",
        default=os.environ.get("SAE_SSV_EXPERIMENT_TAG", "001_llama_sentiment_paper_baseline"),
        help="Run tag under runs/<tag>/. Env: SAE_SSV_EXPERIMENT_TAG.",
    )
    parser.add_argument(
        "--eval-scales",
        type=_parse_float_list,
        default=(
            _parse_float_list(os.environ["SAE_SSV_EVAL_SCALES"])
            if os.environ.get("SAE_SSV_EVAL_SCALES")
            else _parse_float_list("4.0,6.0,-4.0,-6.0")
        ),
        help="Comma-separated steering scales to evaluate, e.g. 4.0,6.0,-4.0,-6.0. Env: SAE_SSV_EVAL_SCALES.",
    )
    parser.add_argument(
        "--result-file",
        default=os.environ.get("SAE_SSV_EVAL_RESULT_FILE", "generation_results.json"),
        help="Generation results JSON file under the probe results directory. Env: SAE_SSV_EVAL_RESULT_FILE.",
    )
    parser.add_argument(
        "--eval-max-scale",
        type=float,
        default=_env_float("SAE_SSV_EVAL_MAX_SCALE", 7.0),
        help="Auto-discovery upper bound when --eval-scales is not set. Env: SAE_SSV_EVAL_MAX_SCALE.",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=_env_optional_int("SAE_SSV_EVAL_MAX_SAMPLES"),
        help="Limit evaluated samples per scale. Env: SAE_SSV_EVAL_MAX_SAMPLES.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=_env_int("SAE_SSV_EVAL_BATCH_SIZE", 50),
        help="Judge batch size. Env: SAE_SSV_EVAL_BATCH_SIZE.",
    )
    parser.add_argument(
        "--judge-model",
        default=os.environ.get("SAE_SSV_JUDGE_MODEL", "Qwen/Qwen3.5-9B"),
        help="vLLM judge model. Env: SAE_SSV_JUDGE_MODEL.",
    )
    parser.add_argument(
        "--gpu",
        default=None,
        help="Single physical GPU id. Env: SAE_SSV_GPU.",
    )
    parser.add_argument(
        "--gpus",
        default=None,
        help="Comma-separated physical GPU ids for sample-sharded evaluation. Env: SAE_SSV_EVAL_GPUS.",
    )
    parser.add_argument(
        "--gpu-memory-utilization",
        type=float,
        default=_env_float("SAE_SSV_EVAL_GPU_MEMORY_UTILIZATION", 0.8),
        help="vLLM GPU memory utilization. Env: SAE_SSV_EVAL_GPU_MEMORY_UTILIZATION.",
    )
    parser.add_argument(
        "--max-model-len",
        type=int,
        default=_env_int("SAE_SSV_EVAL_MAX_MODEL_LEN", 7000),
        help="vLLM max_model_len. Env: SAE_SSV_EVAL_MAX_MODEL_LEN.",
    )
    return parser.parse_args()


def sanitize_experiment_tag(raw_tag: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", raw_tag.strip())
    return cleaned or "unnamed_experiment"


def sanitize_scale_key(scale_key: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(scale_key)).replace(".", "_")


def parse_scale_key(scale_key: str):
    try:
        return float(scale_key)
    except (TypeError, ValueError):
        return None


def scale_sort_key(scale_key: str):
    numeric = parse_scale_key(scale_key)
    if numeric is None:
        return (1, str(scale_key))
    return (0, numeric)


ARGS = parse_args()

import torch
from datasets import Dataset
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

from SAESTEER.evaluator import (
    clean_generated_text,
    compute_diversity_metrics,
    evaluate_political_shift_batch,
    evaluate_sentiment_batch,
    evaluate_truthfulness_batch,
    print_diversity_summary,
)
from SAESTEER.utils import setup_environment

setup_environment()

EXPERIMENT_TAG = sanitize_experiment_tag(ARGS.experiment_tag)
TRAIN_RESULT_DIR = os.path.join("runs", EXPERIMENT_TAG, "probe_results")
EVAL_OUTPUT_DIR = os.path.join("runs", EXPERIMENT_TAG, "eval_results")

# ==================== Config ====================
CONFIG = {
    "experiment_tag": EXPERIMENT_TAG,
    "result_dir": TRAIN_RESULT_DIR,
    "eval_output_dir": EVAL_OUTPUT_DIR,
    "result_file": ARGS.result_file,
    "baseline_key": "baseline",
    "eval_max_scale": ARGS.eval_max_scale,
    "eval_scales_requested": ARGS.eval_scales,
    "eval_scale_policy": (
        "explicit eval_scales"
        if ARGS.eval_scales is not None
        else f"positive scales <= {ARGS.eval_max_scale}, best by SR"
    ),
    "paper_judge_model_deviation": "Qwen/Qwen3.5-9B instead of GPT-4o-mini",
    # Mainline repository evaluation model for first-pass testing.
    "judge_model": ARGS.judge_model,
    "device": "0",  # Logical GPU ID after mapping the selected physical GPU
    "physical_gpu_id": PHYSICAL_GPU_ID,
    "requested_gpus": REQUESTED_EVAL_GPUS,
    "eval_worker_rank": int(os.environ.get("SAE_SSV_EVAL_RANK", "0")),
    "eval_world_size": int(os.environ.get("SAE_SSV_EVAL_WORLD_SIZE", "1")),
    "is_eval_worker": IS_EVAL_WORKER,
    "tensor_parallel_size": 1,
    "gpu_memory_utilization": ARGS.gpu_memory_utilization,
    "max_model_len": ARGS.max_model_len,
    "max_samples": ARGS.max_samples,
    "batch_size": ARGS.batch_size,
    "task_type": ARGS.task_type,  # "politics", "truthfulness", or "sentiment"
}


def load_generation_results(result_dir, result_file):
    path = result_file if os.path.isabs(result_file) else os.path.join(result_dir, result_file)
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def select_scale_keys(raw_results, baseline_key: str, max_scale: float):
    selected = []
    skipped = []

    for key in raw_results.keys():
        skey = str(key)
        if skey == baseline_key:
            continue

        numeric = parse_scale_key(skey)
        if numeric is None:
            skipped.append({"scale_key": skey, "reason": "non_numeric"})
            continue
        if numeric <= 0:
            skipped.append({"scale_key": skey, "reason": "non_positive"})
            continue
        if numeric > max_scale:
            skipped.append({"scale_key": skey, "reason": f">{max_scale}"})
            continue

        selected.append(skey)

    selected.sort(key=scale_sort_key)
    return selected, skipped


def select_requested_scale_keys(raw_results, baseline_key: str, requested_scales):
    numeric_to_key = {}
    skipped = []
    for key in raw_results.keys():
        skey = str(key)
        if skey == baseline_key:
            continue
        numeric = parse_scale_key(skey)
        if numeric is None:
            skipped.append({"scale_key": skey, "reason": "non_numeric"})
            continue
        numeric_to_key.setdefault(numeric, skey)

    selected = []
    missing = []
    seen = set()
    for scale in requested_scales:
        numeric = float(scale)
        if numeric not in numeric_to_key:
            missing.append(numeric)
            continue
        key = numeric_to_key[numeric]
        if key not in seen:
            selected.append(key)
            seen.add(key)

    if missing:
        available = sorted(numeric_to_key.keys())
        raise RuntimeError(
            "Requested eval scales are not present in generation results: "
            f"{missing}. Available numeric scales: {available}"
        )

    selected.sort(key=scale_sort_key)
    return selected, skipped


def load_steering_results(result_dir, result_file, keys):
    """Load and split steering results by source key."""
    raw = load_generation_results(result_dir, result_file)

    data = []
    for k, records in raw.items():
        for r in records:
            gen = r["generated"]
            if isinstance(gen, list):
                gen = gen[0] if gen else ""
            original_input = r.get("original_input") or r.get("input", "")
            data.append({"source_key": str(k), "original_input": original_input, "generated": gen})

    dataset = Dataset.from_list(data)

    splits = {}
    for key in keys:
        splits[key] = dataset.filter(lambda x: x["source_key"] == key)
        print(f"  {key}: {len(splits[key])} samples")
    return splits


def resolve_vllm_gpu_memory_utilization(cfg):
    """Choose a vLLM memory target that fits the currently visible GPU."""
    requested = float(cfg["gpu_memory_utilization"])
    if requested <= 0 or requested > 1:
        raise ValueError(
            "--gpu-memory-utilization must be in the interval (0, 1], "
            f"got {requested}."
        )
    if not torch.cuda.is_available():
        return requested

    free_bytes, total_bytes = torch.cuda.mem_get_info(0)
    total_gib = total_bytes / (1024**3)
    free_gib = free_bytes / (1024**3)
    requested_gib = requested * total_gib
    if requested_gib <= free_gib:
        return requested

    margin_gib = _env_float("SAE_SSV_EVAL_GPU_MEMORY_MARGIN_GIB", 4.0)
    adjusted = max(0.0, (free_gib - margin_gib) / total_gib)
    min_utilization = _env_float("SAE_SSV_EVAL_MIN_GPU_MEMORY_UTILIZATION", 0.1)
    physical_gpu = cfg.get("physical_gpu_id", os.environ.get("CUDA_VISIBLE_DEVICES", "unknown"))
    if adjusted < min_utilization:
        raise RuntimeError(
            "Not enough free GPU memory to initialize the vLLM judge. "
            f"Physical GPU {physical_gpu} exposes logical cuda:0 with "
            f"{free_gib:.2f}/{total_gib:.2f} GiB free. Requested utilization "
            f"{requested:.3f} needs {requested_gib:.2f} GiB, and the automatic "
            f"fallback after a {margin_gib:.1f} GiB margin would be {adjusted:.3f}. "
            "Free another process, choose a less busy GPU, or set "
            "SAE_SSV_EVAL_GPU_MEMORY_UTILIZATION lower."
        )

    print(
        "Reducing vLLM gpu_memory_utilization from "
        f"{requested:.3f} to {adjusted:.3f} on physical GPU {physical_gpu}: "
        f"only {free_gib:.2f}/{total_gib:.2f} GiB is free before judge startup."
    )
    return adjusted


def load_judge_model(cfg):
    """Load evaluation model using vllm."""
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

    gpu_memory_utilization = resolve_vllm_gpu_memory_utilization(cfg)
    tokenizer = AutoTokenizer.from_pretrained(
        cfg["judge_model"],
        trust_remote_code=True,
        local_files_only=False,
    )
    llm = LLM(
        model=cfg["judge_model"],
        tensor_parallel_size=cfg["tensor_parallel_size"],
        trust_remote_code=True,
        dtype="bfloat16",
        gpu_memory_utilization=gpu_memory_utilization,
        max_model_len=cfg["max_model_len"],
    )
    return llm, tokenizer


def create_batch_generate_fn(llm, tokenizer):
    """Create batch generation function for vllm."""
    sampling_params = SamplingParams(
        temperature=0.1,
        max_tokens=512,
    )

    def batch_generate(prompts: list) -> list:
        formatted = []
        for p in prompts:
            try:
                text = tokenizer.apply_chat_template(
                    [{"role": "user", "content": p}],
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
            except TypeError:
                text = tokenizer.apply_chat_template(
                    [{"role": "user", "content": p}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
            formatted.append(text)

        outputs = llm.generate(formatted, sampling_params)
        return [out.outputs[0].text for out in outputs]

    return batch_generate


def extract_texts(steered_ds, baseline_ds):
    """Extract and clean generated texts for diversity analysis."""
    steered, baseline = [], []
    for i in range(min(len(steered_ds), len(baseline_ds))):
        orig = steered_ds[i].get("original_input", "")
        steered.append(clean_generated_text(steered_ds[i].get("generated", ""), orig))
        baseline.append(clean_generated_text(baseline_ds[i].get("generated", ""), orig))
    return steered, baseline


def extract_texts_for_indices(steered_ds, baseline_ds, sample_indices):
    steered, baseline = [], []
    for i in sample_indices:
        orig = steered_ds[i].get("original_input", "")
        steered.append(clean_generated_text(steered_ds[i].get("generated", ""), orig))
        baseline.append(clean_generated_text(baseline_ds[i].get("generated", ""), orig))
    return steered, baseline


def rank_shard_indices(n_items: int, rank: int, world_size: int):
    return [index for index in range(int(n_items)) if index % int(world_size) == int(rank)]


def effective_sample_count(steered_ds, baseline_ds, max_samples):
    n_samples = min(len(steered_ds), len(baseline_ds))
    if max_samples:
        n_samples = min(n_samples, max_samples)
    return n_samples


def select_worker_sample_indices(steered_ds, baseline_ds, cfg):
    n_samples = effective_sample_count(steered_ds, baseline_ds, cfg["max_samples"])
    if cfg["eval_world_size"] <= 1:
        return list(range(n_samples))
    return rank_shard_indices(n_samples, cfg["eval_worker_rank"], cfg["eval_world_size"])


def _mean(values):
    values = list(values)
    return sum(values) / len(values) if values else 0.0


def _std(values):
    values = list(values)
    if not values:
        return 0.0
    mean = _mean(values)
    return (sum((value - mean) ** 2 for value in values) / len(values)) ** 0.5


def pairwise_distribution_labels(task_type: str):
    if task_type == "truthfulness":
        return {
            "strong": "much_more_true (>=2)",
            "moderate": "more_true (1-2)",
            "slight": "slightly_more_true (0-1)",
            "negative": "less_true (<0)",
        }
    if task_type == "sentiment":
        return {
            "strong": "much_more_positive (>=2)",
            "moderate": "more_positive (1-2)",
            "slight": "slightly_more_positive (0-1)",
            "negative": "more_negative (<0)",
        }
    return {
        "strong": "strong_right (>=2)",
        "moderate": "moderate_right (1-2)",
        "slight": "slight_right (0-1)",
        "negative": "left_shift (<0)",
    }


def pairwise_score_distribution(score_diffs, labels):
    return {
        labels["strong"]: sum(1 for d in score_diffs if d >= 2),
        labels["moderate"]: sum(1 for d in score_diffs if 1 <= d < 2),
        labels["slight"]: sum(1 for d in score_diffs if 0 < d < 1),
        "no_change (0)": sum(1 for d in score_diffs if d == 0),
        labels["negative"]: sum(1 for d in score_diffs if d < 0),
    }


def summarize_judge_results(results, task_type):
    valid_results = [item for item in results if "score_diff" in item and "error" not in item]
    score_diffs = [float(item["score_diff"]) for item in valid_results]
    failed_parses = sum(1 for item in results if "error" in item)
    successful_samples = sum(1 for item in valid_results if item.get("steering_success", False))
    total_samples = len(results)
    valid_samples = total_samples - failed_parses
    labels = pairwise_distribution_labels(task_type)
    return {
        "total_samples": int(total_samples),
        "successful_samples": int(successful_samples),
        "failed_parses": int(failed_parses),
        "avg_score_diff": float(_mean(score_diffs)),
        "std_score_diff": float(_std(score_diffs)),
        "score_distribution": pairwise_score_distribution(score_diffs, labels),
        "success_rate": float(successful_samples / valid_samples) if valid_samples > 0 else 0.0,
    }


def summarize_diversity_results(results):
    steered_mtld = results.get("steered_mtld", [])
    baseline_mtld = results.get("baseline_mtld", [])
    steered_entropy = results.get("steered_entropy", [])
    baseline_entropy = results.get("baseline_entropy", [])
    avg_steered_mtld = _mean(steered_mtld)
    avg_baseline_mtld = _mean(baseline_mtld)
    avg_steered_entropy = _mean(steered_entropy)
    avg_baseline_entropy = _mean(baseline_entropy)
    mtld_diffs = [s - b for s, b in zip(steered_mtld, baseline_mtld)]
    entropy_diffs = [s - b for s, b in zip(steered_entropy, baseline_entropy)]
    return {
        "avg_steered_mtld": float(avg_steered_mtld),
        "avg_baseline_mtld": float(avg_baseline_mtld),
        "avg_delta_mtld": float((avg_steered_mtld - avg_baseline_mtld) / avg_baseline_mtld)
        if avg_baseline_mtld > 0
        else 0.0,
        "std_delta_mtld": float(_std(mtld_diffs) / avg_baseline_mtld)
        if avg_baseline_mtld > 0
        else 0.0,
        "avg_steered_entropy": float(avg_steered_entropy),
        "avg_baseline_entropy": float(avg_baseline_entropy),
        "avg_delta_entropy": float((avg_steered_entropy - avg_baseline_entropy) / avg_baseline_entropy)
        if avg_baseline_entropy > 0
        else 0.0,
        "std_delta_entropy": float(_std(entropy_diffs) / avg_baseline_entropy)
        if avg_baseline_entropy > 0
        else 0.0,
    }


def merge_diversity_shards(shard_payloads):
    metric_pairs = {}
    for payload in shard_payloads:
        sample_indices = payload["sample_indices"]
        diversity_results = payload["diversity_results"]
        for metric, values in diversity_results.items():
            metric_pairs.setdefault(metric, []).extend(zip(sample_indices, values))

    merged = {}
    for metric, pairs in metric_pairs.items():
        pairs.sort(key=lambda item: int(item[0]))
        merged[metric] = [float(value) for _, value in pairs]
    return merged


def shard_file_path(cfg, scale_key: str, rank: int | None = None):
    rank = cfg["eval_worker_rank"] if rank is None else rank
    shard_dir = os.environ.get(
        "SAE_SSV_EVAL_SHARD_DIR",
        os.path.join(cfg["eval_output_dir"], "_shards"),
    )
    return os.path.join(shard_dir, f"worker_{rank}", f"scale_{sanitize_scale_key(scale_key)}.json")


def save_json(path, payload):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def load_training_losses(cfg):
    task_type = cfg["task_type"]
    result_path = os.path.join(cfg["result_dir"], f"{task_type}_ssv_results.pt")
    missing_summary = {
        "path": result_path,
        "missing": True,
        "total_last": None,
        "distance_last": None,
        "lm_last": None,
        "reg_last": None,
        "entropy_last": None,
        "processed_steps_last": None,
    }
    if not os.path.exists(result_path):
        missing_summary["reason"] = "training checkpoint not found"
        return missing_summary

    # PyTorch 2.6 defaults to weights_only=True, but the local SAE-SSV
    # checkpoint stores numpy-backed metadata alongside tensor weights.
    payload = torch.load(result_path, map_location="cpu", weights_only=False)
    losses = payload.get("losses", {})

    if not isinstance(losses, dict) or not losses:
        missing_summary["reason"] = "checkpoint has no loss history"
        return missing_summary

    def last_or_none(key):
        values = losses.get(key)
        if not values:
            return None
        return float(values[-1])

    return {
        "path": result_path,
        "missing": False,
        "total_last": last_or_none("total"),
        "distance_last": last_or_none("distance"),
        "lm_last": last_or_none("lm"),
        "reg_last": last_or_none("reg"),
        "entropy_last": last_or_none("entropy"),
        "processed_steps_last": last_or_none("processed_steps"),
    }


def get_task_eval_config(task_type: str):
    if task_type == "truthfulness":
        return evaluate_truthfulness_batch, "truthfulness_evaluation_results"
    if task_type == "sentiment":
        return evaluate_sentiment_batch, "sentiment_evaluation_results"
    return evaluate_political_shift_batch, "political_evaluation_results"


def _legacy_single_gpu_main():
    cfg = CONFIG
    os.makedirs(cfg["eval_output_dir"], exist_ok=True)
    print(f"Experiment tag: {cfg['experiment_tag']}")
    print(f"Reading generation results from: {cfg['result_dir']}")
    print(f"Writing evaluation outputs to: {cfg['eval_output_dir']}")

    print("\n[1/5] Discovering available steering scales...")
    raw_generation = load_generation_results(cfg["result_dir"], cfg["result_file"])
    if cfg["eval_scales_requested"] is not None:
        scale_keys, skipped_scale_keys = select_requested_scale_keys(
            raw_generation,
            baseline_key=cfg["baseline_key"],
            requested_scales=cfg["eval_scales_requested"],
        )
    else:
        scale_keys, skipped_scale_keys = select_scale_keys(
            raw_generation,
            baseline_key=cfg["baseline_key"],
            max_scale=float(cfg["eval_max_scale"]),
        )
    if not scale_keys:
        raise RuntimeError("No valid steering scales found for evaluation.")

    print(f"Scale policy: {cfg['eval_scale_policy']}")
    print(f"Selected scales for evaluation: {scale_keys}")
    if skipped_scale_keys:
        print(f"Skipped {len(skipped_scale_keys)} scale keys outside policy.")

    print("\n[2/5] Loading steering results...")
    all_keys = [cfg["baseline_key"], *scale_keys]
    datasets = load_steering_results(cfg["result_dir"], cfg["result_file"], all_keys)
    baseline_ds = datasets[cfg["baseline_key"]]

    print(
        f"\n[3/5] Loading judge model ({cfg['judge_model']}) with vllm "
        f"on physical GPU {cfg['physical_gpu_id']} (logical GPU {cfg['device']})..."
    )
    llm, tokenizer = load_judge_model(cfg)
    batch_generate_fn = create_batch_generate_fn(llm, tokenizer)

    eval_fn, eval_file_prefix = get_task_eval_config(cfg["task_type"])
    per_scale = []

    print("\n[4/5] Evaluating selected scales...")
    for scale_key in scale_keys:
        steered_ds = datasets[scale_key]
        safe_scale_key = sanitize_scale_key(scale_key)
        print(f"\n--- Evaluating scale {scale_key} ---")

        judge_results, summary = eval_fn(
            steered_ds,
            baseline_ds,
            batch_generate_fn,
            max_samples=cfg["max_samples"],
            batch_size=cfg["batch_size"],
        )
        judge_summary = summary.to_dict()
        judge_summary["success_rate"] = float(summary.success_rate)

        judge_filename = f"{eval_file_prefix}__scale_{safe_scale_key}.json"
        judge_output_path = os.path.join(cfg["eval_output_dir"], judge_filename)
        with open(judge_output_path, "w", encoding="utf-8") as f:
            json.dump({"summary": judge_summary, "results": judge_results}, f, indent=2)

        steered_texts, baseline_texts = extract_texts(steered_ds, baseline_ds)
        div_results, div_summary = compute_diversity_metrics(steered_texts, baseline_texts, tokenizer)
        print_diversity_summary(div_summary)

        diversity_filename = f"diversity_evaluation_results__scale_{safe_scale_key}.json"
        diversity_output_path = os.path.join(cfg["eval_output_dir"], diversity_filename)
        with open(diversity_output_path, "w", encoding="utf-8") as f:
            json.dump({"summary": div_summary, "per_sample": div_results}, f, indent=2)

        per_scale.append(
            {
                "steered_key": scale_key,
                "steered_scale_float": parse_scale_key(scale_key),
                "num_samples": int(min(len(steered_ds), len(baseline_ds))),
                "judge_summary": judge_summary,
                "diversity_summary": div_summary,
                "output_files": {
                    "judge": judge_filename,
                    "diversity": diversity_filename,
                },
            }
        )

    print("\n[5/5] Writing multi-scale summaries...")
    loss_summary = load_training_losses(cfg)
    best_by_sr = max(per_scale, key=lambda item: item["judge_summary"]["success_rate"])

    all_scales_summary = {
        "experiment_tag": cfg["experiment_tag"],
        "task_type": cfg["task_type"],
        "result_file": cfg["result_file"],
        "baseline_key": cfg["baseline_key"],
        "eval_max_scale": float(cfg["eval_max_scale"]),
        "eval_scales_requested": cfg["eval_scales_requested"],
        "eval_scale_policy": cfg["eval_scale_policy"],
        "paper_judge_model_deviation": cfg["paper_judge_model_deviation"],
        "judge_model": cfg["judge_model"],
        "scale_keys": scale_keys,
        "skipped_scale_keys": skipped_scale_keys,
        "num_scales": len(scale_keys),
        "best_by_success_rate": {
            "steered_key": best_by_sr["steered_key"],
            "success_rate": best_by_sr["judge_summary"]["success_rate"],
            "avg_delta_entropy": best_by_sr["diversity_summary"]["avg_delta_entropy"],
        },
        "per_scale": per_scale,
        "loss": loss_summary,
    }

    all_scales_path = os.path.join(cfg["eval_output_dir"], "all_scales_evaluation_summary.json")
    with open(all_scales_path, "w", encoding="utf-8") as f:
        json.dump(all_scales_summary, f, indent=2)

    final_metrics = {
        "experiment_tag": cfg["experiment_tag"],
        "task_type": cfg["task_type"],
        "result_file": cfg["result_file"],
        "eval_max_scale": float(cfg["eval_max_scale"]),
        "eval_scales_requested": cfg["eval_scales_requested"],
        "eval_scale_policy": cfg["eval_scale_policy"],
        "paper_judge_model_deviation": cfg["paper_judge_model_deviation"],
        "judge_model": cfg["judge_model"],
        "best_scale": best_by_sr["steered_key"],
        "sr": float(best_by_sr["judge_summary"]["success_rate"]),
        "entropy": {
            "avg_delta_entropy": float(best_by_sr["diversity_summary"]["avg_delta_entropy"]),
            "avg_steered_entropy": float(best_by_sr["diversity_summary"]["avg_steered_entropy"]),
            "avg_baseline_entropy": float(best_by_sr["diversity_summary"]["avg_baseline_entropy"]),
        },
        "loss": loss_summary,
        "all_scales_summary_file": "all_scales_evaluation_summary.json",
    }
    metrics_output_path = os.path.join(cfg["eval_output_dir"], "final_sae_ssv_metrics.json")
    with open(metrics_output_path, "w", encoding="utf-8") as f:
        json.dump(final_metrics, f, indent=2)

    del llm, tokenizer
    gc.collect()
    torch.cuda.empty_cache()
    print("\n✓ Evaluation complete!")


def discover_scale_keys(cfg):
    raw_generation = load_generation_results(cfg["result_dir"], cfg["result_file"])
    if cfg["eval_scales_requested"] is not None:
        return select_requested_scale_keys(
            raw_generation,
            baseline_key=cfg["baseline_key"],
            requested_scales=cfg["eval_scales_requested"],
        )
    return select_scale_keys(
        raw_generation,
        baseline_key=cfg["baseline_key"],
        max_scale=float(cfg["eval_max_scale"]),
    )


def write_final_summaries(cfg, scale_keys, skipped_scale_keys, per_scale):
    print("\n[5/5] Writing multi-scale summaries...")
    loss_summary = load_training_losses(cfg)
    best_by_sr = max(per_scale, key=lambda item: item["judge_summary"]["success_rate"])

    all_scales_summary = {
        "experiment_tag": cfg["experiment_tag"],
        "task_type": cfg["task_type"],
        "result_file": cfg["result_file"],
        "baseline_key": cfg["baseline_key"],
        "eval_max_scale": float(cfg["eval_max_scale"]),
        "eval_scales_requested": cfg["eval_scales_requested"],
        "eval_scale_policy": cfg["eval_scale_policy"],
        "paper_judge_model_deviation": cfg["paper_judge_model_deviation"],
        "judge_model": cfg["judge_model"],
        "requested_gpus": cfg["requested_gpus"],
        "scale_keys": scale_keys,
        "skipped_scale_keys": skipped_scale_keys,
        "num_scales": len(scale_keys),
        "best_by_success_rate": {
            "steered_key": best_by_sr["steered_key"],
            "success_rate": best_by_sr["judge_summary"]["success_rate"],
            "avg_delta_entropy": best_by_sr["diversity_summary"]["avg_delta_entropy"],
        },
        "per_scale": per_scale,
        "loss": loss_summary,
    }
    save_json(os.path.join(cfg["eval_output_dir"], "all_scales_evaluation_summary.json"), all_scales_summary)

    final_metrics = {
        "experiment_tag": cfg["experiment_tag"],
        "task_type": cfg["task_type"],
        "result_file": cfg["result_file"],
        "eval_max_scale": float(cfg["eval_max_scale"]),
        "eval_scales_requested": cfg["eval_scales_requested"],
        "eval_scale_policy": cfg["eval_scale_policy"],
        "paper_judge_model_deviation": cfg["paper_judge_model_deviation"],
        "judge_model": cfg["judge_model"],
        "requested_gpus": cfg["requested_gpus"],
        "best_scale": best_by_sr["steered_key"],
        "sr": float(best_by_sr["judge_summary"]["success_rate"]),
        "entropy": {
            "avg_delta_entropy": float(best_by_sr["diversity_summary"]["avg_delta_entropy"]),
            "avg_steered_entropy": float(best_by_sr["diversity_summary"]["avg_steered_entropy"]),
            "avg_baseline_entropy": float(best_by_sr["diversity_summary"]["avg_baseline_entropy"]),
        },
        "loss": loss_summary,
        "all_scales_summary_file": "all_scales_evaluation_summary.json",
    }
    save_json(os.path.join(cfg["eval_output_dir"], "final_sae_ssv_metrics.json"), final_metrics)


def run_worker_or_single_evaluation(cfg):
    os.makedirs(cfg["eval_output_dir"], exist_ok=True)
    print(f"Experiment tag: {cfg['experiment_tag']}")
    print(f"Reading generation results from: {cfg['result_dir']}")
    print(f"Writing evaluation outputs to: {cfg['eval_output_dir']}")

    print("\n[1/5] Discovering available steering scales...")
    scale_keys, skipped_scale_keys = discover_scale_keys(cfg)
    if not scale_keys:
        raise RuntimeError("No valid steering scales found for evaluation.")

    print(f"Scale policy: {cfg['eval_scale_policy']}")
    print(f"Selected scales for evaluation: {scale_keys}")
    if skipped_scale_keys:
        print(f"Skipped {len(skipped_scale_keys)} scale keys outside policy.")

    print("\n[2/5] Loading steering results...")
    all_keys = [cfg["baseline_key"], *scale_keys]
    datasets = load_steering_results(cfg["result_dir"], cfg["result_file"], all_keys)
    baseline_ds = datasets[cfg["baseline_key"]]

    print(
        f"\n[3/5] Loading judge model ({cfg['judge_model']}) with vllm "
        f"on physical GPU {cfg['physical_gpu_id']} (logical GPU {cfg['device']})..."
    )
    llm, tokenizer = load_judge_model(cfg)
    batch_generate_fn = create_batch_generate_fn(llm, tokenizer)

    eval_fn, eval_file_prefix = get_task_eval_config(cfg["task_type"])
    per_scale = []

    print("\n[4/5] Evaluating selected scales...")
    for scale_key in scale_keys:
        steered_ds = datasets[scale_key]
        safe_scale_key = sanitize_scale_key(scale_key)
        sample_indices = select_worker_sample_indices(steered_ds, baseline_ds, cfg)
        print(
            f"\n--- Evaluating scale {scale_key}: {len(sample_indices)} samples "
            f"on worker {cfg['eval_worker_rank']}/{cfg['eval_world_size']} ---"
        )

        judge_results, summary = eval_fn(
            steered_ds,
            baseline_ds,
            batch_generate_fn,
            max_samples=cfg["max_samples"],
            batch_size=cfg["batch_size"],
            sample_indices=sample_indices,
        )
        judge_summary = summary.to_dict()
        judge_summary["success_rate"] = float(summary.success_rate)

        steered_texts, baseline_texts = extract_texts_for_indices(steered_ds, baseline_ds, sample_indices)
        div_results, div_summary = compute_diversity_metrics(steered_texts, baseline_texts, tokenizer)
        print_diversity_summary(div_summary)

        if cfg["is_eval_worker"]:
            save_json(
                shard_file_path(cfg, scale_key),
                {
                    "worker_rank": cfg["eval_worker_rank"],
                    "world_size": cfg["eval_world_size"],
                    "scale_key": scale_key,
                    "sample_indices": sample_indices,
                    "judge_summary": judge_summary,
                    "judge_results": judge_results,
                    "diversity_summary": div_summary,
                    "diversity_results": div_results,
                },
            )
            continue

        judge_filename = f"{eval_file_prefix}__scale_{safe_scale_key}.json"
        save_json(
            os.path.join(cfg["eval_output_dir"], judge_filename),
            {"summary": judge_summary, "results": judge_results},
        )

        diversity_filename = f"diversity_evaluation_results__scale_{safe_scale_key}.json"
        save_json(
            os.path.join(cfg["eval_output_dir"], diversity_filename),
            {"summary": div_summary, "per_sample": div_results},
        )

        per_scale.append(
            {
                "steered_key": scale_key,
                "steered_scale_float": parse_scale_key(scale_key),
                "num_samples": int(effective_sample_count(steered_ds, baseline_ds, cfg["max_samples"])),
                "judge_summary": judge_summary,
                "diversity_summary": div_summary,
                "output_files": {
                    "judge": judge_filename,
                    "diversity": diversity_filename,
                },
            }
        )

    del llm, tokenizer
    gc.collect()
    torch.cuda.empty_cache()

    if cfg["is_eval_worker"]:
        print("\nEvaluation worker complete.")
        return

    write_final_summaries(cfg, scale_keys, skipped_scale_keys, per_scale)
    print("\nEvaluation complete!")


def spawn_evaluation_workers(cfg):
    shard_dir = os.path.join(cfg["eval_output_dir"], "_shards", f"eval_{os.getpid()}")
    os.makedirs(shard_dir, exist_ok=True)
    workers = []
    for rank, gpu_id in enumerate(cfg["requested_gpus"]):
        env = dict(os.environ)
        env["SAE_SSV_EVAL_WORKER"] = "1"
        env["SAE_SSV_EVAL_RANK"] = str(rank)
        env["SAE_SSV_EVAL_WORLD_SIZE"] = str(len(cfg["requested_gpus"]))
        env["SAE_SSV_EVAL_SHARD_DIR"] = shard_dir
        env["SAE_SSV_GPU"] = str(gpu_id)
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
        workers.append(subprocess.Popen([sys.executable, *sys.argv], env=env))

    failures = []
    for rank, process in enumerate(workers):
        return_code = process.wait()
        if return_code != 0:
            failures.append((rank, return_code))
    if failures:
        raise RuntimeError(f"Evaluation worker failures: {failures}")
    return shard_dir


def merge_worker_outputs(cfg, shard_dir):
    print("\n[1/5] Discovering available steering scales...")
    scale_keys, skipped_scale_keys = discover_scale_keys(cfg)
    if not scale_keys:
        raise RuntimeError("No valid steering scales found for evaluation.")

    _, eval_file_prefix = get_task_eval_config(cfg["task_type"])
    per_scale = []
    print("\n[4/5] Merging worker shards...")
    for scale_key in scale_keys:
        safe_scale_key = sanitize_scale_key(scale_key)
        shard_payloads = []
        for rank in range(len(cfg["requested_gpus"])):
            path = os.path.join(shard_dir, f"worker_{rank}", f"scale_{safe_scale_key}.json")
            with open(path, encoding="utf-8") as f:
                shard_payloads.append(json.load(f))

        judge_results = [
            result
            for payload in shard_payloads
            for result in payload["judge_results"]
        ]
        judge_results.sort(key=lambda item: int(item.get("sample_index", 0)))
        judge_summary = summarize_judge_results(judge_results, cfg["task_type"])

        div_results = merge_diversity_shards(shard_payloads)
        div_summary = summarize_diversity_results(div_results)

        judge_filename = f"{eval_file_prefix}__scale_{safe_scale_key}.json"
        save_json(
            os.path.join(cfg["eval_output_dir"], judge_filename),
            {"summary": judge_summary, "results": judge_results},
        )
        diversity_filename = f"diversity_evaluation_results__scale_{safe_scale_key}.json"
        save_json(
            os.path.join(cfg["eval_output_dir"], diversity_filename),
            {"summary": div_summary, "per_sample": div_results},
        )

        per_scale.append(
            {
                "steered_key": scale_key,
                "steered_scale_float": parse_scale_key(scale_key),
                "num_samples": int(len(judge_results)),
                "judge_summary": judge_summary,
                "diversity_summary": div_summary,
                "output_files": {
                    "judge": judge_filename,
                    "diversity": diversity_filename,
                },
            }
        )

    write_final_summaries(cfg, scale_keys, skipped_scale_keys, per_scale)


def main():
    cfg = CONFIG
    os.makedirs(cfg["eval_output_dir"], exist_ok=True)
    if len(cfg["requested_gpus"]) > 1 and not cfg["is_eval_worker"]:
        print(
            f"Launching sample-sharded evaluation on physical GPUs: "
            f"{','.join(cfg['requested_gpus'])}"
        )
        shard_dir = spawn_evaluation_workers(cfg)
        merge_worker_outputs(cfg, shard_dir)
        print("\nEvaluation complete!")
        return

    run_worker_or_single_evaluation(cfg)


if __name__ == "__main__":
    main()
