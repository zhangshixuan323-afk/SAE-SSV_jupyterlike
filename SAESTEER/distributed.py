"""Small helpers for single-process and torchrun-based SAE-SSV execution."""

from __future__ import annotations

import os
import subprocess
import sys
from dataclasses import dataclass
from typing import Any, Iterable, List, Optional, Sequence, TypeVar

try:
    import numpy as np
except ModuleNotFoundError:
    np = None

try:
    import torch
except ModuleNotFoundError:
    torch = None


T = TypeVar("T")


def parse_gpu_list(raw: Optional[str]) -> List[str]:
    """Parse a comma-separated physical GPU list while preserving order."""
    if raw is None:
        return []
    result: List[str] = []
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


def resolve_requested_gpus(*, cli_gpus: Optional[str], cli_gpu: Optional[str]) -> List[str]:
    """Resolve requested physical GPUs from CLI and environment."""
    for raw in (
        cli_gpus,
        cli_gpu,
        os.environ.get("SAE_SSV_GPUS"),
        os.environ.get("SAE_SSV_GPU"),
        "5",
    ):
        parsed = parse_gpu_list(raw)
        if parsed:
            return parsed
    return ["5"]


def in_torchrun() -> bool:
    return all(name in os.environ for name in ("LOCAL_RANK", "RANK", "WORLD_SIZE"))


def should_relaunch_with_torchrun(gpu_ids: Sequence[str]) -> bool:
    return len(gpu_ids) > 1 and not in_torchrun()


def build_torchrun_command(
    *,
    script_path: str,
    nproc_per_node: int,
    argv: Sequence[str],
) -> List[str]:
    return [
        "torchrun",
        "--standalone",
        "--nproc_per_node",
        str(int(nproc_per_node)),
        script_path,
        *list(argv[1:]),
    ]


def build_torchrun_env(gpu_ids: Sequence[str], base_env: Optional[dict[str, str]] = None) -> dict[str, str]:
    env = dict(os.environ if base_env is None else base_env)
    env["CUDA_VISIBLE_DEVICES"] = ",".join(gpu_ids)
    return env


def relaunch_with_torchrun_if_needed(gpu_ids: Sequence[str], script_path: str) -> bool:
    """Relaunch this process through torchrun when multi-GPU was requested."""
    if not should_relaunch_with_torchrun(gpu_ids):
        return False
    command = build_torchrun_command(
        script_path=script_path,
        nproc_per_node=len(gpu_ids),
        argv=sys.argv,
    )
    env = build_torchrun_env(gpu_ids)
    try:
        completed = subprocess.run(command, check=False, env=env)
    except FileNotFoundError as exc:
        pretty = " ".join(command)
        raise RuntimeError(
            "Multi-GPU training requires torchrun, but torchrun was not found. "
            f"Run this command manually after installing PyTorch distributed tools: {pretty}"
        ) from exc
    raise SystemExit(completed.returncode)


def rank_shard(items: Sequence[T], *, rank: int, world_size: int) -> List[T]:
    if world_size <= 0:
        raise ValueError("world_size must be positive")
    if rank < 0 or rank >= world_size:
        raise ValueError("rank must satisfy 0 <= rank < world_size")
    return [item for index, item in enumerate(items) if index % world_size == rank]


def probe_ids_for_rank(*, num_probes: int, rank: int, world_size: int) -> List[int]:
    if num_probes <= 0:
        raise ValueError("num_probes must be positive")
    return rank_shard(list(range(int(num_probes))), rank=rank, world_size=world_size)


def _require_torch():
    if torch is None:
        raise RuntimeError("PyTorch is required for distributed execution")
    return torch


def _require_numpy():
    if np is None:
        raise RuntimeError("NumPy is required for stacking latent records")
    return np


@dataclass
class DistributedContext:
    rank: int
    local_rank: int
    world_size: int
    device: str

    @property
    def is_main(self) -> bool:
        return self.rank == 0

    @property
    def is_distributed(self) -> bool:
        return self.world_size > 1

    @classmethod
    def single_process(cls, device: str = "cuda:0") -> "DistributedContext":
        return cls(rank=0, local_rank=0, world_size=1, device=device)

    @classmethod
    def from_environment(cls, *, default_device: str = "cuda:0") -> "DistributedContext":
        if not in_torchrun():
            return cls.single_process(device=default_device)

        local_rank = int(os.environ["LOCAL_RANK"])
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        if world_size <= 1:
            return cls(rank=rank, local_rank=local_rank, world_size=world_size, device=default_device)

        torch_module = _require_torch()
        cuda_available = torch_module.cuda.is_available()
        device = f"cuda:{local_rank}" if cuda_available else "cpu"
        if cuda_available:
            torch_module.cuda.set_device(local_rank)
        if not torch_module.distributed.is_initialized():
            backend = "nccl" if cuda_available else "gloo"
            torch_module.distributed.init_process_group(backend=backend)
        return cls(rank=rank, local_rank=local_rank, world_size=world_size, device=device)

    def barrier(self) -> None:
        if self.is_distributed:
            torch_module = _require_torch()
            if torch_module.distributed.is_initialized():
                if str(self.device).startswith("cuda:"):
                    torch_module.distributed.barrier(device_ids=[self.local_rank])
                else:
                    torch_module.distributed.barrier()

    def destroy(self) -> None:
        if self.is_distributed:
            torch_module = _require_torch()
            if torch_module.distributed.is_initialized():
                torch_module.distributed.destroy_process_group()

    def all_gather_object(self, obj: Any) -> List[Any]:
        if not self.is_distributed:
            return [obj]
        torch_module = _require_torch()
        gathered = [None for _ in range(self.world_size)]
        torch_module.distributed.all_gather_object(gathered, obj)
        return gathered

    def broadcast_object(self, obj: Any, src: int = 0) -> Any:
        if not self.is_distributed:
            return obj
        torch_module = _require_torch()
        objects = [obj if self.rank == src else None]
        torch_module.distributed.broadcast_object_list(objects, src=src)
        return objects[0]

    def all_reduce_tensor(self, tensor: Any, op: Any = None) -> Any:
        if not self.is_distributed:
            return tensor
        torch_module = _require_torch()
        reduce_op = op if op is not None else torch_module.distributed.ReduceOp.SUM
        torch_module.distributed.all_reduce(tensor, op=reduce_op)
        return tensor


def stack_indexed_latents(records: Iterable[tuple[int, Any, int]]) -> tuple[Any, Any]:
    np_module = _require_numpy()
    ordered = sorted(records, key=lambda item: item[0])
    if not ordered:
        raise ValueError("No latent records were produced")
    latents = np_module.stack([np_module.asarray(latent, dtype=np_module.float32) for _, latent, _ in ordered])
    labels = np_module.asarray([label for _, _, label in ordered], dtype=np_module.int64)
    return latents, labels
