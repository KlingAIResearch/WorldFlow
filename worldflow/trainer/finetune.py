"""Fine-tune a WorldFlow state generator or RGB renderer."""

import argparse
import os
from collections.abc import Iterator
from itertools import count
from pathlib import Path

import torch
import torch.distributed as dist
from ltx_core.model.transformer.transformer_args import TransformerArgs
from torch import Tensor, nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
from torch.distributed.tensor import DTensor
from torch.utils.data import DataLoader, DistributedSampler

from worldflow.core import cuda_device
from worldflow.core.transformer import WorldFlowTransformer
from worldflow.core.weights import BASE_MODEL, load_transformer, save_weights, trainable

from .dataset import VideoDataset
from .objective import flow_loss

# FSDP needs to see the tensors inside each block's output to reshard during backward.
torch.export.register_dataclass(TransformerArgs)

DEFAULT_BATCH_SIZE = {1: 32, 2: 8}
SEED = 42


def setup_model(model: WorldFlowTransformer, device: torch.device, world_size: int) -> None:
    model.train()
    model.set_gradient_checkpointing(True)
    policy = MixedPrecisionPolicy(
        param_dtype=torch.bfloat16, reduce_dtype=torch.float32, cast_forward_inputs=False
    )
    mesh = init_device_mesh(device.type, (world_size,)) if world_size > 1 else None
    # Shard each block before moving the next one to the accelerator.
    modules = [*model.transformer_blocks, model] if mesh is not None else [model]
    for module in modules:
        for p in module.parameters():
            if not isinstance(p, DTensor):
                dtype = torch.float32 if p.requires_grad else torch.bfloat16
                p.data = p.data.to(device=device, dtype=dtype)
        if mesh is not None:
            fully_shard(module, mesh=mesh, mp_policy=policy)


def accumulation_steps(stage: int, batch_size: int | None, micro_batch_size: int, world_size: int) -> int:
    if stage not in DEFAULT_BATCH_SIZE:
        raise ValueError("Expected stage 1 or 2")
    if batch_size is None:
        batch_size = DEFAULT_BATCH_SIZE[stage]
    if batch_size < 1 or micro_batch_size < 1:
        raise ValueError("--batch-size and --micro-batch-size must be positive")
    per_pass = world_size * micro_batch_size
    if batch_size % per_pass:
        raise ValueError(
            f"--batch-size {batch_size} must be a multiple of {per_pass} "
            f"({world_size} processes × --micro-batch-size {micro_batch_size})"
        )
    return batch_size // per_pass


def batches(
    dataset: VideoDataset, rank: int, world_size: int, device: torch.device, micro_batch_size: int
) -> Iterator[dict[str, Tensor]]:
    sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank, seed=SEED)

    # Carry the last partial batch into the next epoch so every update uses the requested clip count.
    def indices() -> Iterator[int]:
        for epoch in count():
            sampler.set_epoch(epoch)
            yield from sampler

    loader = DataLoader(
        dataset, sampler=indices(), batch_size=micro_batch_size, pin_memory=device.type == "cuda"
    )
    for batch in loader:
        yield {k: v.to(device, non_blocking=True) for k, v in batch.items()}


def finetune(
    *,
    stage: int,
    weights: Path,
    data: Path,
    output: Path,
    init: Path,
    steps: int,
    save_every: int,
    device: torch.device,
    batch_size: int | None = None,
    micro_batch_size: int = 1,
) -> None:
    if init is None:
        raise ValueError("Pass the WorldFlow checkpoint with --init")
    if steps < 1 or save_every < 1:
        raise ValueError("--steps and --save-every must be positive")
    rank = dist.get_rank() if dist.is_initialized() else 0
    world_size = dist.get_world_size() if dist.is_initialized() else 1
    accumulation = accumulation_steps(stage, batch_size, micro_batch_size, world_size)
    if output.resolve() == data.resolve():
        raise ValueError("Save checkpoints outside the training cache")
    checkpoint = output / ("stage1.safetensors" if stage == 1 else "rgb.safetensors")
    if checkpoint.resolve() == init.resolve() or (
        output.resolve() == weights.resolve() and checkpoint.exists()
    ):
        raise ValueError("Choose a different output directory to preserve the input checkpoint")
    stream = batches(VideoDataset(data, stage), rank, world_size, device, micro_batch_size)
    model = load_transformer(stage, weights / BASE_MODEL, init)
    setup_model(model, device, world_size)
    params = trainable(model)
    optimizer = torch.optim.AdamW(params.values(), lr=1e-5, weight_decay=0.01, foreach=False)
    torch.manual_seed(SEED + rank)
    for step in range(1, steps + 1):
        optimizer.zero_grad(set_to_none=True)
        loss = torch.zeros((), device=device)
        for _ in range(accumulation):
            batch = next(stream)
            with torch.autocast(device.type, dtype=torch.bfloat16):
                micro_loss = flow_loss(model, batch) / accumulation
            micro_loss.backward()
            loss += micro_loss.detach()
        nn.utils.clip_grad_norm_(params.values(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        if world_size > 1:
            dist.all_reduce(loss)
            loss /= world_size
        if rank == 0:
            print(f"Step {step}/{steps}  loss {loss.item():.6f}", flush=True)
        if step % save_every == 0 or step == steps:
            save_weights(checkpoint, params)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, type=int, choices=(1, 2))
    parser.add_argument(
        "--weights", type=Path, default=Path("checkpoints"), help="Model directory (checkpoints/)"
    )
    parser.add_argument("--data", required=True, type=Path, help="Directory produced by worldflow-prepare")
    parser.add_argument("--output", required=True, type=Path, help="Directory for the fine-tuned checkpoint")
    parser.add_argument("--init", required=True, type=Path, help="WorldFlow checkpoint for this stage")
    parser.add_argument("--steps", required=True, type=int, help="Number of optimizer updates")
    parser.add_argument(
        "--batch-size",
        type=int,
        help="Total clips per optimizer update (default: 32 for Stage 1, 8 for Stage 2)",
    )
    parser.add_argument(
        "--micro-batch-size", type=int, default=1, help="Clips per GPU per forward pass (default: 1)"
    )
    parser.add_argument("--save-every", type=int, default=1000, help="Steps between saves (default: 1000)")
    args = parser.parse_args()
    try:
        device = cuda_device(int(os.environ.get("LOCAL_RANK", "0")))
        if int(os.environ.get("WORLD_SIZE", "1")) > 1:
            dist.init_process_group("nccl")
        finetune(**vars(args), device=device)
    except (FileNotFoundError, ValueError) as exc:
        parser.error(str(exc))
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
