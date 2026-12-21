import json
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import BinaryIO

import torch
import torch.distributed as dist
from safetensors import safe_open
from torch import Tensor
from torch.distributed.tensor import DTensor

from .transformer import WorldFlowTransformer

BASE_MODEL = "ltx-2.3-22b-dev.safetensors"
GEMMA = "gemma-3-12b"
VJEPA = "vjepa2_1_vitG_384.pt"


def gemma_shards(directory: Path) -> list[Path]:
    index = directory / "model.safetensors.index.json"
    if not index.is_file():
        shards = sorted(directory.glob("model-*-of-*.safetensors"))
        if not shards:
            return [directory / "model.safetensors"]
        count = shards[0].stem.rsplit("-of-", 1)[-1]
        if not count.isdigit() or int(count) != len(shards):
            raise ValueError(f"Incomplete Gemma shards in {directory}")
        return shards
    try:
        names = set(json.loads(index.read_text(encoding="utf-8"))["weight_map"].values())
        if not names or any(Path(name).name != name or not name.endswith(".safetensors") for name in names):
            raise ValueError
    except (AttributeError, KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Invalid Gemma shard index in {index}") from exc
    return [directory / name for name in sorted(names)]


def require_files(*paths: Path, text_weights: Path | None = None) -> None:
    """Report missing inputs together before loading any models."""
    files = list(paths)
    missing = []
    if text_weights is not None:
        files.append(text_weights / BASE_MODEL)
        gemma = text_weights / GEMMA
        if gemma.is_dir():
            files.extend(gemma_shards(gemma))
            files.append(gemma / "tokenizer.json")
            if not (gemma / "tokenizer_config.json").is_file():
                files.append(gemma / "config.json")
        else:
            missing.append(gemma)
    missing.extend(path for path in files if not path.is_file())
    if missing:
        raise FileNotFoundError("Missing inputs:\n  " + "\n  ".join(map(str, missing)))


def trainable(model: WorldFlowTransformer) -> dict[str, Tensor]:
    return {key: p for key, p in model.named_parameters() if p.requires_grad}


def read_weights(path: Path, spec: Mapping[str, Tensor], prefix: str = "") -> dict[str, Tensor]:
    with safe_open(path, framework="pt", device="cpu") as file:
        names = set(file.keys())
        for key, param in spec.items():
            name = prefix + key
            if name not in names:
                raise ValueError(f"Missing {name} in {path.name}")
            view = file.get_slice(name)
            if view.get_shape() != list(param.shape) or view.get_dtype() not in ("BF16", "F32"):
                raise ValueError(f"Incompatible {name} in {path.name}, expected shape {tuple(param.shape)}")
        return {key: file.get_tensor(prefix + key) for key in spec}


def load_transformer(stage: int, base: Path, checkpoint: Path) -> WorldFlowTransformer:
    """Load a WorldFlow checkpoint and fill the renderer's frozen layers from LTX-2.3."""
    if checkpoint is None:
        raise ValueError("A WorldFlow checkpoint is required")
    required = (checkpoint, base) if stage == 2 else (checkpoint,)
    require_files(*required)
    with torch.device("meta"):
        model = WorldFlowTransformer(stage)
    weights = read_weights(checkpoint, trainable(model))
    if stage == 2:
        frozen = {k: p for k, p in model.state_dict().items() if k not in weights}
        weights.update(read_weights(base, frozen, "model.diffusion_model."))
    model.load_state_dict(weights, assign=True)
    return model


def _bf16_header(params: Mapping[str, Tensor]) -> bytes:
    offset = 0
    header = {}
    for name, tensor in params.items():
        end = offset + tensor.numel() * 2
        header[name] = {"dtype": "BF16", "shape": list(tensor.shape), "data_offsets": [offset, end]}
        offset = end
    encoded = json.dumps(header, separators=(",", ":")).encode()
    encoded += b" " * (-len(encoded) % 8)
    return len(encoded).to_bytes(8, "little") + encoded


@contextmanager
def _checkpoint_writer(path: Path) -> Iterator[BinaryIO | None]:
    if dist.is_initialized() and dist.get_rank() != 0:
        yield None
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as folder:
        temporary = Path(folder) / path.name
        with temporary.open("wb") as file:
            yield file
        temporary.replace(path)


@torch.no_grad()
def save_weights(path: Path, params: Mapping[str, Tensor]) -> None:
    """Gather one BF16 tensor at a time on all ranks and write it on rank zero."""
    with _checkpoint_writer(path) as file:
        if file is not None:
            file.write(_bf16_header(params))
        for param in params.values():
            tensor = param.detach().bfloat16()
            if isinstance(tensor, DTensor):
                tensor = tensor.full_tensor()
            if file is not None:
                file.write(tensor.cpu().contiguous().view(torch.uint8).numpy())
