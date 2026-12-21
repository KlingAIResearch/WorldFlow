from pathlib import Path

import torch
from safetensors import safe_open
from torch import Tensor
from torch.utils.data import Dataset

from worldflow.core.layout import GRID, STATE_DIM, TEXT_SHAPE, VIDEO_DIM

SAMPLE_COUNT = ".sample_count"
LATENTS_READY = ".latents_ready"


def has_latent(path: Path) -> bool:
    with safe_open(path, framework="pt") as file:
        return "latent" in file.keys()


class VideoDataset(Dataset):
    def __init__(self, directory: Path, stage: int):
        self.files = sorted(directory.glob("*.safetensors"))
        count = directory / SAMPLE_COUNT
        if count.is_file() and count.read_text().strip() != str(len(self.files)):
            raise ValueError(f"Incomplete cache in {directory}. Rerun worldflow-prepare before fine-tuning.")
        if not self.files:
            raise ValueError(f"No samples found in {directory}. Run worldflow-prepare first.")
        self.shapes = {"context": TEXT_SHAPE, "state": (STATE_DIM, *GRID)}
        if stage == 2:
            if not (directory / LATENTS_READY).is_file() and not all(has_latent(p) for p in self.files):
                raise ValueError("Missing VAE latents. Run worldflow-prepare with --stage 2 on this cache.")
            self.shapes["latent"] = (VIDEO_DIM, *GRID)

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, index: int) -> dict[str, Tensor]:
        path = self.files[index]
        sample = {}
        with safe_open(path, framework="pt", device="cpu") as file:
            missing = self.shapes.keys() - file.keys()
            if missing:
                raise ValueError(f"Missing {sorted(missing)} in {path}. Rerun worldflow-prepare.")
            for key, shape in self.shapes.items():
                tensor = file.get_tensor(key)
                if tensor.shape != shape or tensor.dtype != torch.bfloat16:
                    raise ValueError(f"Expected BF16 {key} of shape {shape} in {path}")
                sample[key] = tensor
        return sample
