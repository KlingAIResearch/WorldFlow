"""Cache local video-caption pairs for WorldFlow fine-tuning."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from worldflow.core import cuda_device
from worldflow.core.layout import validate_state
from worldflow.core.ltx import TextEncoder, encode_video, load_video_encoder
from worldflow.core.media import read_video
from worldflow.core.vjepa import StateEncoder
from worldflow.core.weights import BASE_MODEL, VJEPA, require_files

from .dataset import LATENTS_READY, SAMPLE_COUNT, has_latent


def read_manifest(manifest: Path, output: Path) -> list[tuple[Path, str, Path]]:
    samples = []
    with manifest.open(encoding="utf-8") as file:
        for index, line in enumerate(file, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                video = manifest.parent / row["video"]
                caption = row["caption"]
                if not isinstance(caption, str) or not caption.strip():
                    raise ValueError("Expected a nonempty caption")
            except (ValueError, KeyError, TypeError) as exc:
                raise ValueError(f"Invalid video or caption on line {index} of {manifest}") from exc
            if not video.is_file():
                raise FileNotFoundError(video)
            stat = video.stat()
            key = json.dumps([str(video.resolve()), stat.st_size, stat.st_mtime_ns, caption])
            digest = hashlib.sha256(key.encode()).hexdigest()[:16]
            samples.append((video, caption, output / f"{index:08d}-{digest}.safetensors"))
    if not samples:
        raise ValueError(f"No samples in {manifest}")
    if set(output.glob("*.safetensors")) - {target for _, _, target in samples}:
        raise ValueError("This cache contains other samples. Choose a new output directory.")
    return samples


def _encode_captions(captions: list[tuple[str, Path]], weights: Path, device: torch.device) -> None:
    text = TextEncoder(weights, device)
    for i, (caption, path) in enumerate(captions, 1):
        print(f"Encoding caption {i}/{len(captions)}", flush=True)
        context = text.encode(caption)[0].cpu().contiguous()
        temporary = path.with_suffix(".tmp")
        save_file({"context": context}, temporary)
        temporary.replace(path)


@torch.inference_mode()
def prepare(manifest: Path, weights: Path, output: Path, device: torch.device, stage: int = 1) -> None:
    if stage not in (1, 2):
        raise ValueError("Expected stage 1 or 2")
    rows = read_manifest(manifest, output)
    pending = output / ".pending"
    pending.mkdir(parents=True, exist_ok=True)
    (output / SAMPLE_COUNT).write_text(f"{len(rows)}\n")
    ready = output / LATENTS_READY
    captions, videos = [], []
    for video, caption, dest in rows:
        if dest.is_file():
            if stage == 2 and not has_latent(dest):
                videos.append((video, None, dest))
            continue
        context = pending / dest.name
        if not context.is_file():
            captions.append((caption, context))
        videos.append((video, context, dest))

    need_states = any(context is not None for _, context, _ in videos)
    required = [weights / VJEPA] if need_states else []
    if stage == 2 and videos and not captions:
        required.append(weights / BASE_MODEL)
    require_files(*required, text_weights=weights if captions else None)
    if videos:
        ready.unlink(missing_ok=True)
    if captions:
        _encode_captions(captions, weights, device)

    encoder = StateEncoder.load(weights / VJEPA, device) if need_states else None
    vae = load_video_encoder(weights / BASE_MODEL, device) if stage == 2 and videos else None
    for i, (video, context, dest) in enumerate(videos, 1):
        print(f"Encoding video {i}/{len(videos)}", flush=True)
        frames = read_video(video)
        if context is None:
            sample = load_file(dest)
        else:
            state = encoder.encode(frames).cpu()
            validate_state(state)
            sample = {"state": state, **load_file(context)}
        if stage == 2:
            sample["latent"] = encode_video(vae, frames).cpu().contiguous()
        temporary = pending / dest.with_suffix(".tmp").name
        save_file(sample, temporary)
        temporary.replace(dest)
        if context is not None:
            context.unlink()
    if stage == 2:
        ready.touch()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path, help="JSONL with video and caption fields")
    parser.add_argument(
        "--stage",
        type=int,
        choices=(1, 2),
        default=1,
        help="1 caches states and captions (default). 2 also caches VAE latents.",
    )
    parser.add_argument(
        "--weights", type=Path, default=Path("checkpoints"), help="Model directory (checkpoints/)"
    )
    parser.add_argument("--output", required=True, type=Path, help="Training cache directory")
    args = parser.parse_args()
    try:
        prepare(**vars(args), device=cuda_device())
    except (FileNotFoundError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
