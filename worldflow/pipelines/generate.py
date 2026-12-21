"""Generate videos from text or render aligned modalities from a world state."""

import argparse
from dataclasses import dataclass
from pathlib import Path

import torch
from ltx_core.model.video_vae import TilingConfig
from safetensors import safe_open
from torch import Tensor

from worldflow.core import cuda_device
from worldflow.core.layout import validate_state
from worldflow.core.ltx import TextEncoder, load_video_decoder
from worldflow.core.media import read_video, write_video
from worldflow.core.vjepa import StateEncoder
from worldflow.core.weights import (
    BASE_MODEL,
    VJEPA,
    load_transformer,
    read_weights,
    require_files,
    save_weights,
    trainable,
)

from .sampling import NEGATIVE_PROMPT, sample

MODALITIES = ("rgb", "depth", "segmentation", "flow", "densepose", "pose")
# Share model loads across prompts while keeping only a few clips in memory.
GROUP_SIZE = 16


@dataclass(frozen=True)
class _Clip:
    output: Path
    prompt: str
    state: Tensor


def _read_batch(path: Path, output: Path) -> list[tuple[Path, str]]:
    with path.open(encoding="utf-8-sig") as file:
        prompts = [
            (output / f"{number:06d}", line.strip()) for number, line in enumerate(file, 1) if line.strip()
        ]
    if not prompts:
        raise ValueError(f"No prompts in {path}")
    return prompts


def _encode(weights: Path, texts: list[str], device: torch.device) -> dict[str, Tensor]:
    print("Encoding text", flush=True)
    encoder = TextEncoder(weights, device)
    return {text: encoder.encode(text) for text in dict.fromkeys([*texts, NEGATIVE_PROMPT])}


def _render(
    base: Path,
    renderers: dict[str, Path],
    contexts: dict[str, Tensor],
    clips: list[_Clip],
    seed: int,
    device: torch.device,
) -> dict[Path, Tensor]:
    latents = {}
    model = None
    for name, checkpoint in renderers.items():
        print(f"Rendering {name}", flush=True)
        if model is None:
            model = load_transformer(2, base, checkpoint).to(device=device, dtype=torch.bfloat16).eval()
        else:
            weights = read_weights(checkpoint, trainable(model))
            model.load_state_dict(weights, strict=False)
            del weights
        for clip in clips:
            text = clip.prompt if name == "rgb" else ""
            latent = sample(model, contexts[text], contexts[NEGATIVE_PROMPT], seed, clip.state)
            latents[clip.output / f"{name}.mp4"] = latent.cpu()
    return latents


def _decode(base: Path, latents: dict[Path, Tensor], seed: int, device: torch.device) -> None:
    decoder = load_video_decoder(base, device)
    for path, latent in latents.items():
        generator = torch.Generator(device=device).manual_seed(seed)
        chunks = decoder.decode_video(latent.unsqueeze(0).to(device), TilingConfig.default(), generator)
        write_video(path, chunks)


@torch.inference_mode()
def generate(
    *,
    weights: Path,
    output: Path,
    prompt: str | None = None,
    batch: Path | None = None,
    state: Path | None = None,
    video: Path | None = None,
    modalities: tuple[str, ...] = ("rgb",),
    stage1: Path | None = None,
    rgb: Path | None = None,
    seed: int = 42,
    device: torch.device | None = None,
) -> None:
    if sum(source is not None for source in (prompt, batch, video, state)) != 1:
        raise ValueError("Choose exactly one source: a caption, --batch, --video or --state")
    if prompt is not None and not prompt.strip():
        raise ValueError("Provide a nonempty video caption")
    if not modalities:
        raise ValueError("Select at least one modality")
    from_text = prompt is not None or batch is not None
    if not from_text and "rgb" in modalities:
        raise ValueError("For --video or --state, select non-RGB outputs with --modalities")
    if stage1 is not None and not from_text:
        raise ValueError("--stage1 requires a caption")
    if rgb is not None and "rgb" not in modalities:
        raise ValueError("--rgb requires RGB output")

    inputs = _read_batch(batch, output) if batch is not None else [(output, prompt or "")]
    base = weights / BASE_MODEL
    if from_text:
        stage1 = stage1 or weights / "stage1.safetensors"
        required = [stage1]
    elif video is not None:
        required = [video, weights / VJEPA]
    else:
        required = [state]

    renderers = {}
    for name in modalities:
        if name not in MODALITIES:
            raise ValueError(f"Unknown modality {name}")
        renderers[name] = rgb if name == "rgb" and rgb else weights / f"{name}.safetensors"
    required.extend(renderers.values())
    sources = {path.resolve() for path in required}
    if batch is not None:
        sources.add(batch.resolve())
    filenames = [f"{name}.mp4" for name in renderers]
    if state is None:
        filenames.append("state.safetensors")
    if any((folder / name).resolve() in sources for folder, _ in inputs for name in filenames):
        raise ValueError("Choose a different output directory to preserve the input files")
    require_files(*required, text_weights=weights)

    world = None
    if state is not None:
        with safe_open(state, framework="pt") as file:
            if "state" not in file.keys():
                raise ValueError(f"Expected a WorldFlow state in {state}")
            world = file.get_tensor("state")
        validate_state(world)

    device = device or cuda_device()
    if video is not None:
        print("Encoding video", flush=True)
        world = StateEncoder.load(weights / VJEPA, device).encode(read_video(video)).cpu()

    for start in range(0, len(inputs), GROUP_SIZE):
        group = inputs[start : start + GROUP_SIZE]
        if batch is not None:
            print(f"Prompts {start + 1}–{start + len(group)} of {len(inputs)}", flush=True)

        texts = [text for _, text in group]
        if renderers.keys() - {"rgb"}:
            texts.append("")
        contexts = _encode(weights, texts, device)
        if world is not None:
            clips = [_Clip(output, "", world)]
        else:
            print("Generating world states", flush=True)
            model = load_transformer(1, base, stage1).to(device=device, dtype=torch.bfloat16).eval()
            clips = []
            for folder, text in group:
                generated = sample(model, contexts[text], contexts[NEGATIVE_PROMPT], seed).cpu()
                clips.append(_Clip(folder, text, generated))
            del model
        if state is None:
            for clip in clips:
                validate_state(clip.state)
                save_weights(clip.output / "state.safetensors", {"state": clip.state})

        latents = _render(base, renderers, contexts, clips, seed, device)
        del contexts
        _decode(base, latents, seed, device)


def _caption(text: str) -> str:
    return " ".join(line.strip() for line in text.splitlines() if line.strip())


def _read_prompt(filename: str) -> str:
    try:
        return " ".join(Path(filename).read_text(encoding="utf-8-sig").split())
    except (OSError, UnicodeError) as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--weights", type=Path, default=Path("checkpoints"), help="Model directory (checkpoints/)"
    )
    parser.add_argument("--output", required=True, type=Path, help="Directory for the state and videos")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--prompt", type=_caption, help="One detailed English video caption")
    source.add_argument(
        "--batch",
        type=Path,
        metavar="FILE",
        help="UTF-8 file with one prompt per line. Outputs use line numbers.",
    )
    source.add_argument(
        "--prompt-file",
        dest="prompt",
        type=_read_prompt,
        metavar="FILE",
        help="One caption wrapped across lines. Use --batch for multiple prompts.",
    )
    source.add_argument("--state", type=Path, help="Generate additional modalities from a saved state")
    source.add_argument("--video", type=Path, help="Generate additional modalities from a local video")
    parser.add_argument(
        "--modalities",
        nargs="+",
        metavar="NAME",
        choices=MODALITIES,
        default=("rgb",),
        help=f"Choose from {', '.join(MODALITIES)} (default for text: rgb)",
    )
    parser.add_argument("--stage1", type=Path, help="Override the state generator checkpoint")
    parser.add_argument("--rgb", type=Path, help="Override the RGB renderer checkpoint")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for both stages (default: 42)")
    try:
        generate(**vars(parser.parse_args()))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
