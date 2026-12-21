import math
from collections.abc import Iterable
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory

import av
import torch
from torch import Tensor

from .layout import CLIP_FRAMES, FPS, HEIGHT, OUTPUT_FRAMES, VAE_FRAMES, WIDTH


def _resize_crop(frame: av.VideoFrame) -> Tensor:
    if frame.width * HEIGHT >= frame.height * WIDTH:
        w, h = 2 * math.ceil(frame.width * HEIGHT / (2 * frame.height)), HEIGHT
    else:
        w, h = WIDTH, 2 * math.ceil(frame.height * WIDTH / (2 * frame.width))
    frame = frame.reformat(width=w, height=h, format="rgb24", interpolation="BICUBIC")
    x, y = (w - WIDTH) // 2, (h - HEIGHT) // 2
    return torch.from_numpy(frame.to_ndarray()[y : y + HEIGHT, x : x + WIDTH])


def read_video(path: Path) -> Tensor:
    """Sample the first clip at 24 fps using the nearest presentation timestamps."""
    frames = []
    with path.open("rb") as handle, av.open(handle) as video:
        if not video.streams.video:
            raise ValueError(f"No video stream in {path}")
        stream = video.streams.video[0]
        fps = stream.average_rate or Fraction(FPS)
        decoded = iter(video.decode(stream))
        previous = next(decoded, None)
        if previous is None:
            raise ValueError(f"No decodable frames in {path}")
        start = previous.pts * previous.time_base if previous.pts is not None else 0
        previous_time = 0
        for index, frame in enumerate(decoded, start=1):
            timestamp = frame.pts * frame.time_base - start if frame.pts is not None else index / fps
            midpoint = (previous_time + timestamp) / 2
            # Compare exact timestamps so halfway samples always use the later frame.
            if Fraction(len(frames), FPS) < midpoint:
                pixels = _resize_crop(previous)
                while len(frames) < CLIP_FRAMES and Fraction(len(frames), FPS) < midpoint:
                    frames.append(pixels)
                if len(frames) == CLIP_FRAMES:
                    break
            previous, previous_time = frame, timestamp
        if len(frames) < CLIP_FRAMES:
            frames.extend([_resize_crop(previous)] * (CLIP_FRAMES - len(frames)))
    return torch.stack(frames)


def write_video(path: Path, chunks: Iterable[Tensor]) -> None:
    """Encode the first five seconds of an LTX decode."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as folder:
        temporary = Path(folder) / "video.mp4"
        count = 0
        with av.open(str(temporary), mode="w") as video:
            stream = video.add_stream("libx264", rate=FPS)
            stream.width, stream.height = WIDTH, HEIGHT
            stream.pix_fmt = "yuv420p"
            stream.options = {"crf": "17", "preset": "medium"}
            for chunk in chunks:
                if chunk.shape[1:] != (HEIGHT, WIDTH, 3):
                    raise ValueError(f"Unexpected decoded shape {tuple(chunk.shape)}")
                frames = chunk[: max(0, OUTPUT_FRAMES - count)]
                count += len(chunk)
                for pixels in frames.clamp(0, 1).mul(255).round().byte().cpu().numpy():
                    frame = av.VideoFrame.from_ndarray(pixels, format="rgb24")
                    video.mux(stream.encode(frame))
            video.mux(stream.encode())
        if count != VAE_FRAMES:
            raise ValueError(f"Expected {VAE_FRAMES} decoded frames, received {count}")
        temporary.replace(path)
