# Adapted from LTX-2 for WorldFlow. See THIRD_PARTY_LICENSES.txt.
from pathlib import Path

import torch
from ltx_core.loader.single_gpu_model_builder import SingleGPUModelBuilder
from ltx_core.model.video_vae import (
    VAE_DECODER_COMFY_KEYS_FILTER,
    VAE_ENCODER_COMFY_KEYS_FILTER,
    TilingConfig,
    VideoDecoder,
    VideoDecoderConfigurator,
    VideoEncoder,
    VideoEncoderConfigurator,
)
from torch import Tensor

from .layout import TEXT_SHAPE, VAE_FRAMES
from .weights import BASE_MODEL, GEMMA, gemma_shards


def _load(builder: SingleGPUModelBuilder, device: torch.device) -> torch.nn.Module:
    model = builder.build(device=device, dtype=torch.bfloat16)
    for key, tensor in model.state_dict().items():
        if tensor.is_meta:
            raise ValueError(f"Missing pretrained parameter {key}")
    return model.eval().requires_grad_(False)


class TextEncoder:
    def __init__(self, weights: Path, device: torch.device):
        from ltx_core.text_encoders.gemma import (
            EMBEDDINGS_PROCESSOR_KEY_OPS,
            GEMMA_LLM_KEY_OPS,
            GEMMA_MODEL_OPS,
            EmbeddingsProcessorConfigurator,
            GemmaTextEncoderConfigurator,
        )
        from ltx_core.text_encoders.gemma.tokenizer import LTXVGemmaTokenizer

        gemma = weights / GEMMA
        shards = tuple(map(str, gemma_shards(gemma)))
        self.encoder = _load(
            SingleGPUModelBuilder(
                model_path=shards,
                model_class_configurator=GemmaTextEncoderConfigurator,
                model_sd_ops=GEMMA_LLM_KEY_OPS,
                module_ops=(GEMMA_MODEL_OPS,),
            ),
            device,
        )
        self.encoder.tokenizer = LTXVGemmaTokenizer(str(gemma), TEXT_SHAPE[0])
        self.processor = _load(
            SingleGPUModelBuilder(
                model_path=str(weights / BASE_MODEL),
                model_class_configurator=EmbeddingsProcessorConfigurator,
                model_sd_ops=EMBEDDINGS_PROCESSOR_KEY_OPS,
            ),
            torch.device("cpu"),
        )
        self.processor.audio_connector = None
        self.processor.feature_extractor.audio_aggregate_embed = None
        self.processor.to(device)

    @torch.inference_mode()
    def encode(self, prompt: str) -> Tensor:
        hidden, mask = self.encoder.encode([prompt])[0]
        return self.processor.process_hidden_states(hidden, mask).video_encoding


def load_video_encoder(base: Path, device: torch.device) -> VideoEncoder:
    return _load(
        SingleGPUModelBuilder(
            model_path=str(base),
            model_class_configurator=VideoEncoderConfigurator,
            model_sd_ops=VAE_ENCODER_COMFY_KEYS_FILTER,
        ),
        device,
    )


def load_video_decoder(base: Path, device: torch.device) -> VideoDecoder:
    return _load(
        SingleGPUModelBuilder(
            model_path=str(base),
            model_class_configurator=VideoDecoderConfigurator,
            model_sd_ops=VAE_DECODER_COMFY_KEYS_FILTER,
        ),
        device,
    )


@torch.inference_mode()
def encode_video(encoder: VideoEncoder, frames: Tensor) -> Tensor:
    device = next(encoder.parameters()).device
    video = frames[:VAE_FRAMES].permute(3, 0, 1, 2).unsqueeze(0).to(device=device, dtype=torch.bfloat16)
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        return encoder.tiled_encode(video.mul_(2 / 255).sub_(1), TilingConfig.default())[0].bfloat16()
