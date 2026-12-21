# Adapted from LTX-2 for WorldFlow. See THIRD_PARTY_LICENSES.txt.
from dataclasses import replace

import torch
from ltx_core.guidance.perturbations import (
    BatchedPerturbationConfig,
    Perturbation,
    PerturbationConfig,
    PerturbationType,
)
from ltx_core.model.transformer import LTXModel, Modality
from ltx_core.model.transformer.model import LTXModelType
from torch import Tensor, nn

from .layout import STATE_DIM, VIDEO_DIM, positions

STG_BLOCK = 28


class WorldFlowTransformer(LTXModel):
    def __init__(self, stage: int):
        if stage not in (1, 2):
            raise ValueError("Expected stage 1 or 2")
        channels = STATE_DIM if stage == 1 else VIDEO_DIM
        super().__init__(
            model_type=LTXModelType.VideoOnly,
            in_channels=channels,
            out_channels=channels,
            double_precision_rope=True,
            apply_gated_attention=True,
            cross_attention_adaln=True,
        )
        self.stage = stage
        if stage == 2:
            self.vjepa_patchify_proj = nn.Linear(STATE_DIM, self.inner_dim)
            self.requires_grad_(False)
            self.vjepa_patchify_proj.requires_grad_(True)
            for block in self.transformer_blocks:
                block.attn1.requires_grad_(True)

    def forward(
        self,
        x: Tensor,
        time: Tensor,
        context: Tensor,
        state: Tensor | None = None,
        *,
        perturb: bool = False,
    ) -> Tensor:
        if (state is not None) != (self.stage == 2):
            raise ValueError("Only the stage-two renderer takes a state condition")
        batch, count, _ = x.shape
        inputs = Modality(
            latent=x,
            sigma=time,
            timesteps=time[:, None].expand(-1, count),
            positions=positions(self.stage, x.device).expand(batch, -1, -1, -1),
            context=context,
        )
        video = self.video_args_preprocessor.prepare(inputs)
        if state is not None:
            # The condition has its own projection and always uses time zero.
            clean = self.adaln_single(time.new_zeros(batch * state.size(1)), hidden_dtype=x.dtype)[0]
            video = replace(
                video,
                x=torch.cat((video.x, self.vjepa_patchify_proj(state)), dim=1),
                timesteps=torch.cat((video.timesteps, clean.view(batch, state.size(1), -1)), dim=1),
            )
            del clean

        skip = [Perturbation(PerturbationType.SKIP_VIDEO_SELF_ATTN, [STG_BLOCK])] if perturb else []
        masks = BatchedPerturbationConfig(
            [PerturbationConfig(skip)] * batch, self.num_blocks, x.device, x.dtype
        )
        output, _ = self._process_transformer_blocks(video, None, masks)
        return self._process_output(
            self.scale_shift_table,
            self.norm_out,
            self.proj_out,
            output.x[:, :count],
            output.embedded_timestep,
        )
