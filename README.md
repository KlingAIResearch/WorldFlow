<h1 align="center">
  <img src="assets/worldflow.svg" width="248" alt="WorldFlow">
</h1>

<h3 align="center">States Before Pixels: Large-scale Text&#8209;to&#8209;Video Generation in Representation&nbsp;Space</h3>

<p align="center">
  <a href="https://tianxingwu.github.io/">Tianxing&nbsp;Wu</a><sup>1,2,†</sup>,
  <a href="https://yuanzheng.ci/">Yuanzheng&nbsp;Ci</a><sup>2</sup>,
  <a href="https://kxding.github.io/">Kaixin&nbsp;Ding</a><sup>2,3</sup>,
  <a href="https://www.xtao.website/">Xin&nbsp;Tao</a><sup>2,‡</sup>,
  Pengfei&nbsp;Wan<sup>2</sup>,
  <a href="https://liuziwei7.github.io/">Ziwei&nbsp;Liu</a><sup>1,✉</sup><br>
  <sup>1</sup>&nbsp;Nanyang&nbsp;Technological&nbsp;University &nbsp;
  <sup>2</sup>&nbsp;KlingAI&nbsp;Research &nbsp;
  <sup>3</sup>&nbsp;The&nbsp;University&nbsp;of&nbsp;Hong&nbsp;Kong<br>
  <sub>†&nbsp;Work done during an internship at KlingAI &nbsp; ‡&nbsp;Project&nbsp;lead &nbsp; ✉&nbsp;Corresponding&nbsp;author</sub>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2612.35523"><img src="assets/arxiv.svg" alt="arXiv"></a>
  <a href="https://huggingface.co/papers/2612.35523"><img src="assets/daily-paper.svg" alt="Hugging Face Daily Paper"></a>
  <a href="https://tianxingwu.github.io/pages/WorldFlow/"><img src="assets/project.svg" alt="Project Page"></a>
  <a href="https://huggingface.co/TianxingWu/WorldFlow"><img src="assets/huggingface.svg" alt="Hugging Face"></a>
  <a href="https://tianxingwu.github.io/pages/WorldFlow/#video"><img src="assets/demo.svg" alt="Demo Video"></a>
  <a href="#citation"><img src="assets/bibtex.svg" alt="BibTeX"></a>
</p>

<p align="center">
  <a href="#method">Method</a> &nbsp; · &nbsp;
  <a href="#models">Models</a> &nbsp; · &nbsp;
  <a href="#inference">Inference</a> &nbsp; · &nbsp;
  <a href="#fine-tuning">Fine-tuning</a> &nbsp; · &nbsp;
  <a href="#multimodal-generation">Multimodal&nbsp;generation</a> &nbsp; · &nbsp;
  <a href="#appearance-editing">Appearance&nbsp;editing</a>
</p>

![WorldFlow generates world states and renders them as videos of an astronaut, a painter and a couple in the rain.](assets/states-before-pixels.webp)

**WorldFlow** models **what happens in a scene** before rendering **how it looks**. Given a caption, the state generator models structure and motion in the native representation space of V-JEPA 2.1. The visual renderer then adds color, texture and lighting in VAE latent space.

## Method

WorldFlow consists of a **State Generator** and a **Visual Renderer**. Both stages use the Diffusion Transformer (DiT) architecture and a flow matching objective.

![WorldFlow architecture. The state generator predicts V-JEPA tokens from text. The visual renderer uses the same prompt and the generated states to produce VAE latents, which the decoder converts to RGB frames.](assets/architecture.png)

1. **State Generator.** From text, we generate a sparse sequence of V-JEPA 2.1 tokens that capture scene structure and motion. Each token retains all 1,664 channels of the native V-JEPA 2.1 representation.
2. **Visual Renderer.** The renderer uses Euclidean flow matching in VAE latent space to render these states into video.

### Flow Matching in Native Representation Space

Layer normalization places each V-JEPA token on a hypersphere. Euclidean flow matching (FM) connects noise and data with a straight line that can cut through the sphere. **Riemannian flow matching (RFM)** follows a geodesic on its surface. Our state generator predicts the velocity tangent to this path.

<p align="center">
  <img src="assets/flow-paths.png" width="100%" alt="Schematic of the paths from noise to a V-JEPA token. The dashed Euclidean path crosses the sphere’s interior. The solid Riemannian path stays on the surface, with the velocity arrow tangent to the arc.">
</p>

In Euclidean space, predicting the clean token (*x*) yielded lower FVD than predicting velocity (*v*). **RFM with velocity prediction** achieved the lowest FVD of all four settings at every checkpoint.

![Validation FVD for Euclidean and Riemannian flow matching with velocity or clean-token prediction. The right panel zooms in on the three lower curves.](assets/flow-matching.png)

## Text-to-video

WorldFlow generates five-second videos at **768&nbsp;×&nbsp;448** and **24&nbsp;fps**.

![Six generated videos showing a woman laughing in a café, pandas reading a paper, a tornado over a city, a rabbit among giant mushrooms, a guitarist and a painted beach.](assets/text-to-video.webp)

### Installation

Use Linux, Python 3.11 or 3.12, Git and a CUDA GPU with BF16 support. Install from the repository root.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

### Models

For text-to-video, use the WorldFlow state generator and RGB renderer from [Hugging Face](https://huggingface.co/TianxingWu/WorldFlow). Place all four entries below in `checkpoints/` or specify a directory with `--weights DIR`.

| Model | Path under `checkpoints/` |
| --- | --- |
| [State Generator](https://huggingface.co/TianxingWu/WorldFlow/blob/main/stage1.safetensors) (26.27&nbsp;GB) | `stage1.safetensors` |
| [RGB Renderer](https://huggingface.co/TianxingWu/WorldFlow/blob/main/rgb.safetensors) (6.47&nbsp;GB) | `rgb.safetensors` |
| [LTX-2.3 dev](https://huggingface.co/Lightricks/LTX-2.3/blob/main/ltx-2.3-22b-dev.safetensors) | `ltx-2.3-22b-dev.safetensors` |
| [Gemma 3 12B](https://huggingface.co/google/gemma-3-12b-it-qat-q4_0-unquantized) | `gemma-3-12b/` |

<details>
<summary>Download WorldFlow, LTX-2.3 and Gemma</summary>

LTX-2.3 supplies the frozen renderer layers, VAE and text connector. Gemma encodes the caption. Accept the Gemma license on its model page and sign in with a Hugging Face token that has read access.

```bash
hf auth login
hf download TianxingWu/WorldFlow stage1.safetensors rgb.safetensors \
  --local-dir checkpoints
hf download Lightricks/LTX-2.3 ltx-2.3-22b-dev.safetensors --local-dir checkpoints
hf download google/gemma-3-12b-it-qat-q4_0-unquantized \
  --local-dir checkpoints/gemma-3-12b
```

</details>

### Inference

Both stages use the same detailed English caption. Please use this [expansion template](examples/prompt-expansion.md) with your LLM to turn short prompts into detailed prompts.

#### Single-prompt inference

Paste the detailed caption directly into `--prompt`.

```bash
worldflow-generate --prompt "A young woman with curly hair sits in a cozy, sunlit café,
wearing a yellow sweater. She throws her head back in genuine laughter, her eyes
sparkling with joy. The background features rustic wooden tables, potted plants, and
soft, ambient lighting. Her face fills the frame, highlighting the crinkles around her
eyes and the pure delight in her expression." \
  --seed 42 --output outputs/video
```

The command saves `rgb.mp4` and `state.safetensors` in `outputs/video/`. Reuse the state to [generate other modalities](#multimodal-generation).

#### Batch inference

Pass a UTF-8 text file with one detailed prompt per line to `--batch`.

```bash
worldflow-generate --batch examples/prompts.txt \
  --seed 42 --output outputs/examples
```

Each prompt uses the same seed. WorldFlow saves `rgb.mp4` and `state.safetensors` in a directory named after the line number, starting at `outputs/examples/000001/`. Blank lines are skipped.

## Fine-tuning

**For most tasks, fine-tune Stage 1 and keep the RGB renderer fixed.** Stage 1 learns the subjects, scene layout and motion in your videos. You can fine-tune Stage 2 independently to adapt color, texture and lighting.

`--batch-size` sets the total number of clips per optimizer step across all GPUs. It defaults to 32 for Stage 1 and 8 for Stage 2. `--micro-batch-size` sets how many clips each GPU processes at once (default 1). WorldFlow accumulates gradients automatically, so choose a total batch size that is a multiple of `GPU count × micro-batch size`.

### Prepare your data

Add the [V-JEPA 2.1 ViT-G encoder](https://github.com/facebookresearch/vjepa2#models) to `checkpoints/` to extract world states from your videos.

```bash
curl -fL --create-dirs -o checkpoints/vjepa2_1_vitG_384.pt \
  https://dl.fbaipublicfiles.com/vjepa2/vjepa2_1_vitG_384.pt
```

Create `data/train.jsonl` with [one row per clip](examples/train.jsonl). Set `video` to a local path relative to the JSONL file. Write a detailed English `caption` describing only the first five seconds of the clip, including the action, pace, camera movement and lighting.

### Fine-tune Stage 1 · State Generator

Cache text embeddings and world states, then fine-tune the state generator.

```bash
worldflow-prepare data/train.jsonl --stage 1 --output data/cache

torchrun --standalone --nproc-per-node=gpu -m worldflow.trainer.finetune \
  --stage 1 --init checkpoints/stage1.safetensors \
  --data data/cache --batch-size 32 --steps 1000 --output outputs/finetuned
```

### Fine-tune Stage 2 · Visual Renderer

Prepare VAE latents for the RGB renderer. Existing text embeddings and world states are reused when available.

```bash
worldflow-prepare data/train.jsonl --stage 2 --output data/cache

torchrun --standalone --nproc-per-node=gpu -m worldflow.trainer.finetune \
  --stage 2 --init checkpoints/rgb.safetensors \
  --data data/cache --batch-size 8 --steps 1000 --output outputs/finetuned
```

Adjust `--steps` for your dataset. For a single GPU with enough memory, run `worldflow-finetune` followed by the flags starting at `--stage`.

### Use your checkpoint

Each stage saves only its trainable weights in BF16. The RGB renderer checkpoint contains the state projection and self-attention layers. WorldFlow loads the remaining layers from LTX-2.3.

```bash
worldflow-generate --prompt "<your detailed English prompt>" \
  --stage1 outputs/finetuned/stage1.safetensors \
  --seed 42 --output outputs/finetuned-video
```

If you fine-tuned Stage 2, pass `--rgb outputs/finetuned/rgb.safetensors`. Omit `--stage1` to use the released generator.

## Multimodal generation

A **single generated world state** can be rendered into various modalities with adapted renderers. Each produces an MP4 visualization aligned with the RGB video.

![A synchronized view of a dancer in RGB, depth, segmentation, optical flow, DensePose and human pose.](assets/multimodal.webp)

Download the renderers you need from [Hugging Face](https://huggingface.co/TianxingWu/WorldFlow) to `checkpoints/`. Each file is 6.47 GB.

| Output | Checkpoint |
| --- | --- |
| [Depth](https://huggingface.co/TianxingWu/WorldFlow/blob/main/depth.safetensors) | `depth.safetensors` |
| [Segmentation](https://huggingface.co/TianxingWu/WorldFlow/blob/main/segmentation.safetensors) | `segmentation.safetensors` |
| [Optical flow](https://huggingface.co/TianxingWu/WorldFlow/blob/main/flow.safetensors) | `flow.safetensors` |
| [DensePose](https://huggingface.co/TianxingWu/WorldFlow/blob/main/densepose.safetensors) | `densepose.safetensors` |
| [Human skeleton](https://huggingface.co/TianxingWu/WorldFlow/blob/main/pose.safetensors) | `pose.safetensors` |

Use `--modalities` with the checkpoint names, omitting `.safetensors`. Reuse the saved state from the [single-prompt example](#single-prompt-inference) to add depth and optical flow.

```bash
hf download TianxingWu/WorldFlow depth.safetensors flow.safetensors \
  --local-dir checkpoints
worldflow-generate --state outputs/video/state.safetensors \
  --modalities depth flow --output outputs/video
```

To generate all six modalities for a batch, combine `--batch` with `--modalities`.

```bash
hf download TianxingWu/WorldFlow depth.safetensors segmentation.safetensors \
  flow.safetensors densepose.safetensors pose.safetensors --local-dir checkpoints
worldflow-generate --batch examples/prompts.txt \
  --seed 42 --modalities rgb depth segmentation flow densepose pose \
  --output outputs/multimodal
```

## Appearance editing

For each row, we keep the **Stage 1 world state** fixed and change only the **Stage 2 prompt**. This varies the color and texture while keeping the scene layout and motion consistent. No additional training is required.

![A tabby turns its head in the original video, a gouache painting and a paper sculpture. Below, a hand grasps a cup under neutral, red and blue light.](assets/appearance-editing.webp)

## Citation

```bibtex
@misc{wu2026states,
  title  = {States Before Pixels: Large-scale Text-to-Video
            Generation in Representation Space},
  author = {Wu, Tianxing and Ci, Yuanzheng and Ding, Kaixin and
            Tao, Xin and Wan, Pengfei and Liu, Ziwei},
  year   = {2026}
}
```

## Acknowledgments and License

We thank [Lightricks](https://github.com/Lightricks/LTX-2) for [LTX-2.3](https://huggingface.co/Lightricks/LTX-2.3) and [Meta](https://github.com/facebookresearch/vjepa2) for V-JEPA 2.1.

Original WorldFlow code is licensed under [Apache 2.0](LICENSE). The V-JEPA encoder retains its [MIT License](https://github.com/facebookresearch/vjepa2/blob/main/LICENSE).

The LTX-2.3 weights, WorldFlow checkpoints, and code adapted from LTX-2 are subject to the [LTX-2 Community License](https://github.com/Lightricks/LTX-2/blob/main/LICENSE-2), including Section 4 and Attachment A.
