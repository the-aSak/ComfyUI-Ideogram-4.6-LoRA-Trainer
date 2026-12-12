# Ideogram 4.6 LoRA Trainer for ComfyUI

Trains LoRAs for Ideogram 4.6 dev inside ComfyUI. Two nodes, no extra dependencies, and the result loads in ComfyUI's
normal LoRA loader.

The model code, VAE and text encoder are ComfyUI's own. Noise schedule, training target and LoRA layers follow
diffusers' official `train_dreambooth_lora_ideogram4_6.py`.

**Status: pre-release.** The code is tested, but no LoRA has been trained on a real dataset with it yet.

## Files

From [Ideogram-4.6-dev-Comfy](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-Comfy):

| Folder | File |
| --- | --- |
| `models/diffusion_models` | `ideogram_4.6_bf16.safetensors` (also for fp8 training, it is converted while loading) |
| `models/text_encoders` | `qwen3vl_8b_int8_convrot.safetensors` |
| `models/vae` | the FLUX.2 VAE |

## Use

1. Put your images in a folder with one caption file per image (`a.png`, `a.txt`). Plain text works, Ideogram's JSON
   captions fit the model better.
2. Open `example_workflows/ideogram_4.6_lora_training.json` and set `image_dir` and `output_name`.
3. Queue it. The first run encodes images and captions into `ideogram46_cache` inside the image folder. Later runs reuse
   that, and only re-encode what changed.

Cancelling the queue saves the training state. To continue, turn on `resume` and queue again. The run then continues
exactly as if it had never stopped. An existing LoRA is never overwritten by a new run.

## VRAM

Measured at 1024 px, dim 32, batch size 1 and `adamw`, with all 34 blocks swapped: 3.6 GB with `fp8_scaled`. With `bf16`
and 26 swapped blocks it is 7.6 GB. Every block you keep on the GPU adds about 0.53 GB with `bf16` or 0.27 GB with
`fp8_scaled`.

| If you run out of VRAM | Saves |
| --- | --- |
| raise `blocks_to_swap` | see above |
| `checkpoint_cpu_offload` | about 0.9 GB |
| `base_precision` `fp8_scaled` | about half of the resident blocks |
| `optimizer` `adamw8bit` | about 0.5 GB at dim 32, needs `pip install bitsandbytes` |

Swapping cost little time on an RTX 4070 Ti SUPER: about 6 s per step whether 26 or 28 blocks were swapped.

With `bf16` the swapped blocks are read through the operating system's file cache, so they need free RAM to be fast but
do not fail without it.

## Good to know

- Text encoder and VAE are unloaded before training. There are no sample images during training.
- ComfyUI's `--use-ck-attention` trades accuracy for speed when generating. Training always uses PyTorch attention.
  Compare LoRAs without that flag if results look off.
- Not supported: edit pairs (reference images) and training the text encoder.

## Test

From the ComfyUI folder, needs a CUDA GPU but no model files:

```
..\python_embeded\python.exe -s custom_nodes\ComfyUI-Ideogram-LoRA-Trainer\tests\test_trainer.py
```

Ideogram 4.6 dev and LoRAs trained on it fall under
[Ideogram's non-commercial licence](https://github.com/ideogram-oss/ideogram4.6/blob/main/model_licenses/LICENSE-IDEOGRAM-4-6-NON-COMMERCIAL).
