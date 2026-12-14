# Ideogram 4.6 LoRA Trainer for ComfyUI

Trains LoRAs for Ideogram 4.6 dev inside ComfyUI. Two nodes, no extra dependencies, and the result loads in ComfyUI's
normal LoRA loader.

The model code, VAE and text encoder are ComfyUI's own. Schedule, target, optimizer and LoRA layers follow
[Ideogram's LoRA recipe](https://github.com/ideogram-oss/ideogram4.6/tree/main/examples/lora_training).

**Status: pre-release.** Only tested in short runs on a few generated images. 75 steps taught it a new subject. Edit training
had only begun to show its effect after 60 steps. No LoRA has been trained on a real dataset with it yet.

## Files

From [Ideogram-4.6-dev-Comfy](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-Comfy):

| Folder | File |
| --- | --- |
| `models/diffusion_models` | `ideogram_4.6_bf16.safetensors` or `ideogram_4.6_int8_convrot.safetensors` |
| `models/text_encoders` | `qwen3vl_8b_int8_convrot.safetensors` |
| `models/vae` | the FLUX.2 VAE |

## Use

1. Put your images in a folder with one caption file per image (`a.jpg`, `a.txt`). Images can be `.png`, `.jpg`, `.jpeg`, `.webp` or `.bmp`, also mixed. `caption_extension`
   also offers `.desc`, `.caption` and `.json`. Plain text works, Ideogram's JSON captions fit the model better.
2. Open `example_workflows/ideogram_4.6_lora_training.json` and set `image_dir` and `output_name`.
3. Queue it. The first run encodes images and captions into `ideogram46_cache` inside the image folder. Later runs reuse
   that, and only re-encode what changed.

An existing LoRA is never overwritten by a new run.

## Resume

Every save and cancelling the queue write `<output_name>.state`, always only the latest one. Turn on `resume` to continue:

- `state_file` empty: continues `<output_name>.state` in `output_dir`. With unchanged settings the result is the same as
  if the run had never stopped.
- `state_file` set to the path of a `.state` file: continues from that file. Unless it is the run's own state, use an
  `output_name` that does not exist yet.
- **`max_train_epochs` is the total, not what is added.** Many other trainers add it. Here, 20 trained and 24 set means
  4 more epochs, not 24.
- Dim and alpha come from the state. Everything else may be changed, including the images. After changing the optimizer
  it starts without its momentum.

## Edit training (optional)

Teaches an edit, such as "turn the photo into a pencil drawing", from before/after pairs. Put the results (after) in
`image_dir`, the originals (before) under the same file names in another folder, and set that folder as `reference_dir`.
The captions are the edit instructions and can be the same for every pair. Leave `reference_dir` empty for normal training.

## Defaults and where they come from

There are two official sources: **Ideogram** (`train_lora.sh`, made for 8 GPUs) and the **diffusers** example
(`README_ideogram4_6.md`, made for one GPU). What depends on the number of images per step follows the diffusers example,
everything else follows Ideogram.

| Setting | Here | Ideogram | diffusers example |
| --- | --- | --- | --- |
| Timestep sampling | logit-normal, mean 1.0 + 0.5 ln(pixels / 512²), std 1.0 | same | mean 0.0 + same shift, std 1.5 |
| Loss | plain MSE, no weighting | same | same |
| LoRA layers | q, k, v, output, w1, w2, w3 of all 34 blocks | same | same |
| LoRA start values | normal, std 1 / dim | same | same |
| LoRA precision while training | fp32 | same | bf16 |
| AdamW | beta2 0.95, eps 1e-15, weight decay 0 | same | 0.999, 1e-8, 1e-4 |
| `max_grad_norm` | 1.0 | same | same |
| `lr_scheduler`, `lr_warmup_steps` | constant, 0 | same | same |
| `caption_dropout` | 0.1 | same | 0 |
| `resolution` | 1024 | same | same |
| `learning_rate` | 1e-4 | 1e-5 | 1e-4 |
| Images per step | 1 x 4 accumulated | 48 | 1 x 4 accumulated |
| `network_dim` / `network_alpha` | 32 / 32 | 256 / 256 | 16 / 4 |
| Steps | 16 epochs | 2500 | 500 |
| `ema_decay` | 0 (off) | 0.999, as an extra file | off |

No official value exists for dim 32, `save_every_n_epochs`, `timestep_sampling` shift and uniform, and the aspect ratio
buckets (the official script trains square images unless told otherwise).

Steps = images x `num_repeats` x epochs / (`batch_size` x `gradient_accumulation_steps`). The 500 steps of the diffusers
example are 2000 images seen, for example 40 images for 50 epochs.

Loss and gradients were compared with diffusers' transformer, PEFT and the official loss on a small test model in fp32.
They agree to within rounding, with and without a reference image.

## VRAM

Peak measured at 1024 px, dim 32, batch size 1 on an RTX 4070 Ti SUPER. The desktop and browser need some on top.

| Model | `blocks_to_swap` | `adamw` | `adamw8bit` |
| --- | --- | --- | --- |
| bf16 | 20 | 11.3 GB | 10.7 GB |
| bf16, edit training | 20 | | 11.3 GB |
| int8_convrot | 0 | | 11.7 GB |
| int8_convrot | 10 | | 9.7 GB |
| int8_convrot | 34 | 4.3 GB | |

All of these took about 6 s per image, edit training about 9 s. Swapping costs next to no time there, but swapping too
little does: once the GPU memory is full, Windows moves it to RAM and training gets several times slower. Each swapped block saves about 0.53 GB
with bf16 and 0.27 GB with int8. `checkpoint_cpu_offload` saves about 0.9 GB more. `adamw8bit` needs
`pip install bitsandbytes`.

The swapped blocks are read through the operating system's file cache, so they need free RAM to be fast but
do not fail without it.

## Using the LoRA

Ideogram 4.6 dev normally generates in 12 steps without CFG. Ideogram's own LoRA script uses CFG 3 and 48 steps
instead, with an empty negative prompt. Try both. In a short test, CFG 3 gave the LoRA's images more detail.

## Good to know

- Text encoder and VAE are unloaded before training. There are no sample images during training.
- ComfyUI's `--use-ck-attention` trades accuracy for speed when generating. Training always uses PyTorch attention.
  Compare LoRAs without that flag if results look off.
- The LoRA holds q, k and v as one layer of three times the rank, because ComfyUI fuses them. It is exactly equivalent.
- Not supported: training the text encoder.

## Test

From the ComfyUI folder, needs a CUDA GPU but no model files:

```
..\python_embeded\python.exe -s custom_nodes\ComfyUI-Ideogram-LoRA-Trainer\tests\test_trainer.py
```

Ideogram 4.6 dev and LoRAs trained on it fall under
[Ideogram's non-commercial licence](https://github.com/ideogram-oss/ideogram4.6/blob/main/model_licenses/LICENSE-IDEOGRAM-4-6-NON-COMMERCIAL).
