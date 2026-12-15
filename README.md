# Ideogram 4.6 LoRA Trainer for ComfyUI

Train LoRAs for Ideogram 4.6 dev directly inside ComfyUI, without a separate trainer. The LoRAs load in ComfyUI's
normal LoRA loader and generate in Ideogram's usual 12 steps without CFG.

<p align="center"><img src="docs/zorbli.jpg" width="420" alt="A small turquoise ceramic robot holding a HELLO sign on a snowy ridge"></p>
<p align="center"><sub>A test subject learned from 4 images in 80 steps, generated in 12 steps without CFG</sub></p>

- Trains from the bf16 or the int8 model, with block swap for GPUs with 16 GB or less
- Supports [training adapters](#training-adapter), which keep LoRAs working at 12 steps without CFG
- Sorts images of different sizes and shapes into buckets automatically
- Caches latents and captions, and can stop and resume at any time
- Optionally trains edits from before/after pairs
- Follows [Ideogram's own LoRA recipe](https://github.com/ideogram-oss/ideogram4.6/tree/main/examples/lora_training),
  see [Defaults and their sources](#defaults-and-their-sources)

## Nodes

All nodes are under `model/training/ideogram 4.6`.

| Node | Inputs | Outputs | Purpose |
| --- | --- | --- | --- |
| **Ideogram 4.6 LoRA Dataset** | Image folder, model files | `dataset` | Encodes images and captions once and caches them |
| **Ideogram 4.6 LoRA Train** | `dataset` | `lora_path`, `loss_map` | Trains and saves the LoRA. `loss_map` fits ComfyUI's Plot Loss Graph node |
| **Ideogram 4.6 LoRA Average** | Paths of saved LoRAs | `lora_path` | Merges several epochs into one LoRA, see [Averaging epochs](#averaging-epochs) |

All settings are explained in [Settings](#settings).

## Requirements

- A ComfyUI version that supports Ideogram 4.6 (developed with 0.48.0)
- An NVIDIA GPU. See [VRAM](#vram) for how much memory the settings need
- Tested on Windows with an RTX 4070 Ti SUPER (16 GB) and 32 GB RAM

## Installation

**ComfyUI Manager:** search for *Ideogram 4.6 LoRA Trainer* and install it, or run
`comfy node install comfyui-ideogram-lora-trainer`. Then continue with step 2.

**Manually:**

1. Open a terminal in `ComfyUI/custom_nodes` and run:

   ```
   git clone https://github.com/the-aSak/ComfyUI-Ideogram-4.6-LoRA-Trainer ComfyUI-Ideogram-LoRA-Trainer
   ```

2. Optional, only for the `adamw8bit` optimizer: install `bitsandbytes` into ComfyUI's Python. For the portable version,
   run this in the `ComfyUI_windows_portable` folder:

   ```
   python_embeded\python.exe -m pip install bitsandbytes
   ```

3. Restart ComfyUI. The nodes are under `model/training/ideogram 4.6`.

### Models

All files are in [ideogram-ai/Ideogram-4.6-dev-Comfy](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-Comfy) on
Hugging Face. You have to log in and accept the licence there. You need one of the two diffusion models.

| Model | File | Size | Folder |
| --- | --- | --- | --- |
| Diffusion model, bf16 | `ideogram_4.6_bf16.safetensors` | 18.6 GB | `models/diffusion_models` |
| Diffusion model, int8 | `ideogram_4.6_int8_convrot.safetensors` | 9.6 GB | `models/diffusion_models` |
| Text encoder | `qwen3vl_8b_int8_convrot.safetensors` | 9.4 GB | `models/text_encoders` |
| VAE | `flux2-vae.safetensors` | 0.3 GB | `models/vae` |

Also put the [Fizgig training adapter](https://huggingface.co/ShootTheSound/Fizgig-Ideogram-4.6-Training-Adapter)
(`fizgig_ideogram_4.6_training_adapter_v2.safetensors`, 21 MB) into `models/loras`. See [Training adapter](#training-adapter).

bf16 is the original precision. int8 needs about half the memory, and its weights differ from bf16 by about 1 %.

## Quick start

1. Put your images into one folder, each with a caption file of the same name:

   ```
   my_dataset/
   ├── photo1.jpg
   ├── photo1.txt
   ├── photo2.png
   └── photo2.txt
   ```

2. Open `example_workflows/ideogram_4.6_lora_training.json` in ComfyUI.
3. In the dataset node, set `image_dir` and select your model files.
4. In the training node, set `output_name` and `max_train_epochs`, and select the adapter as `training_adapter`.
   [How long to train](#how-long-to-train) helps with the number of epochs.
5. Queue the workflow. Progress, loss and peak VRAM appear in the console.

The LoRA is saved to `models/loras` unless you set `output_dir`. You can close the browser while it trains, but ComfyUI
itself has to keep running.

## Dataset

**Images** can be `.png`, `.jpg`, `.jpeg`, `.webp` or `.bmp`, also mixed.

**Captions** can be `.txt`, `.desc`, `.caption` or `.json` files, selected with `caption_extension`. Plain text works.
Ideogram 4.6 was trained on JSON captions, so captions in
[Ideogram's JSON format](https://github.com/ideogram-oss/ideogram4.6/blob/main/docs/prompting.md) fit it best.
An image without a caption file stops the run with an error.

**Sizes and buckets** need no setup. Every image keeps its aspect ratio and is scaled to about `resolution` x `resolution`
pixels, with sides in steps of 32. The small rest is cropped evenly from both sides. Examples for `resolution` 1024:

| Image | Trained as | Cropped |
| --- | --- | --- |
| 1024 x 1024 | 1024 x 1024 | nothing |
| 1920 x 1080 | 1376 x 768 | 0.8 % |
| 672 x 1564 | 672 x 1568 | 0.3 % |
| 600 x 800 | 896 x 1184 | 0.9 % |

- Smaller images are scaled up, like the last example. Turn on `bucket_no_upscale` to train them at about their own size.
- Sides are limited to 256 to 2048 pixels, the range Ideogram 4.6 supports. At `resolution` 1024, images wider or taller
  than about 4:1 are therefore cropped more.

**Cache:** the first run encodes images and captions into the subfolder `ideogram46_cache` of `image_dir`. Later runs only
encode what changed. Old entries are not removed. You can delete the folder at any time, it is then created again.

## How long to train

The optimizer makes one step per `batch_size` x `gradient_accumulation_steps` images, so 4 by default. The images of a
step are processed one after another and need no more VRAM than a single one.

```
steps = images x num_repeats x max_train_epochs / (batch_size x gradient_accumulation_steps)
```

**Tested result:** a person LoRA from 110 diverse synthetic images, trained for 36 epochs with the default settings
and the Fizgig adapter, gave excellent results. That is 3960 images seen, or about 1000 steps, and took about 7 hours on an
RTX 4070 Ti SUPER at 1024 px, approximately 6 seconds per image seen. 

For comparison, the official diffusers example for one GPU trains 500 steps of 4 images, which is 2000 images seen.
Save often and compare the epochs, because the right length depends on the dataset.

## Output files

| File | Content |
| --- | --- |
| `<output_name>-000002.safetensors` | The LoRA after epoch 2, and so on for every `save_every_n_epochs` |
| `<output_name>.safetensors` | The LoRA after the last epoch |
| `<output_name>-ema.safetensors` | Moving average of the LoRA, only with `ema_decay` above 0. Also saved for every epoch above |
| `<output_name>.state` | Training state for [resuming](#stop-and-resume). Only the latest one is kept |

A LoRA has about 250 MB at `network_dim` 32, and the size grows in proportion to it. A new run never overwrites the files
of an earlier one, it stops with an error instead.

## Stop and resume

Cancel the run in ComfyUI to stop it. The state is saved then, and also with every LoRA, as long as `save_state` is on.
To continue, turn on `resume` and queue again.

> [!IMPORTANT]
> `max_train_epochs` is the **total**, not the number of epochs to add. Many other trainers add them. Here, 20 epochs
> trained and 24 set means 4 more epochs, not 24.

- **`state_file` empty:** continues `<output_name>.state` in `output_dir`. With unchanged settings the result is the same
  as if the run had never stopped.
- **`state_file` set:** continues from that `.state` file. If it belongs to another run, choose a new `output_name`.
- **Changing settings:** `network_dim` and `network_alpha` always come from the state. Everything else may be changed, even
  the images. A different optimizer starts without the momentum of the old one.
- **Extending a finished run** replaces its `<output_name>.safetensors` at the end. Copy that file first if you want to
  keep it.

## Edit training

Optional. Teaches an edit, such as turning a photo into a drawing, from before/after pairs:

1. Put the results (after) into `image_dir`.
2. Put the originals (before) under the same names into another folder, and set it as `reference_dir`. The file extension
   may differ.
3. Write the edit instruction into the captions. All pairs can share the same one.

Leave `reference_dir` empty for normal training.

## Using the LoRA

Load it with ComfyUI's LoRA loader and generate as usual, in 12 steps without CFG. Do not load the training adapter.

LoRAs trained without an adapter need CFG 3 with an empty negative prompt and 48 steps instead, as in Ideogram's own LoRA
script. That is about eight times slower.

For LoRAs from edit training, connect the image to edit through ComfyUI's `ReferenceLatent` node.

## Settings

### Dataset node

| Setting | Default | Meaning |
| --- | --- | --- |
| `image_dir` | | Folder with images and captions |
| `caption_extension` | `.txt` | Extension of the caption files |
| `resolution` | 1024 | Images are scaled to about this value squared, in pixels |
| `num_repeats` | 1 | How often each image is used per epoch |
| `bucket_no_upscale` | off | Do not enlarge small images |
| `diffusion_model`, `text_encoder`, `vae` | | The [model files](#models) |
| `reference_dir` | empty | Folder with the originals for [edit training](#edit-training) |

### Training node

| Setting | Default | Meaning |
| --- | --- | --- |
| `output_name` | `my_ideogram_lora` | File name of the LoRA, without extension |
| `output_dir` | empty | Where to save. Empty: ComfyUI's `models/loras` |
| `network_dim` | 32 | Rank of the LoRA. Higher can learn more, but needs more VRAM and disk space |
| `network_alpha` | 32 | The LoRA is scaled by alpha / dim |
| `max_train_epochs` | 16 | Total number of epochs |
| `save_every_n_epochs` | 2 | How often the LoRA is saved |
| `learning_rate` | 0.0001 | |
| `optimizer` | `adamw` | `adamw8bit` saves about 0.5 GB VRAM at dim 32 and needs `bitsandbytes`. One more swapped block saves as much |
| `blocks_to_swap` | 20 | How many of the 34 model blocks stay in RAM. Depends on your VRAM, 20 works comfortably on 16 GB cards, see [VRAM](#vram) |
| `batch_size` | 1 | Images processed at the same time. Higher values need more VRAM |
| `gradient_accumulation_steps` | 4 | Batches per optimizer step |
| `timestep_sampling` | `ideogram` | `ideogram` is the official schedule. Alternatives: `shift` and `uniform` |
| `discrete_flow_shift` | 2.5 | Only for `timestep_sampling` `shift` |
| `lr_scheduler` | `constant` | Or `cosine`, which lowers the learning rate to 0 by the end |
| `lr_warmup_steps` | 0 | Steps in which the learning rate rises to its full value |
| `max_grad_norm` | 1.0 | Gradient clipping. 0 turns it off |
| `caption_dropout` | 0.1 | Share of images trained without caption and reference, so that the LoRA also works with CFG |
| `ema_decay` | 0 | Above 0, also saves a moving average of the LoRA |
| `training_seed` | 42 | Seed for image order and noise |
| `save_state` | on | Save the state needed to resume |
| `resume` | off | Continue an earlier run |
| `checkpoint_cpu_offload` | off | Saves about 0.9 GB more VRAM at 1024 px, slightly slower |
| `state_file` | empty | State to resume from. Empty: the one that belongs to `output_name` |
| `training_adapter` | `fizgig_ideogram_4.6_training_adapter_v2.safetensors` | A [training adapter](#training-adapter) from `models/loras`. Recommended |

## VRAM

Peak memory of the training at 1024 px, dim 32 and batch size 1. Windows and the browser need some on top.

| Model | `blocks_to_swap` | Optimizer | Peak VRAM |
| --- | --- | --- | --- |
| bf16 | 20 | `adamw` | 11.3 GB |
| bf16 | 20 | `adamw8bit` | 10.7 GB |
| bf16, edit training | 20 | `adamw8bit` | 11.3 GB |
| int8 | 0 | `adamw8bit` | 11.7 GB |
| int8 | 10 | `adamw8bit` | 9.7 GB |
| int8 | 34 | `adamw` | 4.3 GB |

- **Speed:** about 6 seconds per image on an RTX 4070 Ti SUPER in all these settings, 9 seconds with edit training.
- **Block swap:** each swapped block saves about 0.53 GB with bf16 and 0.27 GB with int8, and costs hardly any speed.
- **Swapping too little is slow.** Once the GPU memory is full, Windows moves part of it to RAM and training becomes
  several times slower. If your steps take much longer than expected, raise `blocks_to_swap`.
- **RAM:** swapped blocks are read through the file cache of the operating system. Free RAM makes that fast.

## Defaults and their sources

There are two official sources. **Ideogram's recipe**
([`train_lora.sh`](https://github.com/ideogram-oss/ideogram4.6/blob/main/examples/lora_training/train_lora.sh)) is made for
8 GPUs, the **diffusers example**
([`README_ideogram4_6.md`](https://github.com/huggingface/diffusers/blob/main/examples/dreambooth/README_ideogram4_6.md))
for one. This trainer follows Ideogram, except for the learning rate and the images per step, which follow diffusers.

| Setting | This trainer | Ideogram | diffusers example |
| --- | --- | --- | --- |
| Timestep sampling | logit-normal, mean 1.0 + shift, std 1.0 | same | mean 0.0 + shift, std 1.5 |
| Loss | MSE without weighting | same | same |
| LoRA layers | q, k, v, output, w1, w2, w3 of all 34 blocks | same | same |
| LoRA start values | normal, std 1 / dim | same | same |
| LoRA precision in training | fp32 | same | bf16 |
| AdamW beta2 / epsilon / weight decay | 0.95 / 1e-15 / 0 | same | 0.999 / 1e-8 / 1e-4 |
| `max_grad_norm` | 1.0 | same | same |
| `lr_scheduler` / `lr_warmup_steps` | constant / 0 | same | same |
| `caption_dropout` | 0.1 | same | 0 |
| `resolution` | 1024 | same | same |
| `learning_rate` | 1e-4 | 1e-5 | 1e-4 |
| Images per step | 4 | 48 | 4 |
| `network_dim` / `network_alpha` | 32 / 32 | 256 / 256 | 16 / 4 |
| Training length | 16 epochs | 2500 steps | 500 steps |
| `ema_decay` | 0 | 0.999 | off |

The shift is 0.5 x ln(pixels / 512²) in all three. Dim 32, 16 epochs and the automatic buckets are choices of this trainer.
The official recipe trains square images.

On a small test model in fp32, loss and gradients match the official diffusers code to within rounding, with and without a
reference image. `adamw8bit` uses epsilon 1e-8, because it cannot work with 1e-15.

## Is it learning?

- **The loss curve says little.** It mostly shows which noise levels were drawn, so it stays noisy and looks flat even when
  training works. Values around 0.5 to 1.5 are normal.
- **Test the first saved LoRAs.** Set `save_every_n_epochs` to 1 or 2 and cancel after a few epochs. Images made with that LoRA
  must still look normal. Then turn on `resume` and let it continue.
- **Judge each epoch with several seeds.** Without a [training adapter](#training-adapter), single epochs vary a lot.
- **The trainer stops by itself** with an error if the LoRA weights diverge.

## Training adapter

Ideogram 4.6 dev is distilled to generate in 12 steps without CFG. Training slowly undoes that, so LoRAs trained without
help give broken faces and text at 12 steps, and only look right with CFG 3 and 48 steps. A training adapter prevents
this: it sits frozen under your LoRA while training and is not saved in it. Use your LoRA alone when generating.

Put an adapter into `models/loras` and select it as `training_adapter`. Two were tested:

| Adapter | Size | |
| --- | --- | --- |
| [Fizgig v2](https://huggingface.co/ShootTheSound/Fizgig-Ideogram-4.6-Training-Adapter) | 21 MB | **Recommended.** Tested on a full person LoRA |
| [ostris v1](https://huggingface.co/ostris/ideogram_4_training_adapter) | 212 MB | Works as well |

In a short test with 4 images, both kept backgrounds sharp and learned the subject faster than training without an
adapter, and neither was clearly better. Fizgig v2 is the recommendation because it was also tested on a full run and is
ten times smaller.

## Averaging epochs

The node **Ideogram 4.6 LoRA Average** combines several saved epochs of one training into one LoRA. It needs no GPU time
worth mentioning. With a training adapter, epochs are consistent enough that it is rarely needed. Without one, it evens out
epochs of uneven quality, but only a little.

1. In Windows Explorer, select the epochs, for example `-000021` to `-000032`, then Shift + right-click and *Copy as path*.
2. Paste them into `lora_files` and set `output_name`.
3. Queue it. The result is saved in `models/loras` unless you set `output_dir`.

`network_dim` 0 keeps the rank of the epochs. The console shows how much of the average that rank keeps.

## Good to know

- There are no sample images during training, and the text encoder is not trained.
- ComfyUI's `--use-ck-attention` changes the images Ideogram 4.6 generates. Training always uses PyTorch attention. If a
  LoRA looks off, compare without that flag.
- The LoRA file stores q, k and v as one layer of three times the rank, because ComfyUI fuses them. The effect is the same.
- ComfyUI's loss graph node fails with "float division by zero" if a run has only one step. The LoRA is already saved then.

## Development

The self-test needs a CUDA GPU but no model files. Run it in the `ComfyUI` folder of the portable version:

```
..\python_embeded\python.exe -s custom_nodes\ComfyUI-Ideogram-LoRA-Trainer\tests\test_trainer.py
```

## Licence

The code is licensed under [GPL-3.0](LICENSE), like ComfyUI. Ideogram 4.6 has
[its own licence](https://github.com/ideogram-oss/ideogram4.6/blob/main/model_licenses/LICENSE-IDEOGRAM-4-6-NON-COMMERCIAL).
