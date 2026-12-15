import hashlib
import os

import torch
from typing_extensions import override

import folder_paths
from comfy_api.latest import ComfyExtension, io

from .average import average_loras, parse_paths
from .dataset import find_images, find_references, prepare_dataset
from .trainer import train

Dataset = io.Custom("IDEOGRAM46_DATASET")


class Ideogram46LoraDataset(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="Ideogram46LoraDataset",
            display_name="Ideogram 4.6 LoRA Dataset",
            category="model/training/ideogram 4.6",
            description="Encodes a folder of images and captions once and caches the result in a subfolder of it. The text encoder and VAE are unloaded again before training starts.",
            inputs=[
                io.String.Input("image_dir", tooltip="Folder with images (.png, .jpg, .jpeg, .webp or .bmp, also mixed) and one caption file of the same name per image."),
                io.Combo.Input("caption_extension", options=[".txt", ".desc", ".caption", ".json"], tooltip="Plain text or Ideogram's JSON captions, which the model was trained on."),
                io.Int.Input("resolution", default=1024, min=256, max=2048, step=32, tooltip="Images keep their aspect ratio and are scaled to about resolution x resolution pixels."),
                io.Int.Input("num_repeats", default=1, min=1, max=1000, tooltip="How often each image is used per epoch."),
                io.Boolean.Input("bucket_no_upscale", default=False, tooltip="Train images smaller than the resolution at their own size."),
                io.Combo.Input("diffusion_model", options=folder_paths.get_filename_list("diffusion_models"), tooltip="Ideogram 4.6 dev as bf16 or int8_convrot. The training node uses this model too. int8_convrot needs half the memory."),
                io.Combo.Input("text_encoder", options=folder_paths.get_filename_list("text_encoders"), tooltip="Qwen3-VL-8B"),
                io.Combo.Input("vae", options=folder_paths.get_filename_list("vae"), tooltip="FLUX.2 VAE"),
                io.String.Input("reference_dir", default="", tooltip="Empty for normal training. For edit training: folder with the input image of each pair, same file name as the target in image_dir. The captions are then the edit instructions."),
            ],
            outputs=[Dataset.Output(display_name="dataset")],
        )

    @classmethod
    def fingerprint_inputs(cls, image_dir, caption_extension, reference_dir, **kwargs):
        digest = hashlib.sha256()
        pairs = find_images(image_dir, caption_extension)
        references = [(path, "") for path in find_references(pairs, reference_dir.strip())] if reference_dir.strip() else []
        for path, caption in pairs + references:
            digest.update(f"{path}|{os.stat(path).st_mtime_ns}|{caption}".encode())
        return digest.hexdigest()

    @classmethod
    def execute(cls, image_dir, caption_extension, resolution, num_repeats, bucket_no_upscale, diffusion_model, text_encoder, vae, reference_dir):
        return io.NodeOutput(prepare_dataset(
            image_dir, caption_extension, reference_dir.strip(), resolution, num_repeats, bucket_no_upscale,
            folder_paths.get_full_path_or_raise("diffusion_models", diffusion_model),
            folder_paths.get_full_path_or_raise("text_encoders", text_encoder),
            folder_paths.get_full_path_or_raise("vae", vae),
        ))


class Ideogram46LoraTrain(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="Ideogram46LoraTrain",
            display_name="Ideogram 4.6 LoRA Train",
            category="model/training/ideogram 4.6",
            description="Trains a LoRA and saves it every few epochs. Cancelling the queue keeps the progress, resume continues it.",
            is_output_node=True,
            inputs=[
                Dataset.Input("dataset"),
                io.String.Input("output_name", default="my_ideogram_lora"),
                io.String.Input("output_dir", default="", tooltip="Empty: ComfyUI's models/loras folder."),
                io.Int.Input("network_dim", default=32, min=1, max=512, tooltip="LoRA rank of each layer. The official example for one GPU uses 16, Ideogram's own recipe 256."),
                io.Float.Input("network_alpha", default=32, min=0.01, max=512, step=0.01, tooltip="The LoRA is scaled by alpha / dim."),
                io.Int.Input("max_train_epochs", default=16, min=1, max=100000, tooltip="TOTAL number of epochs, also with resume. Unlike in many other trainers it is not added to the epochs already trained: 20 trained and 24 set here means 4 more, not 24 more."),
                io.Int.Input("save_every_n_epochs", default=2, min=1, max=100000),
                io.Float.Input("learning_rate", default=1e-4, min=1e-8, max=1.0, step=1e-8, tooltip="1e-4 is the official example for 4 images per step, 1e-5 Ideogram's recipe for 48 images per step at dim 256."),
                io.Combo.Input("optimizer", options=["adamw", "adamw8bit"], tooltip="adamw8bit saves about 0.5 GB VRAM at dim 32 and needs bitsandbytes."),
                io.Int.Input("blocks_to_swap", default=20, min=0, max=34, tooltip="Number of the 34 blocks kept in RAM. Each saves about 0.5 GB VRAM with bf16 and 0.27 GB with int8."),
                io.Int.Input("batch_size", default=1, min=1, max=64),
                io.Int.Input("gradient_accumulation_steps", default=4, min=1, max=1024, tooltip="Images per optimizer step, times batch_size. An epoch takes the same time, but has fewer steps. 4 is the official example for one GPU, Ideogram itself uses 48 images per step."),
                io.Combo.Input("timestep_sampling", options=["ideogram", "shift", "uniform"], tooltip="ideogram: the official schedule, which shifts with the resolution. shift: uses discrete_flow_shift."),
                io.Float.Input("discrete_flow_shift", default=2.5, min=0.01, max=100, step=0.01, tooltip="Only used by timestep_sampling shift."),
                io.Combo.Input("lr_scheduler", options=["constant", "cosine"]),
                io.Int.Input("lr_warmup_steps", default=0, min=0, max=100000),
                io.Float.Input("max_grad_norm", default=1.0, min=0.0, max=100.0, step=0.01, tooltip="0 turns gradient clipping off."),
                io.Float.Input("caption_dropout", default=0.1, min=0.0, max=1.0, step=0.01, tooltip="Share of images trained without caption and reference, so the LoRA also works with CFG above 1. 0.1 is Ideogram's recipe."),
                io.Float.Input("ema_decay", default=0.0, min=0.0, max=0.9999, step=0.0001, round=False, tooltip="Above 0 also saves a moving average of the LoRA as <name>-ema. Ideogram's recipe uses 0.999 with 2500 steps. In runs below about 2000 steps that average lags far behind. It does not change the normal LoRA."),
                # Not named "seed": the frontend would add a widget that randomizes it after each run, which breaks resuming
                io.Int.Input("training_seed", default=42, min=0, max=2**32 - 1),
                io.Boolean.Input("save_state", default=True, tooltip="Saves the latest optimizer state with each LoRA and when cancelled. Needed for resume."),
                io.Boolean.Input("resume", default=False, tooltip="Continue a training: from state_file, or if that is empty from <output_name>.state in output_dir. Dim and alpha are then taken from the state. max_train_epochs must be higher than the epochs already trained, it is the total."),
                io.Boolean.Input("checkpoint_cpu_offload", default=False, tooltip="Keeps the activations between blocks in RAM. Saves about 0.9 GB VRAM at 1024 px, slightly slower."),
                io.String.Input("state_file", default="", tooltip="Only used with resume: full path of a .state file to continue from. Empty: <output_name>.state in output_dir."),
                io.Combo.Input("training_adapter", options=["none"] + folder_paths.get_filename_list("loras"), default="none", tooltip="A training adapter from models/loras keeps the LoRA working at 12 steps without CFG. It sits under the LoRA while training and is not saved in it. Recommended for Ideogram 4.6 dev."),
            ],
            outputs=[
                io.String.Output(display_name="lora_path"),
                io.Custom("LOSS_MAP").Output(display_name="loss_map", tooltip="For ComfyUI's Plot Loss Graph node"),
            ],
        )

    @classmethod
    def execute(cls, dataset, output_name, output_dir, optimizer, training_seed, save_state, state_file, training_adapter, **settings):
        # ComfyUI runs nodes in inference mode, whose tensors cannot be trained on
        with torch.inference_mode(False), torch.enable_grad():
            path, losses = train(
                dataset, output_dir.strip() or folder_paths.get_folder_paths("loras")[0], output_name.strip(),
                optimizer_type=optimizer, seed=training_seed, save_state_enabled=save_state,
                state_file=state_file.strip().strip('"'), **settings,
                training_adapter="" if training_adapter == "none" else folder_paths.get_full_path_or_raise("loras", training_adapter),
            )
        return io.NodeOutput(path, {"loss": losses})


class Ideogram46LoraAverage(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="Ideogram46LoraAverage",
            display_name="Ideogram 4.6 LoRA Average",
            category="model/training/ideogram 4.6",
            description="Averages several saved epochs of one training into one LoRA. That evens out how much single epochs differ.",
            is_output_node=True,
            inputs=[
                io.String.Input("lora_files", multiline=True, default="", tooltip="Full paths of the LoRAs, one per line. In Windows Explorer: select the files, then Shift + right-click, Copy as path."),
                io.String.Input("output_name", default="my_ideogram_lora_average"),
                io.String.Input("output_dir", default="", tooltip="Empty: ComfyUI's models/loras folder."),
                io.Int.Input("network_dim", default=0, min=0, max=1024, tooltip="Rank of the result. 0 keeps the rank of the averaged LoRAs. Higher keeps more of the average, but makes the file bigger."),
            ],
            outputs=[io.String.Output(display_name="lora_path")],
        )

    @classmethod
    def execute(cls, lora_files, output_name, output_dir, network_dim):
        output_dir = output_dir.strip() or folder_paths.get_folder_paths("loras")[0]
        os.makedirs(output_dir, exist_ok=True)
        path = os.path.join(output_dir, output_name.strip().removesuffix(".safetensors") + ".safetensors")
        return io.NodeOutput(average_loras(parse_paths(lora_files), path, network_dim))


class IdeogramLoraTrainerExtension(ComfyExtension):
    @override
    async def get_node_list(self):
        return [Ideogram46LoraDataset, Ideogram46LoraTrain, Ideogram46LoraAverage]


async def comfy_entrypoint():
    return IdeogramLoraTrainerExtension()
