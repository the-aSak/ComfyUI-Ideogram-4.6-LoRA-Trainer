"""LoRA training loop for Ideogram 4.6 on ComfyUI's own model code.

Noise schedule, target and defaults follow diffusers' train_dreambooth_lora_ideogram4_6.py. There is deliberately
no autocast: Ideogram's forward is corrupted by it, so the inputs are cast to bf16 explicitly instead.
"""

import glob
import json
import logging
import math
import os
import random
import re
from concurrent.futures import ThreadPoolExecutor

import torch
import torch.nn as nn
import torch.nn.functional as F
from comfy_kitchen.tensor.int8 import _INT8_DEQUANT_DTYPE_TO_CODE
from safetensors import safe_open
from safetensors.torch import save_file
from tqdm.auto import tqdm

import comfy.ldm.modules.attention
import comfy.model_detection
import comfy.model_management
import comfy.ops
import comfy.utils
from comfy.ldm.ideogram4.model import Ideogram4Transformer2DModel

from .dataset import free_memory, load_cached

LORA_TARGETS = ("attention.qkv", "attention.o", "feed_forward.w1", "feed_forward.w2", "feed_forward.w3")


def _pytorch_attention(func, *args, **kwargs):
    # ComfyUI may be started with an inference-only backend such as --use-ck-attention
    return comfy.ldm.modules.attention.attention_pytorch(*args, **kwargs)


TRANSFORMER_OPTIONS = {"optimized_attention_override": _pytorch_attention}


class LoRALayer(nn.Module):
    def __init__(self, linear, rank, alpha, device, generator):
        super().__init__()
        out_features, in_features = linear.weight.shape
        down = torch.empty(rank, in_features)
        nn.init.kaiming_uniform_(down, a=math.sqrt(5), generator=generator)
        # fp32: small updates round away in bf16
        self.down = nn.Parameter(down.to(device))
        self.up = nn.Parameter(torch.zeros(out_features, rank, device=device))
        self.scale = alpha / rank

    def forward(self, x):
        return F.linear(F.linear(x, self.down.to(x.dtype)), self.up.to(x.dtype)) * self.scale


def attach_lora(linear, lora=None):
    """Replaces the forward of a bf16 or int8 ConvRot layer, lora=None only adds the int8 support."""
    def forward(x):
        weight = linear.weight
        if weight.dtype == torch.int8:
            weight = torch.ops.comfy_kitchen.dequantize_int8_convrot_weight_dtype(
                weight, linear.weight_scale, linear.convrot_groupsize, _INT8_DEQUANT_DTYPE_TO_CODE[x.dtype])
        out = F.linear(x, weight, linear.bias)
        return out if lora is None else out + lora(x)

    linear.forward = forward


class BlockSwapper:
    """Streams the frozen weights of some blocks through two GPU slots, loading the next one while one computes.

    The weights never change, so nothing is copied back. Swapped blocks are spread evenly over the model, which gives
    each transfer the compute time of the resident blocks in between.
    """

    def __init__(self, blocks, blocks_to_swap, device):
        count = len(blocks)
        self.swapped = [i * count // blocks_to_swap for i in range(blocks_to_swap)]
        self.order = self.swapped + self.swapped[::-1]  # forward, then backward
        self.position = 0
        self.params = {i: list(blocks[i].parameters()) for i in self.swapped}
        self.sources = {i: [p.data for p in ps] for i, ps in self.params.items()}
        for i, block in enumerate(blocks):
            if i not in self.params:
                block.to(device)
        slots = min(2, blocks_to_swap)
        self.slots = [[torch.empty_like(t, device=device) for t in self.sources[self.swapped[0]]] for _ in range(slots)]
        self.held = [None] * slots
        self.loads = [None] * slots
        self.last_use = [None] * slots
        if slots:
            self.stream = torch.cuda.Stream(device)
            self.pool = ThreadPoolExecutor(1)

    def _copy(self, index, slot):
        if self.last_use[slot] is not None:
            self.last_use[slot].synchronize()
        with torch.cuda.stream(self.stream):
            for source, target in zip(self.sources[index], self.slots[slot]):
                target.copy_(source)
        self.stream.synchronize()

    def _load(self, index, slot):
        self.held[slot] = index
        self.loads[slot] = self.pool.submit(self._copy, index, slot)

    def acquire(self, index):
        if index not in self.params:
            return
        if self.order[self.position] != index:
            raise RuntimeError(f"Block swap expected block {self.order[self.position]}, got {index}")
        if index not in self.held:
            self._load(index, 0)
        slot = self.held.index(index)
        self.loads[slot].result()
        for param, tensor in zip(self.params[index], self.slots[slot]):
            param.data = tensor
        self.position = (self.position + 1) % len(self.order)
        upcoming = self.order[self.position]
        if upcoming not in self.held:
            self._load(upcoming, 1 - slot)

    def release(self, index):
        if index in self.params:
            self.last_use[self.held.index(index)] = torch.cuda.current_stream().record_event()

    def close(self):
        if self.slots:
            self.pool.shutdown(wait=True)


class BlockCheckpoint(torch.autograd.Function):
    """Gradient checkpointing for one block that brackets its whole backward pass, so its weights can be swapped out after."""

    @staticmethod
    def forward(ctx, x, anchor, run, index, swapper, cpu_offload):
        ctx.run, ctx.index, ctx.swapper, ctx.device = run, index, swapper, x.device
        ctx.save_for_backward(x.cpu() if cpu_offload else x)
        swapper.acquire(index)
        out = run(x)
        swapper.release(index)
        return out

    @staticmethod
    def backward(ctx, grad):
        x = ctx.saved_tensors[0].to(ctx.device).detach().requires_grad_(True)
        ctx.swapper.acquire(ctx.index)
        with torch.enable_grad():
            out = ctx.run(x)
        torch.autograd.backward(out, grad)
        ctx.swapper.release(ctx.index)
        return x.grad, None, None, None, None, None


def load_transformer(path):
    """The bf16 or int8 model on the CPU, its weights memory-mapped from the file, without the cached text projection."""
    sd = {}
    with safe_open(path, framework="pt") as f:
        for key in f.keys():
            sd[key] = f.get_tensor(key)
    if "ref_latent_proj.weight" not in sd:
        raise ValueError(f"{os.path.basename(path)} is not an Ideogram 4.6 model")
    quantized = {}
    for key in [k for k in sd if k.endswith(".comfy_quant")]:
        quantized[key.removesuffix(".comfy_quant")] = json.loads(sd.pop(key).numpy().tobytes())
    convrot = all(q.get("format") == "int8_tensorwise" and q.get("convrot") for q in quantized.values())
    if sd["layers.0.attention.qkv.weight"].dtype != (torch.int8 if quantized else torch.bfloat16) or not convrot:
        raise ValueError(f"{os.path.basename(path)} has an unsupported format. Use ComfyUI's bf16 or int8_convrot file of Ideogram 4.6.")
    scales = {name: sd.pop(f"{name}.weight_scale") for name in quantized}
    sd = {k: v for k, v in sd.items() if not k.endswith(".comfy_attention.config")}  # selects an attention for inference
    config = comfy.model_detection.model_config_from_unet(sd, "").unet_config
    model = Ideogram4Transformer2DModel(**{**config, "dtype": torch.bfloat16}, device="meta", operations=comfy.ops.disable_weight_init)
    for name in ("llm_cond_norm", "llm_cond_proj"):
        setattr(model, name, nn.Identity())
        sd = {k: v for k, v in sd.items() if not k.startswith(name)}
    model.requires_grad_(False)  # before loading, int8 parameters cannot require gradients
    model.load_state_dict(sd, strict=True, assign=True)
    for name, config in quantized.items():
        linear = model.get_submodule(name)
        linear.weight_scale = nn.Parameter(scales[name], requires_grad=False)
        linear.convrot_groupsize = config["convrot_groupsize"]
        attach_lora(linear)
    return model


def prepare_model(model, rank, alpha, seed, blocks_to_swap, cpu_offload, device):
    """Adds LoRA, checkpointing and block swap. Returns ({module name: LoRALayer}, BlockSwapper)."""
    generator = torch.Generator().manual_seed(seed)
    loras = {}
    for i, block in enumerate(model.layers):
        for target in LORA_TARGETS:
            linear = block.get_submodule(target)
            loras[f"layers.{i}.{target}"] = lora = LoRALayer(linear, rank, alpha, device, generator)
            attach_lora(linear, lora)

    swapper = BlockSwapper(model.layers, blocks_to_swap, device)
    for name, child in model.named_children():
        if name != "layers":
            child.to(device)

    anchor = torch.zeros((), requires_grad=True)  # makes autograd record blocks whose input needs no gradient

    def checkpointed(index, block_forward):
        def forward(x, *args, **kwargs):
            return BlockCheckpoint.apply(x, anchor, lambda h: block_forward(h, *args, **kwargs), index, swapper, cpu_offload)
        return forward

    for i, block in enumerate(model.layers):
        block.forward = checkpointed(i, block.forward)
    return loras, swapper


def sample_sigmas(count, pixels, method, shift, generator):
    if method == "uniform":
        return torch.rand(count, generator=generator)
    normal = torch.randn(count, generator=generator)
    if method == "ideogram":
        return torch.sigmoid(normal + 1.0 + 0.5 * math.log(pixels / 512**2))
    sigmas = torch.sigmoid(normal)
    return sigmas * shift / (1 + (shift - 1) * sigmas)


def epoch_batches(items, batch_size, seed, epoch):
    """Shuffled batches of equally sized images. Depends only on its arguments, so a resumed run sees the same order."""
    rng = random.Random(f"{seed}-{epoch}")
    buckets = {}
    for item in items:
        buckets.setdefault(item["size"], []).append(item)
    batches = []
    for bucket in buckets.values():
        rng.shuffle(bucket)
        batches += [bucket[i:i + batch_size] for i in range(0, len(bucket), batch_size)]
    rng.shuffle(batches)
    return batches


def load_batch(batch, empty_text, caption_dropout, generator):
    latents = torch.cat([load_cached(item["latent"]) for item in batch])
    drop = torch.rand(len(batch), generator=generator) < caption_dropout
    texts = [load_cached(empty_text if d else item["text"])[0] for item, d in zip(batch, drop)]
    lengths = [len(t) for t in texts]
    mask = None
    if min(lengths) != max(lengths):
        mask = (torch.arange(max(lengths))[None] < torch.tensor(lengths)[:, None]).long()
    return latents, nn.utils.rnn.pad_sequence(texts, batch_first=True), mask


def compute_loss(model, latents, text, mask, timestep_sampling, shift, generator, device):
    noise = torch.randn(latents.shape, generator=generator).to(device)
    sigmas = sample_sigmas(len(latents), latents.shape[-2] * latents.shape[-1] * 256, timestep_sampling, shift, generator).to(device)
    latents = latents.to(device, torch.float32)
    noisy = torch.lerp(latents, noise, sigmas.view(-1, 1, 1, 1))
    prediction = model(noisy.to(torch.bfloat16), sigmas, context=text.to(device, torch.bfloat16),
                       attention_mask=None if mask is None else mask.to(device), transformer_options=TRANSFORMER_OPTIONS)
    return F.mse_loss(prediction.float(), noise - latents)  # ComfyUI's sign: noise - data


def create_optimizer(name, params, lr):
    if name == "adamw8bit":
        try:
            import bitsandbytes
        except ImportError:
            raise ImportError("adamw8bit needs bitsandbytes in ComfyUI's Python: python_embeded\\python.exe -m pip install bitsandbytes") from None
        return bitsandbytes.optim.AdamW8bit(params, lr=lr)
    return torch.optim.AdamW(params, lr=lr, fused=True)


def lr_factor(step, total_steps, scheduler, warmup_steps):
    if step < warmup_steps:
        return (step + 1) / warmup_steps
    if scheduler == "cosine":
        return 0.5 * (1 + math.cos(math.pi * (step - warmup_steps) / max(1, total_steps - warmup_steps)))
    return 1.0


def save_lora(loras, path, alpha, metadata):
    sd = {}
    for name, lora in loras.items():
        prefix = f"diffusion_model.{name}"
        sd[f"{prefix}.lora_down.weight"] = lora.down.detach().to("cpu", torch.bfloat16)
        sd[f"{prefix}.lora_up.weight"] = lora.up.detach().to("cpu", torch.bfloat16)
        sd[f"{prefix}.alpha"] = torch.tensor(float(alpha))
    save_file(sd, path + ".tmp", metadata={k: str(v) for k, v in metadata.items()})
    os.replace(path + ".tmp", path)
    logging.info(f"[Ideogram LoRA] Saved {path}")


def save_state(path, loras, optimizer, step, settings, losses):
    state = {"loras": {k: v.state_dict() for k, v in loras.items()}, "optimizer": optimizer.state_dict(),
             "step": step, "settings": settings, "losses": losses}
    torch.save(state, path + ".tmp")
    os.replace(path + ".tmp", path)
    logging.info(f"[Ideogram LoRA] Saved training state at step {step}: {path}")


def load_state(path, loras, optimizer, settings):
    state = torch.load(path, map_location="cpu", weights_only=True)
    changed = {k: (state["settings"].get(k), v) for k, v in settings.items() if state["settings"].get(k) != v}
    if changed:
        raise ValueError("Cannot resume, these settings differ from the saved state (saved, now): " + json.dumps(changed))
    for name, lora in loras.items():
        lora.load_state_dict(state["loras"][name])
    optimizer.load_state_dict(state["optimizer"])
    return state["step"], state["losses"]


def train(*args, **kwargs):
    """Returns (path of the final LoRA, list of losses per optimizer step)."""
    free_memory()
    try:
        return _train(*args, **kwargs)
    finally:
        # Out here the locals of _train are gone, so the model and its last graph can really be freed
        free_memory()


def _train(dataset, output_dir, output_name, *, blocks_to_swap, network_dim, network_alpha, learning_rate,
          optimizer_type, max_train_epochs, save_every_n_epochs, batch_size, gradient_accumulation_steps, timestep_sampling,
          discrete_flow_shift, lr_scheduler, lr_warmup_steps, max_grad_norm, caption_dropout, seed, save_state_enabled,
          resume, checkpoint_cpu_offload):
    if not output_name or re.search(r'[<>:"/\\|?*]', output_name):
        raise ValueError("output_name must be a plain file name without a path")
    os.makedirs(output_dir, exist_ok=True)
    base_path = os.path.join(output_dir, output_name)
    state_path = base_path + ".state"
    resuming = resume and os.path.isfile(state_path)
    if not resuming:
        existing = [p for p in [base_path + ".safetensors", state_path] if os.path.isfile(p)]
        existing += glob.glob(glob.escape(base_path) + "-[0-9][0-9][0-9][0-9][0-9][0-9].safetensors")
        if existing:
            raise ValueError(f"{existing[0]} already exists. Choose another output_name, or enable resume to continue from its state.")

    items = dataset["items"]
    steps_per_epoch = math.ceil(len(epoch_batches(items, batch_size, seed, 0)) / gradient_accumulation_steps)
    total_steps = steps_per_epoch * max_train_epochs
    # Everything that decides which images a given step trains on, or the shape of the saved tensors
    settings = {"network_dim": network_dim, "network_alpha": network_alpha, "optimizer": optimizer_type, "seed": seed,
                "images": len(items), "batch_size": batch_size, "gradient_accumulation_steps": gradient_accumulation_steps}
    metadata = {"format": "pt", "base_model": os.path.basename(dataset["dit_path"]), "ss_network_dim": network_dim,
                "ss_network_alpha": network_alpha, "ss_learning_rate": learning_rate, "ss_seed": seed,
                "ss_timestep_sampling": timestep_sampling}

    device = comfy.model_management.get_torch_device()
    torch.cuda.reset_peak_memory_stats(device)
    swapper = None
    comfy.model_management.in_training = True
    try:
        model = load_transformer(dataset["dit_path"])
        loras, swapper = prepare_model(model, network_dim, network_alpha, seed, blocks_to_swap, checkpoint_cpu_offload, device)
        params = [p for lora in loras.values() for p in lora.parameters()]
        optimizer = create_optimizer(optimizer_type, params, learning_rate)
        step, losses = load_state(state_path, loras, optimizer, settings) if resuming else (0, [])
        if step >= total_steps:
            raise ValueError(f"The saved state is already at step {step} of {total_steps}. Increase max_train_epochs to continue.")
        logging.info(f"[Ideogram LoRA] {len(items)} images and {steps_per_epoch} steps per epoch, {total_steps} steps in total, starting at {step}")

        ui_progress = comfy.utils.ProgressBar(total_steps)
        progress = tqdm(total=total_steps, initial=step, desc="Training LoRA", smoothing=0.05)
        first_step = step
        try:
            while step < total_steps:
                comfy.model_management.throw_exception_if_processing_interrupted()
                epoch, step_in_epoch = divmod(step, steps_per_epoch)
                start = step_in_epoch * gradient_accumulation_steps
                batches = epoch_batches(items, batch_size, seed, epoch)[start:start + gradient_accumulation_steps]
                # Seeded per step, so a resumed run continues with the noise it would have had
                generator = torch.Generator().manual_seed((seed * 1_000_003 + step) % 2**63)
                loss_sum = 0.0
                for batch in batches:
                    latents, text, mask = load_batch(batch, dataset["empty"], caption_dropout, generator)
                    loss = compute_loss(model, latents, text, mask, timestep_sampling, discrete_flow_shift, generator, device) / len(batches)
                    loss.backward()
                    loss_sum += loss.item()
                if not math.isfinite(loss_sum):
                    raise RuntimeError(f"Loss is {loss_sum} at step {step + 1}, stopping before it damages the LoRA")
                if max_grad_norm > 0:
                    nn.utils.clip_grad_norm_(params, max_grad_norm)
                for group in optimizer.param_groups:
                    group["lr"] = learning_rate * lr_factor(step, total_steps, lr_scheduler, lr_warmup_steps)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1
                losses.append(loss_sum)
                progress.update(1)
                progress.set_postfix(loss=f"{sum(losses[-50:]) / len(losses[-50:]):.4f}", epoch=epoch + 1)
                ui_progress.update_absolute(step, total_steps)
                if step == first_step + 2:  # the optimizer state exists only from the second step on
                    logging.info(f"[Ideogram LoRA] Peak VRAM: {torch.cuda.max_memory_allocated(device) / 1024**3:.2f} GB "
                                 f"({torch.cuda.max_memory_reserved(device) / 1024**3:.2f} GB reserved)")

                if step % steps_per_epoch == 0:
                    done = step // steps_per_epoch
                    last = step == total_steps
                    if last or done % save_every_n_epochs == 0:
                        path = f"{base_path}.safetensors" if last else f"{base_path}-{done:06d}.safetensors"
                        save_lora(loras, path, network_alpha, {**metadata, "ss_epoch": done, "ss_steps": step})
                        if save_state_enabled:
                            save_state(state_path, loras, optimizer, step, settings, losses)
        except comfy.model_management.InterruptProcessingException:
            # Cancelling never happens inside optimizer.step(), so the weights are those of the last finished step
            if save_state_enabled and step > first_step:
                save_state(state_path, loras, optimizer, step, settings, losses)
            raise
        finally:
            progress.close()
        return f"{base_path}.safetensors", losses
    finally:
        comfy.model_management.in_training = False
        if swapper is not None:
            swapper.close()
