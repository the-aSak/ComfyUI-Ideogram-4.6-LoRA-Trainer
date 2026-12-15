"""LoRA training loop for Ideogram 4.6 on ComfyUI's own model code.

Schedule, target, optimizer and LoRA layers follow Ideogram's own recipe (ideogram-oss/ideogram4.6, examples/lora_training)
for diffusers' train_dreambooth_lora_ideogram4_6.py. The README lists every default and its source. There is deliberately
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
from safetensors.torch import load_file, save_file
from tqdm.auto import tqdm

import comfy.ldm.modules.attention
import comfy.lora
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
    """LoRA on one layer, or with parts=3 separate ones for the q, k and v that ComfyUI fuses into one layer."""
    def __init__(self, linear, rank, alpha, device, generator, parts=1):
        super().__init__()
        out_features, in_features = linear.weight.shape
        down = torch.randn(parts * rank, in_features, generator=generator) / rank  # peft's "gaussian" init
        # fp32: small updates round away in bf16
        self.down = nn.Parameter(down.to(device))
        self.up = nn.Parameter(torch.zeros(out_features, rank, device=device))
        self.scale = alpha / rank
        self.parts = parts

    def forward(self, x):
        hidden = F.linear(x, self.down.to(x.dtype)).chunk(self.parts, dim=-1)
        ups = self.up.to(x.dtype).chunk(self.parts)
        return torch.cat([F.linear(h, up) for h, up in zip(hidden, ups)], dim=-1) * self.scale


def attach_lora(linear, lora=None, adapter=None):
    """Replaces the forward of a bf16 or int8 ConvRot layer, lora=None only adds the int8 support.

    adapter is a frozen (down, up, scale) under the trained LoRA, such as a training adapter for the distilled model.
    """
    def forward(x):
        weight = linear.weight
        if weight.dtype == torch.int8:
            weight = torch.ops.comfy_kitchen.dequantize_int8_convrot_weight_dtype(
                weight, linear.weight_scale, linear.convrot_groupsize, _INT8_DEQUANT_DTYPE_TO_CODE[x.dtype])
        out = F.linear(x, weight, linear.bias)
        if adapter is not None:
            down, up, scale = adapter
            out = out + F.linear(F.linear(x, down), up) * scale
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


def load_adapter(path, model, device):
    """{module name: (down, up, scale)} of a LoRA file in any of the key formats ComfyUI's LoRA loader reads."""
    key_map = {}
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            for key in (f"diffusion_model.{name}", f"lora_unet_{name.replace('.', '_')}", f"transformer.{name}"):
                key_map[key] = name
    sd = load_file(path)
    patches = comfy.lora.load_lora(sd, key_map, log_missing=False)
    layers = {k.rsplit(".", 2)[0] for k in sd if k.endswith((".lora_down.weight", ".lora_A.weight"))}
    if not layers or len(patches) != len(layers):
        raise ValueError(f"{os.path.basename(path)} does not fit Ideogram 4.6: {len(layers) - len(patches)} of its {len(layers)} layers are unknown")
    adapter = {}
    for name, patch in patches.items():
        up, down, alpha = patch.weights[:3]
        scale = alpha / down.shape[0] if alpha is not None else 1.0
        adapter[name] = (down.to(device, torch.bfloat16), up.to(device, torch.bfloat16), scale)
    logging.info(f"[Ideogram LoRA] Training adapter {os.path.basename(path)} on {len(adapter)} layers, it is not saved with the LoRA")
    return adapter


def prepare_model(model, rank, alpha, seed, blocks_to_swap, cpu_offload, device, adapter=None):
    """Adds LoRA, the frozen adapter, checkpointing and block swap. Returns ({module name: LoRALayer}, BlockSwapper)."""
    generator = torch.Generator().manual_seed(seed)
    adapter = dict(adapter or {})
    loras = {}
    for i, block in enumerate(model.layers):
        for target in LORA_TARGETS:
            linear = block.get_submodule(target)
            loras[f"layers.{i}.{target}"] = lora = LoRALayer(linear, rank, alpha, device, generator, parts=3 if target == "attention.qkv" else 1)
            attach_lora(linear, lora, adapter.pop(f"layers.{i}.{target}", None))
    for name, layer in adapter.items():
        attach_lora(model.get_submodule(name), None, layer)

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


def split_batch(batch, caption_dropout, generator):
    """[(items, dropped)], one entry per forward. Dropped samples lose their caption and reference."""
    drop = (torch.rand(len(batch), generator=generator) < caption_dropout).tolist()
    if batch[0].get("reference"):
        # One by one: the model places references after the padded caption, so a shorter caption would shift its reference
        return [([item], dropped) for item, dropped in zip(batch, drop)]
    groups = [([item for item, d in zip(batch, drop) if d == dropped], dropped) for dropped in (False, True)]
    return [group for group in groups if group[0]]


def load_batch(batch, empty_text):
    """(latents, text, mask, reference), with empty_text instead of caption and reference if it is given."""
    latents = torch.cat([load_cached(item["latent"]) for item in batch])
    reference = load_cached(batch[0]["reference"]) if empty_text is None and batch[0].get("reference") else None
    texts = [load_cached(empty_text or item["text"])[0] for item in batch]
    lengths = [len(t) for t in texts]
    mask = None
    if min(lengths) != max(lengths):
        mask = (torch.arange(max(lengths))[None] < torch.tensor(lengths)[:, None]).long()
    return latents, nn.utils.rnn.pad_sequence(texts, batch_first=True), mask, reference


def compute_loss(model, latents, text, mask, reference, timestep_sampling, shift, generator, device):
    noise = torch.randn(latents.shape, generator=generator).to(device)
    sigmas = sample_sigmas(len(latents), latents.shape[-2] * latents.shape[-1] * 256, timestep_sampling, shift, generator).to(device)
    latents = latents.to(device, torch.float32)
    noisy = torch.lerp(latents, noise, sigmas.view(-1, 1, 1, 1))
    prediction = model(noisy.to(torch.bfloat16), sigmas, context=text.to(device, torch.bfloat16),
                       attention_mask=None if mask is None else mask.to(device), transformer_options=TRANSFORMER_OPTIONS,
                       ref_latents=None if reference is None else [reference.to(device, torch.bfloat16)])
    return F.mse_loss(prediction.float(), noise - latents)  # ComfyUI's sign: noise - data


ADAMW = {"betas": (0.9, 0.95), "eps": 1e-15, "weight_decay": 0.0}


def create_optimizer(name, params, lr):
    if name == "adamw8bit":
        try:
            import bitsandbytes
        except ImportError:
            raise ImportError("adamw8bit needs bitsandbytes in ComfyUI's Python: python_embeded\\python.exe -m pip install bitsandbytes") from None
        return bitsandbytes.optim.AdamW8bit(params, lr=lr, **{**ADAMW, "eps": 1e-8})  # small moments are stored as 0, dividing them by 1e-15 wrecks the LoRA
    return torch.optim.AdamW(params, lr=lr, fused=True, **ADAMW)


def check_weights(loras, step, learning_rate):
    """Stops a run whose optimizer has diverged. The loss alone hides that, it stays near 1 to 2."""
    largest = max(torch._foreach_norm([lora.up.detach() for lora in loras.values()], float("inf"))).item()
    # Adam moves a weight by about the learning rate per step at most, and "up" starts at zero
    if not largest <= 1 + 2 * learning_rate * step:
        raise RuntimeError(f"The LoRA weights have diverged at step {step} (largest value {largest:.3g}), so it would only produce "
                           "noise. Nothing was saved for this step. Start again with a lower learning_rate or with optimizer adamw. "
                           "Do not resume from this run's state if it was trained with adamw8bit before v0.2.2.")


def lr_factor(step, total_steps, scheduler, warmup_steps):
    if step < warmup_steps:
        return (step + 1) / warmup_steps
    if scheduler == "cosine":
        return 0.5 * (1 + math.cos(math.pi * (step - warmup_steps) / max(1, total_steps - warmup_steps)))
    return 1.0


@torch.no_grad()
def update_ema(ema, loras, decay):
    """Moving average of the LoRA weights, kept in RAM. Starts from the weights after the first step, without warmup."""
    for name, lora in loras.items():
        for key, param in lora.named_parameters():
            param, key = param.detach().to("cpu", copy=True), f"{name}.{key}"
            ema[key] = ema[key].lerp_(param, 1 - decay) if key in ema else param


def save_lora(loras, path, alpha, metadata, ema=None):
    sd = {}
    for name, lora in loras.items():
        prefix = f"diffusion_model.{name}"
        down, up = (ema[f"{name}.down"], ema[f"{name}.up"]) if ema else (lora.down.detach(), lora.up.detach())
        # ComfyUI only knows the fused qkv. Its exact equivalent is one LoRA of 3x the rank with a block-diagonal up
        up = torch.block_diag(*up.chunk(lora.parts))
        sd[f"{prefix}.lora_down.weight"] = down.to("cpu", torch.bfloat16)
        sd[f"{prefix}.lora_up.weight"] = up.to("cpu", torch.bfloat16)
        sd[f"{prefix}.alpha"] = torch.tensor(float(alpha * lora.parts))
    save_file(sd, path + ".tmp", metadata={k: str(v) for k, v in metadata.items()})
    os.replace(path + ".tmp", path)
    logging.info(f"[Ideogram LoRA] Saved {path}")


def save_state(path, loras, optimizer, ema, step, settings, losses):
    state = {"loras": {k: v.state_dict() for k, v in loras.items()}, "optimizer": optimizer.state_dict(), "ema": ema,
             "step": step, "settings": settings, "losses": losses}
    torch.save(state, path + ".tmp")
    os.replace(path + ".tmp", path)
    logging.info(f"[Ideogram LoRA] Saved training state at step {step}: {path}")


def restore_state(state, loras, optimizer, optimizer_type, steps_per_epoch):
    """Loads the weights and returns the step to continue at."""
    for name, lora in loras.items():
        lora.load_state_dict(state["loras"][name])
    saved = state["settings"]
    if saved["optimizer"] == optimizer_type:
        optimizer.load_state_dict(state["optimizer"])
    else:
        logging.warning(f"[Ideogram LoRA] The state was trained with {saved['optimizer']}, {optimizer_type} starts without its momentum")
    # Another number of images or images per step changes the steps per epoch: keep the epochs that are done
    return state["step"] * steps_per_epoch // saved["steps_per_epoch"]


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
          discrete_flow_shift, lr_scheduler, lr_warmup_steps, max_grad_norm, caption_dropout, ema_decay, seed, save_state_enabled,
          resume, state_file, checkpoint_cpu_offload, training_adapter=""):
    if not output_name or re.search(r'[<>:"/\\|?*]', output_name):
        raise ValueError("output_name must be a plain file name without a path")
    os.makedirs(output_dir, exist_ok=True)
    base_path = os.path.join(output_dir, output_name)
    state_path = base_path + ".state"
    load_path = (state_file or state_path) if resume else None
    if load_path and not os.path.isfile(load_path):
        raise ValueError(f"resume is on, but there is no training state at {load_path}. Check state_file, or output_name and output_dir if it is empty, or turn resume off to start a new training.")
    if not load_path or os.path.abspath(load_path) != os.path.abspath(state_path):  # only a run's own state may go on writing its files
        existing = [p for p in [base_path + ".safetensors", state_path] if os.path.isfile(p)]
        existing += glob.glob(glob.escape(base_path) + "-[0-9][0-9][0-9][0-9][0-9][0-9].safetensors")
        if existing:
            raise ValueError(f"{existing[0]} already exists. Choose another output_name, or turn on resume without a state_file to continue that training.")

    state = None
    if load_path:
        state = torch.load(load_path, map_location="cpu", weights_only=True)
        saved = state["settings"]
        # They are the shape and scale of the trained weights, so they cannot change halfway
        if (saved["network_dim"], saved["network_alpha"]) != (network_dim, network_alpha):
            network_dim, network_alpha = saved["network_dim"], saved["network_alpha"]
            logging.warning(f"[Ideogram LoRA] Continuing with dim {network_dim} and alpha {network_alpha} of the saved state")

    items = dataset["items"]
    steps_per_epoch = math.ceil(len(epoch_batches(items, batch_size, seed, 0)) / gradient_accumulation_steps)
    total_steps = steps_per_epoch * max_train_epochs
    settings = {"network_dim": network_dim, "network_alpha": network_alpha, "optimizer": optimizer_type, "steps_per_epoch": steps_per_epoch}
    metadata = {"format": "pt", "base_model": os.path.basename(dataset["dit_path"]), "ss_network_dim": network_dim,
                "ss_network_alpha": network_alpha, "ss_learning_rate": learning_rate, "ss_seed": seed,
                "ss_timestep_sampling": timestep_sampling, "training_adapter": os.path.basename(training_adapter)}

    device = comfy.model_management.get_torch_device()
    torch.cuda.reset_peak_memory_stats(device)
    swapper = None
    comfy.model_management.in_training = True
    try:
        model = load_transformer(dataset["dit_path"])
        adapter = load_adapter(training_adapter, model, device) if training_adapter else None
        loras, swapper = prepare_model(model, network_dim, network_alpha, seed, blocks_to_swap, checkpoint_cpu_offload, device, adapter)
        params = [p for lora in loras.values() for p in lora.parameters()]
        optimizer = create_optimizer(optimizer_type, params, learning_rate)
        step, losses, ema = 0, [], {}
        if state:
            step, losses = restore_state(state, loras, optimizer, optimizer_type, steps_per_epoch), state["losses"]
            ema = state["ema"] if ema_decay > 0 else {}
            state = None  # frees its RAM
        if step >= total_steps:
            raise ValueError(f"The saved state already has {step // steps_per_epoch} epochs. max_train_epochs is the total including them, so set it higher to continue.")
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
                    for group, dropped in split_batch(batch, caption_dropout, generator):
                        inputs = load_batch(group, dataset["empty"] if dropped else None)
                        loss = compute_loss(model, *inputs, timestep_sampling, discrete_flow_shift, generator, device)
                        loss = loss * len(group) / len(batch) / len(batches)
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
                if ema_decay > 0:
                    update_ema(ema, loras, ema_decay)
                step += 1
                check_weights(loras, step, learning_rate)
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
                        info = {**metadata, "ss_epoch": done, "ss_steps": step}
                        save_lora(loras, path, network_alpha, info)
                        if ema:
                            save_lora(loras, path.removesuffix(".safetensors") + "-ema.safetensors", network_alpha, info, ema)
                        if save_state_enabled:
                            save_state(state_path, loras, optimizer, ema, step, settings, losses)
        except comfy.model_management.InterruptProcessingException:
            # Cancelling never happens inside optimizer.step(), so the weights are those of the last finished step
            if save_state_enabled and step > first_step:
                save_state(state_path, loras, optimizer, ema, step, settings, losses)
            raise
        finally:
            progress.close()
        return f"{base_path}.safetensors", losses
    finally:
        comfy.model_management.in_training = False
        if swapper is not None:
            swapper.close()
