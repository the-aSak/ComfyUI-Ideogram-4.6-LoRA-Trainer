"""Needs a CUDA GPU (a few hundred MB) but no model files. From the ComfyUI folder:

    ..\\python_embeded\\python.exe -s custom_nodes\\ComfyUI-Ideogram-LoRA-Trainer\\tests\\test_trainer.py
"""

import importlib
import os
import sys
import tempfile
from pathlib import Path

PACK = Path(__file__).resolve().parent.parent
COMFY = PACK.parent.parent
sys.path[:0] = [str(COMFY), str(PACK.parent)]
sys.argv = sys.argv[:1]

import json

import comfy_kitchen
import torch
from PIL import Image
from safetensors.torch import load_file, save_file

import comfy.lora
import comfy.model_management
import comfy.ops
from comfy.ldm.ideogram4.model import Ideogram4Transformer2DModel

trainer = importlib.import_module(f"{PACK.name}.trainer")
dataset = importlib.import_module(f"{PACK.name}.dataset")

WIDTH, LAYERS = 4608, 5  # head size and head count are fixed by ComfyUI's model config
DEVICE = torch.device("cuda")


def tiny_model(path):
    """A real Ideogram 4.6 state dict with few layers and a narrow feed-forward."""
    model = Ideogram4Transformer2DModel(num_layers=LAYERS, intermediate_size=256, ref_in_channels=512, llm_features_dim=32,
                                        dtype=torch.bfloat16, device="cpu", operations=comfy.ops.disable_weight_init)
    generator = torch.Generator().manual_seed(0)
    sd = {k: (torch.randn(v.shape, generator=generator) * 0.02 if v.ndim > 1 else torch.ones(v.shape)).to(v.dtype)
          for k, v in model.state_dict().items()}
    save_file(sd, path)


def quantize(path, int8_path):
    """The tiny model in the layout of ComfyUI's int8_convrot file."""
    sd = load_file(path)
    config = json.dumps({"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": 256}).encode()
    for key in [k for k in sd if k.startswith("layers.") and k.endswith(".weight") and sd[k].ndim == 2]:
        weight, scale = torch.ops.comfy_kitchen.quantize_int8_convrot_weight(sd[key].cuda().float(), 256)
        sd[key], sd[key + "_scale"] = weight.cpu(), scale.cpu()
        sd[key.removesuffix("weight") + "comfy_quant"] = torch.tensor(list(config), dtype=torch.uint8)
    sd["layers.0.attention.comfy_attention.config"] = torch.tensor(list(b"[]"), dtype=torch.uint8)
    save_file(sd, int8_path)


def load_tiny(path):
    config = trainer.comfy.model_detection.model_config_from_unet
    # The detected config hardcodes the real feed-forward and text widths
    def patched(*args):
        result = config(*args)
        result.unet_config.update(intermediate_size=256, llm_features_dim=32)
        return result
    trainer.comfy.model_detection.model_config_from_unet = patched
    try:
        return trainer.load_transformer(path)
    finally:
        trainer.comfy.model_detection.model_config_from_unet = config


def gradients(path, swap, offload=False, steps=2):
    model = load_tiny(path)
    loras, swapper = trainer.prepare_model(model, 4, 4, 0, swap, offload, DEVICE)
    with torch.no_grad():
        for lora in loras.values():
            lora.up.normal_(std=0.01, generator=torch.Generator(DEVICE).manual_seed(1))
    generator = torch.Generator().manual_seed(2)
    for _ in range(steps):  # the second step starts with the slots still filled from the first
        latents, text = torch.randn(1, 128, 6, 4, generator=generator), torch.randn(1, 7, WIDTH, generator=generator)
        reference = torch.randn(1, 128, 4, 6, generator=generator)
        trainer.compute_loss(model, latents, text, None, reference, "ideogram", 1.0, generator, DEVICE).backward()
    swapper.close()
    return {f"{n}.{p}": t.grad.clone() for n, lora in loras.items() for p, t in lora.named_parameters()}


def plain_gradients(path, steps=2):
    """Reference without checkpointing or swapping."""
    model = load_tiny(path)
    generator = torch.Generator().manual_seed(0)
    loras = {}
    for i, block in enumerate(model.layers):
        for target in trainer.LORA_TARGETS:
            linear = block.get_submodule(target)
            loras[f"layers.{i}.{target}"] = lora = trainer.LoRALayer(linear, 4, 4, DEVICE, generator, parts=3 if target == "attention.qkv" else 1)
            trainer.attach_lora(linear, lora)
    model.to(DEVICE)
    with torch.no_grad():
        for lora in loras.values():
            lora.up.normal_(std=0.01, generator=torch.Generator(DEVICE).manual_seed(1))
    generator = torch.Generator().manual_seed(2)
    for _ in range(steps):
        latents, text = torch.randn(1, 128, 6, 4, generator=generator), torch.randn(1, 7, WIDTH, generator=generator)
        reference = torch.randn(1, 128, 4, 6, generator=generator)
        trainer.compute_loss(model, latents, text, None, reference, "ideogram", 1.0, generator, DEVICE).backward()
    return {f"{n}.{p}": t.grad.clone() for n, lora in loras.items() for p, t in lora.named_parameters()}


def test_swap_matches_plain_autograd(path):
    expected = plain_gradients(path)
    assert all(g.abs().sum() > 0 for g in expected.values())
    for kwargs in ({"swap": 0}, {"swap": 1}, {"swap": 2}, {"swap": 3, "offload": True}, {"swap": LAYERS}):
        actual = gradients(path, **kwargs)
        for name in expected:
            assert torch.equal(expected[name], actual[name]), (kwargs, name)


def test_int8_is_close_and_swaps(path, int8_path):
    reference, resident, swapped = gradients(path, 0), gradients(int8_path, 0), gradients(int8_path, 3)
    for name in reference:
        assert torch.equal(resident[name], swapped[name]), name
    flat = lambda grads: torch.cat([g.flatten() for g in grads.values()])
    assert torch.cosine_similarity(flat(reference), flat(resident), dim=0) > 0.99


def test_sigmas():
    generator = torch.Generator().manual_seed(0)
    # Median of the official schedule at 1024 px: sigmoid(1 + 0.5 * ln 4)
    median = trainer.sample_sigmas(100_000, 1024**2, "ideogram", 1.0, generator).median().item()
    assert abs(median - torch.tensor(1 + 0.5 * 1.3862944).sigmoid().item()) < 0.01
    assert abs(trainer.sample_sigmas(100_000, 1024**2, "shift", 2.5, generator).median().item() - 2.5 / 3.5) < 0.01


def test_dataset_helpers(tmp):
    assert dataset.bucket_size(1000, 1000, 1024, False) == (1024, 1024)
    assert dataset.bucket_size(512, 512, 1024, True) == (512, 512)
    width, height = dataset.bucket_size(1920, 1080, 1024, False)
    assert width % 32 == height % 32 == 0 and abs(width * height / 1024**2 - 1) < 0.05
    folder = tmp / "images"
    folder.mkdir()
    Image.new("RGB", (8, 8)).save(folder / "a.png")
    try:
        dataset.find_images(str(folder), ".txt")
        raise AssertionError("a missing caption must be reported")
    except ValueError as e:
        assert "a.png" in str(e)
    (folder / "a.txt").write_text("Größe", encoding="utf-8")
    pairs = dataset.find_images(str(folder), ".txt")
    assert pairs == [(str(folder / "a.png"), "Größe")]
    before = tmp / "before"
    before.mkdir()
    try:
        dataset.find_references(pairs, str(before))
        raise AssertionError("a missing reference must be reported")
    except ValueError as e:
        assert "no reference image" in str(e)
    Image.new("RGB", (8, 8)).save(before / "a.jpg")
    assert dataset.find_references(pairs, str(before)) == [str(before / "a.jpg")]

    items = [{"size": (1, 1), "n": i} for i in range(5)] + [{"size": (2, 2), "n": i} for i in range(5, 8)]
    batches = trainer.epoch_batches(items, 2, 42, 3)
    assert batches == trainer.epoch_batches(items, 2, 42, 3) != trainer.epoch_batches(items, 2, 42, 4)
    assert sorted(i["n"] for b in batches for i in b) == list(range(8))
    assert all(len({i["size"] for i in b}) == 1 for b in batches)


def run_training(path, tmp, name, cancel_at=None, references=False, **overrides):
    generator = torch.Generator().manual_seed(5)
    items = []
    for i in range(4):
        item = {"size": (64, 96), "latent": str(tmp / f"l{i}.safetensors"), "text": str(tmp / f"t{i}.safetensors")}
        save_file({"data": torch.randn(1, 128, 6, 4, generator=generator)}, item["latent"])
        save_file({"data": torch.randn(1, 3 + i, WIDTH, generator=generator).bfloat16()}, item["text"])  # lengths differ: needs the mask
        if references:
            item["reference"] = str(tmp / f"r{i}.safetensors")
            save_file({"data": torch.randn(1, 128, 4, 6, generator=generator)}, item["reference"])
        items.append(item)
    data = {"items": items, "empty": items[0]["text"], "dit_path": path}
    settings = dict(blocks_to_swap=2, network_dim=4, network_alpha=2, learning_rate=1e-3, optimizer_type="adamw",
                    max_train_epochs=3, save_every_n_epochs=1, batch_size=2, gradient_accumulation_steps=1, timestep_sampling="ideogram",
                    discrete_flow_shift=2.5, lr_scheduler="cosine", lr_warmup_steps=1, max_grad_norm=1.0, caption_dropout=0.2, ema_decay=0.5, seed=42,
                    save_state_enabled=True, resume=False, state_file="", checkpoint_cpu_offload=False)
    settings.update(overrides)
    original_load, original_batch = trainer.load_transformer, trainer.load_batch
    calls = 0

    def load_batch(*args):
        nonlocal calls
        calls += 1
        if calls == cancel_at:
            raise comfy.model_management.InterruptProcessingException()
        return original_batch(*args)

    trainer.load_batch = load_batch
    trainer.load_transformer = lambda p: (setattr(trainer, "load_transformer", original_load), load_tiny(p))[1]
    try:
        return trainer.train(data, str(tmp / "out"), name, **settings)
    finally:
        trainer.load_transformer, trainer.load_batch = original_load, original_batch


def test_resume_is_exact_and_protects_files(path, tmp, optimizer, references=False):
    prefix = f"{optimizer}_{references}"
    full, losses = run_training(path, tmp, f"{prefix}_full", optimizer_type=optimizer, references=references)
    assert len(losses) == 6 and sorted(p.name for p in (tmp / "out").glob(f"{prefix}_full*")) == [
        f"{prefix}_full-000001-ema.safetensors", f"{prefix}_full-000001.safetensors", f"{prefix}_full-000002-ema.safetensors",
        f"{prefix}_full-000002.safetensors", f"{prefix}_full-ema.safetensors", f"{prefix}_full.safetensors", f"{prefix}_full.state"]
    try:
        run_training(path, tmp, f"{prefix}_part", cancel_at=4, optimizer_type=optimizer, references=references)
        raise AssertionError("must be cancelled")
    except comfy.model_management.InterruptProcessingException:
        pass
    try:
        run_training(path, tmp, f"{prefix}_part", optimizer_type=optimizer, references=references)
        raise AssertionError("a fresh run must not overwrite an earlier one")
    except ValueError as e:
        assert "already exists" in str(e)
    part, part_losses = run_training(path, tmp, f"{prefix}_part", resume=True, optimizer_type=optimizer, references=references)
    assert part_losses == losses
    for suffix in ("", "-ema"):
        a, b = (load_file(p.removesuffix(".safetensors") + suffix + ".safetensors") for p in (full, part))
        assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)
    assert not torch.equal(load_file(full)["diffusion_model.layers.0.attention.o.lora_up.weight"], a["diffusion_model.layers.0.attention.o.lora_up.weight"])
    return full


def test_resume_options(path, tmp):
    def fails(message, name, **kwargs):
        try:
            run_training(path, tmp, name, **kwargs)
        except ValueError as e:
            assert message in str(e), e
        else:
            raise AssertionError(message)

    fails("no training state", "opt_none", resume=True)
    run_training(path, tmp, "opt_a", max_train_epochs=2)
    state = str(tmp / "out" / "opt_a.state")
    fails("already has 2 epochs", "opt_a", resume=True, max_train_epochs=2)
    fails("already exists", "opt_a", resume=False, state_file=state)
    other = tmp / "out" / "copy.state"
    other.write_bytes(Path(state).read_bytes())
    fails("already exists", "opt_a", resume=True, state_file=str(other))
    # state_file wins over the name. 2 epochs of 2 steps become 2 epochs of 4 steps, dim 4 stays, the optimizer changes
    changed = dict(batch_size=1, network_dim=8, network_alpha=8, seed=1, ema_decay=0.0, optimizer_type="adamw8bit" if importlib.util.find_spec("bitsandbytes") else "adamw")
    lora, losses = run_training(path, tmp, "opt_b", resume=True, state_file=state, **changed)
    assert len(losses) == 2 * 2 + 4 and not (tmp / "out" / "opt_b-ema.safetensors").exists()
    sd = load_file(lora)
    assert sd["diffusion_model.layers.0.attention.o.lora_down.weight"].shape[0] == 4 and sd["diffusion_model.layers.0.attention.o.alpha"] == 2


def test_diverged_weights_stop_the_run(path, tmp):
    original, original_factor = trainer.create_optimizer, trainer.lr_factor
    trainer.create_optimizer = lambda name, params, lr: torch.optim.SGD(params, maximize=True)
    trainer.lr_factor = lambda *args: 1e12
    try:
        run_training(path, tmp, "diverged")
        raise AssertionError("diverged weights must stop the run")
    except RuntimeError as e:
        assert "diverged at step 1" in str(e), e
    finally:
        trainer.create_optimizer, trainer.lr_factor = original, original_factor
    assert not list((tmp / "out").glob("diverged*"))


def test_adamw8bit_keeps_small_gradients_small():
    generator = torch.Generator("cuda").manual_seed(0)
    sizes = torch.logspace(-8, -5, 4608, device="cuda")[torch.randperm(4608, generator=generator, device="cuda")][:, None]
    param = torch.nn.Parameter(torch.zeros(4608, 32, device="cuda"))
    optimizer = trainer.create_optimizer("adamw8bit", [param], 1e-4)
    for _ in range(20):
        param.grad = torch.randn(param.shape, generator=generator, device="cuda") * sizes
        optimizer.step()
    assert param.detach().abs().max() < 0.1


def test_training_adapter(path, tmp):
    """Both key formats of the published adapters act like their weights merged into the model."""
    generator = torch.Generator().manual_seed(4)
    plain = load_tiny(path)
    deltas, kohya, peft = {}, {}, {}
    for name, module in plain.named_modules():
        if name.startswith("layers.") and isinstance(module, torch.nn.Linear) and name.endswith(("qkv", ".o", "w2", "adaln_modulation")):
            out_features, in_features = module.weight.shape
            down, up = torch.randn(4, in_features, generator=generator) * 0.02, torch.randn(out_features, 4, generator=generator) * 0.02
            deltas[name] = (up @ down * 2).bfloat16()  # kohya alpha 8 / rank 4, peft without alpha gets the same through up
            kohya[f"lora_unet_{name.replace('.', '_')}.lora_down.weight"], kohya[f"lora_unet_{name.replace('.', '_')}.lora_up.weight"] = down.bfloat16(), up.bfloat16()
            kohya[f"lora_unet_{name.replace('.', '_')}.alpha"] = torch.tensor(8.0)
            peft[f"diffusion_model.{name}.lora_A.weight"], peft[f"diffusion_model.{name}.lora_B.weight"] = down.bfloat16(), (up * 2).bfloat16()
    for module_name, delta in deltas.items():
        module = plain.get_submodule(module_name)
        module.weight.data = (module.weight.float() + delta.float()).bfloat16()
    trainer.prepare_model(plain, 4, 4, 0, 0, False, DEVICE)
    generator = torch.Generator().manual_seed(2)
    inputs = (torch.randn(1, 128, 6, 4, generator=generator), torch.randn(1, 7, WIDTH, generator=generator))
    def run(model):
        with torch.no_grad():
            return model(inputs[0].to(DEVICE, torch.bfloat16), torch.tensor([0.6], device=DEVICE), context=inputs[1].to(DEVICE, torch.bfloat16),
                         attention_mask=None, transformer_options=trainer.TRANSFORMER_OPTIONS).float()
    expected = run(plain)
    for name, sd in (("kohya", kohya), ("peft", peft)):
        save_file(sd, str(tmp / f"adapter_{name}.safetensors"))
        model = load_tiny(path)
        trainer.prepare_model(model, 4, 4, 0, 0, False, DEVICE, trainer.load_adapter(str(tmp / f"adapter_{name}.safetensors"), model, DEVICE))
        error = (run(model) - expected).norm() / expected.norm()
        assert error < 0.02, (name, error)
    save_file({"lora_unet_nothing_here.lora_down.weight": torch.zeros(4, 4), "lora_unet_nothing_here.lora_up.weight": torch.zeros(4, 4)}, str(tmp / "wrong.safetensors"))
    try:
        trainer.load_adapter(str(tmp / "wrong.safetensors"), load_tiny(path), DEVICE)
        raise AssertionError("an adapter for another model must be refused")
    except ValueError as e:
        assert "does not fit" in str(e)
    lora, _ = run_training(path, tmp, "with_adapter", training_adapter=str(tmp / "adapter_kohya.safetensors"), max_train_epochs=1)
    assert all("adaln" not in k for k in load_file(lora)) and len(load_file(lora)) == LAYERS * len(trainer.LORA_TARGETS) * 3


def test_fused_qkv_equals_separate_loras(tmp):
    """The saved 3x rank LoRA is the same weight change as the separate q, k and v LoRAs that were trained."""
    linear = torch.nn.Linear(12, 36, bias=False)
    lora = trainer.LoRALayer(linear, 2, 1, "cpu", torch.Generator().manual_seed(0), parts=3)
    with torch.no_grad():
        lora.up.copy_(torch.randint(-3, 4, lora.up.shape))
        lora.down.copy_(torch.randint(-3, 4, lora.down.shape))  # whole numbers survive bf16
    path = str(tmp / "qkv.safetensors")
    trainer.save_lora({"x": lora}, path, 1, {"format": "pt"})
    sd = load_file(path)
    up, down, alpha = (sd[f"diffusion_model.x.{k}"].float() for k in ("lora_up.weight", "lora_down.weight", "alpha"))
    x = torch.randn(5, 12)
    assert torch.allclose(x @ (up @ down * alpha / down.shape[0]).T, lora(x), atol=1e-5)


def test_comfy_loads_every_key(lora_path):
    """The saved names map onto ComfyUI's Ideogram model the way its LoRA loader maps them."""
    sd = load_file(lora_path)
    key_map = {k[:-len(".lora_up.weight")]: k[:-len(".lora_up.weight")] + ".weight" for k in sd if k.endswith(".lora_up.weight")}
    assert len(key_map) == LAYERS * len(trainer.LORA_TARGETS)
    patches = comfy.lora.load_lora(sd, key_map)
    assert len(patches) == len(key_map)


def test_average(tmp, lora):
    average = importlib.import_module(f"{PACK.name}.average")
    generator = torch.Generator().manual_seed(3)
    sd = load_file(lora)
    other = {k: v + torch.randn(v.shape, generator=generator).to(v.dtype) * 0.01 if v.ndim == 2 else v for k, v in sd.items()}
    save_file(other, str(tmp / "other.safetensors"))
    paths = average.parse_paths(f'"{lora}"\r\n{tmp / "other.safetensors"}\n')
    full = load_file(average.average_loras(paths, str(tmp / "avg_full.safetensors"), 1024))
    small = load_file(average.average_loras(paths, str(tmp / "avg.safetensors"), 0))
    def delta(d, layer):
        return d[f"{layer}.lora_up.weight"].float() @ d[f"{layer}.lora_down.weight"].float() * d[f"{layer}.alpha"] / d[f"{layer}.lora_down.weight"].shape[0]
    for layer in (k.removesuffix(".alpha") for k in sd if k.endswith(".alpha")):
        expected = (delta(sd, layer) + delta(other, layer)) / 2
        error = (delta(full, layer) - expected).norm() / expected.norm()
        assert error < 0.01, (layer, error)
        assert small[f"{layer}.lora_down.weight"].shape == sd[f"{layer}.lora_down.weight"].shape
    test_comfy_loads_every_key(str(tmp / "avg.safetensors"))
    try:
        average.average_loras(paths, str(tmp / "avg.safetensors"), 0)
        raise AssertionError("must not overwrite")
    except ValueError as e:
        assert "already exists" in str(e)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        tmp = Path(tmp)
        path = str(tmp / "tiny.safetensors")
        tiny_model(path)
        comfy.model_management.in_training = True
        test_swap_matches_plain_autograd(path)
        print("ok: swap gradients are identical to plain autograd")
        int8_path = str(tmp / "tiny_int8.safetensors")
        quantize(path, int8_path)
        test_int8_is_close_and_swaps(path, int8_path)
        print("ok: int8")
        comfy.model_management.in_training = False
        test_sigmas()
        test_dataset_helpers(tmp)
        print("ok: sigmas and dataset helpers")
        lora = test_resume_is_exact_and_protects_files(path, tmp, "adamw")
        print("ok: resume adamw")
        test_resume_options(path, tmp)
        print("ok: resume options")
        test_diverged_weights_stop_the_run(path, tmp)
        test_training_adapter(path, tmp)
        print("ok: training adapter")
        print("ok: diverged weights stop the run")
        test_comfy_loads_every_key(lora)
        test_fused_qkv_equals_separate_loras(tmp)
        test_average(tmp, lora)
        print("ok: average")
        print("ok: ComfyUI LoRA loader")
        test_resume_is_exact_and_protects_files(path, tmp, "adamw", references=True)
        print("ok: edit pairs")
        if importlib.util.find_spec("bitsandbytes"):
            test_adamw8bit_keeps_small_gradients_small()
            print("ok: adamw8bit keeps small gradients small")
            test_resume_is_exact_and_protects_files(path, tmp, "adamw8bit")
            print("ok: resume adamw8bit")
        else:
            print("skipped: adamw8bit, bitsandbytes is not installed")
