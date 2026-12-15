import logging
import os
import re

import torch
from safetensors import safe_open
from safetensors.torch import save_file

import comfy.model_management


def average_loras(paths, output_path, rank):
    """Saves the mean of the LoRAs' weight changes as one LoRA. rank 0 keeps the rank of the first LoRA."""
    if len(paths) < 2:
        raise ValueError("Give at least two LoRA files, one full path per line")
    for path in paths:
        if not os.path.isfile(path):
            raise ValueError(f"LoRA not found: {path}")
    if os.path.exists(output_path):
        raise ValueError(f"{output_path} already exists. Choose another output_name.")
    device = comfy.model_management.get_torch_device()
    files = [safe_open(path, framework="pt") for path in paths]
    layers = sorted(k.removesuffix(".lora_up.weight") for k in files[0].keys() if k.endswith(".lora_up.weight"))
    for path, f in zip(paths, files):
        if sorted(k.removesuffix(".lora_up.weight") for k in f.keys() if k.endswith(".lora_up.weight")) != layers:
            raise ValueError(f"{os.path.basename(path)} has other layers than {os.path.basename(paths[0])}. Only LoRAs of the same training can be averaged.")
    sd, kept = {}, []
    for layer in layers:
        ups, downs = [], []
        for f in files:
            up, down = (f.get_tensor(f"{layer}.lora_{k}.weight").to(device, torch.float32) for k in ("up", "down"))
            scale = f.get_tensor(f"{layer}.alpha").item() / down.shape[0] if f"{layer}.alpha" in f.keys() else 1.0
            ups.append(up * scale / len(files))
            downs.append(down)
        # The mean is exactly up @ down with the LoRAs side by side, its best low-rank form comes from a small SVD
        up, down = torch.cat(ups, 1), torch.cat(downs, 0)
        q_up, r_up = torch.linalg.qr(up)
        q_down, r_down = torch.linalg.qr(down.T)
        u, s, vh = torch.linalg.svd(r_up @ r_down.T)
        keep = min(rank or downs[0].shape[0], len(s))
        kept.append((s[:keep].square().sum() / s.square().sum()).item())
        root = s[:keep].sqrt()
        sd[f"{layer}.lora_up.weight"] = (q_up @ u[:, :keep] * root).to("cpu", torch.bfloat16).contiguous()
        sd[f"{layer}.lora_down.weight"] = (root[:, None] * vh[:keep] @ q_down.T).to("cpu", torch.bfloat16).contiguous()
        sd[f"{layer}.alpha"] = torch.tensor(float(keep))
    metadata = dict(files[0].metadata() or {})
    metadata["averaged_from"] = ", ".join(os.path.basename(p) for p in paths)
    save_file(sd, output_path + ".tmp", metadata=metadata)
    os.replace(output_path + ".tmp", output_path)
    logging.info(f"[Ideogram LoRA] Averaged {len(paths)} LoRAs into {output_path}, keeping at least {min(kept):.1%} of each layer's change")
    return output_path


def parse_paths(text):
    """One path per line, as Windows' "Copy as path" gives them for several files."""
    return [line.strip().strip('"') for line in re.split(r"[\r\n]+", text) if line.strip().strip('"')]
