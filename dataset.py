"""Image folder -> cached latents and text features, encoded with ComfyUI's own VAE and text encoder."""

import gc
import hashlib
import logging
import math
import os

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from safetensors import safe_open
from safetensors.torch import load_file, save_file

import comfy.latent_formats
import comfy.model_management
import comfy.sd
import comfy.utils

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
CACHE_DIR = "ideogram46_cache"
BUCKET_STEP = 32


def bucket_size(width, height, resolution, no_upscale):
    """Size with the image's aspect ratio and about resolution**2 pixels, both sides multiples of BUCKET_STEP."""
    area = resolution * resolution
    if no_upscale:
        area = min(area, width * height)
    scale = math.sqrt(area / (width * height))
    # Ideogram 4.6 supports 256 to 2048 pixels per side
    return tuple(min(2048, max(256, round(side * scale / BUCKET_STEP) * BUCKET_STEP)) for side in (width, height))


def find_images(image_dir, caption_extension):
    """[(image path, caption)] in name order."""
    if not os.path.isdir(image_dir):
        raise ValueError(f"image_dir does not exist: {image_dir}")
    pairs, missing = [], []
    for name in sorted(os.listdir(image_dir)):
        stem, ext = os.path.splitext(name)
        if ext.lower() not in IMAGE_EXTENSIONS:
            continue
        caption_path = os.path.join(image_dir, stem + caption_extension)
        if not os.path.isfile(caption_path):
            missing.append(name)
            continue
        with open(caption_path, encoding="utf-8-sig") as f:
            pairs.append((os.path.join(image_dir, name), f.read().strip()))
    if missing:
        raise ValueError(f"{len(missing)} image(s) have no {caption_extension} caption, e.g. {', '.join(missing[:5])}")
    if not pairs:
        raise ValueError(f"No images found in {image_dir}")
    return pairs


def find_references(pairs, reference_dir):
    """The reference image of the same name for every image."""
    if not os.path.isdir(reference_dir):
        raise ValueError(f"reference_dir does not exist: {reference_dir}")
    by_stem = {}
    for name in sorted(os.listdir(reference_dir)):
        stem, ext = os.path.splitext(name)
        if ext.lower() in IMAGE_EXTENSIONS:
            by_stem[stem] = os.path.join(reference_dir, name)
    stems = [os.path.splitext(os.path.basename(path))[0] for path, _ in pairs]
    missing = [stem for stem in stems if stem not in by_stem]
    if missing:
        raise ValueError(f"{len(missing)} image(s) have no reference image in {reference_dir}, e.g. {', '.join(missing[:5])}")
    return [by_stem[stem] for stem in stems]


def _image_size(path, resolution, no_upscale):
    with Image.open(path) as image:
        return bucket_size(*ImageOps.exif_transpose(image).size, resolution, no_upscale)


def _file_id(path):
    stat = os.stat(path)
    return f"{os.path.basename(path)}|{stat.st_size}|{stat.st_mtime_ns}"


def _cache_path(cache_dir, stem, kind, *key):
    digest = hashlib.sha256("\0".join(map(str, key)).encode()).hexdigest()[:16]
    return os.path.join(cache_dir, f"{stem}_{digest}_{kind}.safetensors")


def _save(tensor, path):
    # replace() so an interrupted write never leaves a truncated file that looks like a cache hit
    save_file({"data": tensor.contiguous().cpu()}, path + ".tmp")
    os.replace(path + ".tmp", path)


def load_cached(path):
    return load_file(path)["data"]


def _load_pixels(path, size):
    with Image.open(path) as image:
        image = ImageOps.exif_transpose(image).convert("RGB")
        image = ImageOps.fit(image, size, Image.LANCZOS)
    return torch.from_numpy(np.array(image)).float().div_(255).unsqueeze(0)


def _encode_latents(todo, vae_path):
    sd, metadata = comfy.utils.load_torch_file(vae_path, return_metadata=True)
    vae = comfy.sd.VAE(sd=sd, metadata=metadata)
    vae.throw_exception_if_invalid()
    latent_format = comfy.latent_formats.Ideogram46()
    progress = comfy.utils.ProgressBar(len(todo))
    for image_path, size, path in todo:
        comfy.model_management.throw_exception_if_processing_interrupted()
        latent = vae.encode(_load_pixels(image_path, size))
        expected = (1, latent_format.latent_channels, size[1] // 16, size[0] // 16)
        if tuple(latent.shape) != expected:
            raise ValueError(f"The VAE returned {tuple(latent.shape)} instead of {expected}. Ideogram 4.6 needs the FLUX.2 VAE.")
        _save(latent_format.process_in(latent.float()), path)
        progress.update(1)


def _encode_texts(todo, text_encoder_path, dit_path):
    device = comfy.model_management.get_torch_device()
    # The 13-layer text features are 53248 wide. The model's own frozen input projection brings them to 4608,
    # so applying it here makes the cache 12x smaller and keeps that projection off the GPU while training.
    with safe_open(dit_path, framework="pt") as f:
        norm, weight, bias = (f.get_tensor(k).to(device) for k in
                              ("llm_cond_norm.weight", "llm_cond_proj.weight", "llm_cond_proj.bias"))
    clip = comfy.sd.load_clip(ckpt_paths=[text_encoder_path], clip_type=comfy.sd.CLIPType.IDEOGRAM4)
    progress = comfy.utils.ProgressBar(len(todo))
    for caption, path in todo:
        comfy.model_management.throw_exception_if_processing_interrupted()
        features = clip.encode_from_tokens(clip.tokenize(caption))
        if features.shape[-1] != norm.shape[0]:
            raise ValueError(f"The text encoder returned {features.shape[-1]} features instead of {norm.shape[0]}. Ideogram 4.6 needs Qwen3-VL-8B.")
        features = F.rms_norm(features.to(device, norm.dtype), norm.shape, norm, 1e-6)
        _save(F.linear(features, weight, bias), path)
        progress.update(1)


def free_memory():
    comfy.model_management.unload_all_models()
    gc.collect()
    comfy.model_management.soft_empty_cache()


def prepare_dataset(image_dir, caption_extension, reference_dir, resolution, num_repeats, no_upscale, dit_path, text_encoder_path, vae_path):
    pairs = find_images(image_dir, caption_extension)
    references = find_references(pairs, reference_dir) if reference_dir else [None] * len(pairs)
    cache_dir = os.path.join(image_dir, CACHE_DIR)
    os.makedirs(cache_dir, exist_ok=True)
    text_key = (_file_id(text_encoder_path), _file_id(dit_path))

    empty = _cache_path(cache_dir, "empty", "text", "", *text_key)
    items, latent_todo, text_todo = [], [], [("", empty)]
    for (image_path, caption), reference_path in zip(pairs, references):
        stem = os.path.splitext(os.path.basename(image_path))[0]
        size = _image_size(image_path, resolution, no_upscale)
        latent = _cache_path(cache_dir, stem, "latent", _file_id(image_path), size, _file_id(vae_path))
        text = _cache_path(cache_dir, stem, "text", caption, *text_key)
        item = {"latent": latent, "text": text, "size": size}
        latent_todo.append((image_path, size, latent))
        if reference_path:
            # Same resizing as the target, so a pair of the same shape stays aligned
            reference_size = _image_size(reference_path, resolution, no_upscale)
            reference = _cache_path(cache_dir, stem, "reference", _file_id(reference_path), reference_size, _file_id(vae_path))
            item.update(reference=reference, reference_size=reference_size)
            latent_todo.append((reference_path, reference_size, reference))
        items.append(item)
        text_todo.append((caption, text))

    latent_todo = [t for t in latent_todo if not os.path.isfile(t[-1])]
    text_todo = [t for t in text_todo if not os.path.isfile(t[-1])]
    logging.info(f"[Ideogram LoRA] {len(items)} images, encoding {len(latent_todo)} latents and {len(text_todo)} captions, the rest is cached")
    try:
        if latent_todo:
            _encode_latents(latent_todo, vae_path)
            free_memory()
        if text_todo:
            _encode_texts(text_todo, text_encoder_path, dit_path)
    finally:
        free_memory()
    return {"items": items * num_repeats, "empty": empty, "dit_path": dit_path}
