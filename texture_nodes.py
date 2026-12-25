"""Texture nodes: run an image-to-material model on 2K/4K textures in tiles that fit a small GPU, and save the maps as
versioned 16/32-bit files."""
import json
import logging
import math
import os

import comfy.model_management
import comfy.utils
import folder_paths
import numpy as np
import OpenImageIO as oiio
import torch
from comfy.cli_args import args
from comfy_extras.nodes_upscale_model import ImageUpscaleWithModel

from . import hdr_core as core

TILE_INFO = "VFXS_TILE_INFO"
CATEGORY = "VFXShowdown/Texture"
SIZES = {"source": 0, "1K (1024)": 1024, "2K (2048)": 2048, "4K (4096)": 4096}
FORMATS = {
    "EXR 16-bit half": [("exr", "half")],
    "EXR 32-bit float": [("exr", "float")],
    "PNG 16-bit": [("png", "uint16")],
    "EXR 16-bit half + PNG 16-bit": [("exr", "half"), ("png", "uint16")],
}


def _wrap_pad(img, pad):
    h, w = img.shape[:2]
    return img[torch.arange(-pad, h + pad) % h][:, torch.arange(-pad, w + pad) % w]


def _resize(img, h, w, tileable):
    """Antialiased bicubic resize of (H, W, C). A tileable image is resized with its edges wrapped around."""
    if img.shape[:2] == (h, w):
        return img
    pad = 0
    if tileable:
        # Whole output pixels of padding, so the crop lands exactly on the original edges.
        g = math.gcd(math.gcd(h, w), math.gcd(img.shape[0], img.shape[1]))
        step_in, step_out = img.shape[0] // g, h // g
        if img.shape[0] * w == img.shape[1] * h and step_in <= img.shape[0]:
            k = math.ceil(16 / min(step_in, step_out))
            img, pad = _wrap_pad(img, k * step_in), k * step_out
    out = torch.nn.functional.interpolate(img.movedim(-1, 0)[None], size=(h + 2 * pad, w + 2 * pad), mode="bicubic", antialias=True)[0].movedim(0, -1)
    return out[pad:pad + h, pad:pad + w]


def _starts(length, tile, overlap, tileable):
    if tileable:
        n = math.ceil(length / (tile - overlap))
        return [round(i * length / n) for i in range(n)]
    if length <= tile:
        return [0]
    n = math.ceil((length - overlap) / (tile - overlap))
    return [round(i * (length - tile) / (n - 1)) for i in range(n)]


def _ramp(size, overlap, start, length, tileable):
    """Blend weight along one side: 0 in the outer quarter of the overlap, where the model lacks context, then a smooth ramp."""
    x = torch.arange(size, dtype=torch.float32) + 0.5
    up = ((x - overlap / 4) / (overlap / 2)).clamp(0, 1)
    down = ((size - x - overlap / 4) / (overlap / 2)).clamp(0, 1)
    if not tileable:
        if start == 0:
            up = torch.ones_like(x)
        if start + size >= length:
            down = torch.ones_like(x)
    w = torch.minimum(up, down)
    return w * w * (3 - 2 * w)


def _blur(img, sigma, tileable):
    """Gaussian blur of (H, W, C) with an FFT, which wraps around by itself."""
    pad = 0 if tileable else math.ceil(3 * sigma)
    x = img.movedim(-1, 0)
    if pad:
        x = torch.nn.functional.pad(x[None], (pad,) * 4, mode="replicate")[0]
    h, w = x.shape[-2:]
    fy = torch.fft.fftfreq(h, device=x.device)[:, None]
    fx = torch.fft.rfftfreq(w, device=x.device)[None]
    g = torch.exp(-2 * (math.pi * sigma) ** 2 * (fy ** 2 + fx ** 2))
    x = torch.stack([torch.fft.irfft2(torch.fft.rfft2(c) * g, s=(h, w)) for c in x])
    return x[:, pad:h - pad, pad:w - pad].movedim(0, -1)


class TextureTiles:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "image": ("IMAGE", {"tooltip": "The texture. Only the first image of a batch is used."}),
            "size": (list(SIZES), {"default": "2K (2048)", "tooltip": "Longest side of the maps. The aspect ratio is kept."}),
            "detail": (["normal", "high (process at 2x)"], {"default": "normal", "tooltip": "These models soften fine grain at the size they run at. high runs at twice the size and Texture Merge reduces the maps to size, which is sharper but takes about 3-4x the tiles."}),
            "tileable": ("BOOLEAN", {"default": True, "tooltip": "On for a texture that repeats: tiles read across the edges, so the maps repeat too. Off for a photo that does not tile."}),
            "tile_size": ("INT", {"default": 1024, "min": 512, "max": 2048, "step": 64, "tooltip": "Size of the pieces the model sees. Lower uses less VRAM."}),
            "overlap": ("INT", {"default": 192, "min": 64, "max": 512, "step": 32, "tooltip": "Shared border between neighbouring tiles."}),
        }, "optional": {
            "upscale_model": ("UPSCALE_MODEL", {"tooltip": "Used only when the source is smaller than the size being processed. Without it the source is enlarged with bicubic, which adds no detail."}),
        }}

    RETURN_TYPES = ("IMAGE", TILE_INFO)
    RETURN_NAMES = ("tiles", "tile_info")
    OUTPUT_IS_LIST = (True, False)
    FUNCTION = "split"
    CATEGORY = CATEGORY
    DESCRIPTION = ("Resizes a texture to 1K/2K/4K and splits it into overlapping tiles that are processed a few at a time, so VRAM use does not "
                   "grow with the size. The first tile is a small view of the whole texture, which Texture Merge uses to keep all tiles consistent.")

    def split(self, image, size, detail, tileable, tile_size, overlap, upscale_model=None):
        overlap = min(overlap, tile_size // 2)
        src = image[0, ..., :3].float().cpu()
        sh, sw = src.shape[:2]
        long = SIZES[size] or max(sh, sw)
        h, w = (max(16, round(s * long / max(sh, sw) / 16) * 16) for s in (sh, sw))
        out_size = (h, w)
        if detail != "normal":
            h, w = 2 * h, 2 * w
        if upscale_model is not None and max(h, w) > max(sh, sw):
            pad = 32 if tileable else 0
            up = ImageUpscaleWithModel.execute(upscale_model, _wrap_pad(src, pad)[None])[0][0].float().cpu()
            f = up.shape[0] // (sh + 2 * pad)
            src = up[pad * f:(pad + sh) * f, pad * f:(pad + sw) * f]
        img = _resize(src, h, w, tileable).clamp(0, 1)

        # Overview: the whole texture in one tile, with wrapped context around it when it repeats.
        pad = overlap // 2 if tileable else 0
        room = tile_size - 2 * pad
        k = min(1.0, room / max(h, w))
        gh, gw = (max(16, round(s * k / 16) * 16) for s in (h, w))
        overview = _wrap_pad(_resize(img, gh, gw, tileable).clamp(0, 1), pad) if pad else _resize(img, gh, gw, False).clamp(0, 1)
        tiles, boxes = [overview[None]], []
        if (gh, gw) != (h, w):
            th, tw = (tile_size if tileable else min(tile_size, s) for s in (h, w))
            for y in _starts(h, th, overlap, tileable):
                for x in _starts(w, tw, overlap, tileable):
                    boxes.append((y, x, th, tw))
                    tiles.append(img[torch.arange(y, y + th) % h][:, torch.arange(x, x + tw) % w][None])
        logging.info(f"[Texture Tiles] {sw}x{sh} -> {w}x{h}, overview + {len(boxes)} tile(s) of {tile_size}, output {out_size[1]}x{out_size[0]}")
        return (tiles, {"size": (h, w), "out_size": out_size, "overview": (gh, gw), "pad": pad, "boxes": boxes, "overlap": overlap, "tileable": tileable})


class TextureEncode:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "tiles": ("IMAGE", {"tooltip": "From Texture Tiles."}),
            "vae": ("VAE",),
            "tiles_at_once": ("INT", {"default": 4, "min": 1, "max": 16, "tooltip": "Tiles per sampler call. More is faster, because a model bigger than the VRAM is streamed to the GPU once per call. Lower it if you run out of VRAM."}),
        }}

    INPUT_IS_LIST = True
    RETURN_TYPES = ("LATENT",)
    RETURN_NAMES = ("latent",)
    OUTPUT_IS_LIST = (True,)
    FUNCTION = "encode"
    CATEGORY = CATEGORY
    DESCRIPTION = "VAE-encodes tiles one by one and groups their latents into small batches for the sampler. A video VAE such as Qwen Image's would treat a batch of images as frames of one clip."

    def encode(self, tiles, vae, tiles_at_once):
        batches = []
        for tile in tiles:
            latent = vae[0].encode(tile)
            if batches and len(batches[-1]) < tiles_at_once[0] and batches[-1][0].shape == latent.shape:
                batches[-1].append(latent)
            else:
                batches.append([latent])
        return ([{"samples": torch.cat(b)} for b in batches],)


class TextureMerge:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "tiles": ("IMAGE", {"tooltip": "The processed tiles, in the order Texture Tiles made them."}),
            "tile_info": (TILE_INFO, {"tooltip": "From Texture Tiles."}),
            "match": (["offset", "scale + offset"], {"default": "offset", "tooltip": "How each tile is fitted to the overview. offset: colour, normal, roughness, AO. scale + offset: height, whose range the model picks per image."}),
            "blend": ("INT", {"default": 48, "min": 8, "max": 256, "step": 8, "tooltip": "Shapes larger than about this many pixels come from the overview, finer detail from the tiles."}),
        }}

    INPUT_IS_LIST = True
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "merge"
    CATEGORY = CATEGORY
    DESCRIPTION = "Joins the tiles of Texture Tiles into one map: fine detail from the tiles, overall tone and shape from the overview. Use it right after VAE Decode, before any post-process."

    def merge(self, tiles, tile_info, match, blend):
        info, match, blend = tile_info[0], match[0], blend[0]
        h, w = info["size"]
        gh, gw = info["overview"]
        pad, tileable, overlap = info["pad"], info["tileable"], info["overlap"]
        tiles = [t for batch in tiles for t in batch]
        if len(tiles) != len(info["boxes"]) + 1:
            raise ValueError(f"Texture Merge got {len(tiles)} tiles, Texture Tiles made {len(info['boxes']) + 1}")
        overview = tiles[0].float().cpu()
        overview = overview[pad:pad + gh, pad:pad + gw]
        if not info["boxes"]:
            return (_resize(overview, *info["out_size"], tileable)[None],)

        base = _resize(overview, h, w, tileable)
        out = torch.zeros_like(base)
        weight = torch.zeros(h, w, 1)
        for tile, (y, x, th, tw) in zip(tiles[1:], info["boxes"]):
            tile = tile.float().cpu()
            iy, ix = torch.arange(y, y + th) % h, torch.arange(x, x + tw) % w
            ref = base[iy][:, ix]
            tm, rm = tile.mean((0, 1)), ref.mean((0, 1))
            if match == "scale + offset":
                # Compare coarse shapes only: the overview has none of the tile's fine detail.
                a, b = (torch.nn.functional.adaptive_avg_pool2d(t.movedim(-1, 0), 32).flatten(1) for t in (tile, ref))
                a, b = a - a.mean(1, keepdim=True), b - b.mean(1, keepdim=True)
                scale = ((a * b).sum(1) / (a * a).sum(1).clamp(min=1e-8)).clamp(0.25, 4.0)
                tile = (tile - tm) * scale + rm
            else:
                tile = tile - tm + rm
            wt = (_ramp(th, overlap, y, h, tileable)[:, None] * _ramp(tw, overlap, x, w, tileable)[None])[..., None]
            out[iy[:, None], ix[None]] += tile * wt
            weight[iy[:, None], ix[None]] += wt
        out /= weight

        dev = comfy.model_management.get_torch_device()
        low = _blur((base - out).to(dev), blend / 2, tileable).cpu()
        return (_resize(out + low, *info["out_size"], tileable).clamp(0, 1)[None],)


class VersionName:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "out_folder": ("STRING", {"default": "Textures", "tooltip": "Folder inside ComfyUI's output folder."}),
            "out_name": ("STRING", {"default": "material"}),
            "Versions": ("INT", {"default": 1, "min": 0, "max": 99999, "control_after_generate": True, "tooltip": "increment counts up after each run, fixed stays on one version."}),
        }}

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("out path",)
    FUNCTION = "build"
    CATEGORY = CATEGORY
    DESCRIPTION = "Builds <out_folder>/<out_name>_v<version> for the file name input of a save node."

    def build(self, out_folder, out_name, Versions):
        return ("/".join(p for p in (out_folder.strip().strip("/\\"), f"{out_name.strip()}_v{Versions}") if p),)


def _write(path, px, fmt, metadata):
    h, w, c = px.shape
    spec = oiio.ImageSpec(w, h, c, fmt)
    spec.channelnames = ("R", "G", "B") if c == 3 else ("Y",)
    if path.endswith(".exr"):
        spec.attribute("compression", "zip")
        for k, v in metadata.items():
            spec.attribute(k, v)
    out = oiio.ImageOutput.create(path)
    if out is None or not out.open(path, spec):
        raise RuntimeError(f"Cannot write {path}: {oiio.geterror()}")
    ok = out.write_image(np.ascontiguousarray(px))
    err = out.geterror()
    if not out.close() or not ok:
        raise RuntimeError(f"Writing {path} failed: {err}")


class SaveTextures:
    MAPS = ("basecolor", "normal", "height", "roughness", "ao")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "out_path": ("STRING", {"default": "Textures/material_v1", "tooltip": "Folder and name under the output folder, e.g. from Version Name. Files are written as <out_path>/<name>_<map>.exr"}),
            "format": (list(FORMATS), {"default": "EXR 16-bit half", "tooltip": "EXR: basecolor is written scene-linear (Rec.709), the other maps as raw data. PNG: basecolor stays sRGB, the other maps are raw data."}),
            "height_bit_depth": (["32-bit float", "same as format"], {"default": "32-bit float", "tooltip": "EXR only. Half float has about 1000 steps between 0.5 and 1, which can show as terracing in displacement; 32-bit float keeps every value the VAE decoded."}),
        }, "optional": {
            "basecolor": ("IMAGE", {"tooltip": "sRGB colour."}),
            "normal": ("IMAGE", {"tooltip": "Raw data, 3 channels."}),
            "height": ("IMAGE", {"tooltip": "Raw data, written as 1 channel."}),
            "roughness": ("IMAGE", {"tooltip": "Raw data, written as 1 channel."}),
            "ao": ("IMAGE", {"tooltip": "Raw data, written as 1 channel."}),
        }, "hidden": {"prompt": "PROMPT", "extra_pnginfo": "EXTRA_PNGINFO"}}

    RETURN_TYPES = ()
    OUTPUT_NODE = True
    FUNCTION = "save"
    CATEGORY = CATEGORY
    DESCRIPTION = "Saves a set of material maps as 16 or 32-bit files in one version folder. Never overwrites: a second run into the same version gets the suffix _r2, _r3, ..."

    def save(self, out_path, format, height_bit_depth, prompt=None, extra_pnginfo=None, **maps):
        root = os.path.abspath(folder_paths.get_output_directory())
        folder = os.path.abspath(os.path.join(root, out_path.strip().replace("\\", "/").strip("/")))
        if os.path.commonpath([root, folder]) != root or folder == root:
            raise ValueError(f"out_path must stay inside the output folder: {out_path!r}")
        name = os.path.basename(folder)
        os.makedirs(folder, exist_ok=True)

        metadata = {}
        if not args.disable_metadata:
            metadata = {k: json.dumps(v) for k, v in {"prompt": prompt, **(extra_pnginfo or {})}.items() if v is not None}
        files = [(m, maps[m], ext, fmt) for m in self.MAPS if maps.get(m) is not None for ext, fmt in FORMATS[format]]
        if height_bit_depth == "32-bit float":
            files = [(m, img, ext, "float" if m == "height" and ext == "exr" else fmt) for m, img, ext, fmt in files]
        run, suffix = 1, ""
        while any(os.path.exists(os.path.join(folder, f"{name}_{m}{suffix}.{ext}")) for m, _, ext, _ in files):
            run += 1
            suffix = f"_r{run}"

        written = []
        for m, img, ext, fmt in files:
            px = img[0, ..., :3].float().cpu()
            if m not in ("basecolor", "normal") and px.shape[-1] == 3:
                px = (px * torch.tensor([0.299, 0.587, 0.114])).sum(-1, keepdim=True)
            if ext == "png":
                px = (px.clamp(0, 1) * 65535.0).round().numpy().astype(np.uint16)
            else:
                if m == "basecolor":
                    px = core._srgb_eotf(px)
                px = px.numpy().astype(np.float16 if fmt == "half" else np.float32)
            file = f"{name}_{m}{suffix}.{ext}"
            _write(os.path.join(folder, file), px, fmt, metadata)
            written.append(file)
        logging.info(f"[Save Textures] {len(written)} file(s) to {folder} ({format}, height {height_bit_depth})")
        return {"ui": {"text": ["\n".join(written)], "folder": [os.path.relpath(folder, root).replace("\\", "/")]}}


NODE_CLASS_MAPPINGS = {
    "VFXShowdown_TextureTiles": TextureTiles,
    "VFXShowdown_TextureEncode": TextureEncode,
    "VFXShowdown_TextureMerge": TextureMerge,
    "VFXShowdown_VersionName": VersionName,
    "VFXShowdown_SaveTextures": SaveTextures,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "VFXShowdown_TextureTiles": "Texture Tiles 1K/2K/4K (VFXShowdown)",
    "VFXShowdown_TextureEncode": "Texture Encode (VFXShowdown)",
    "VFXShowdown_TextureMerge": "Texture Merge (VFXShowdown)",
    "VFXShowdown_VersionName": "Version Name (VFXShowdown)",
    "VFXShowdown_SaveTextures": "Save Textures 16-bit (VFXShowdown)",
}
