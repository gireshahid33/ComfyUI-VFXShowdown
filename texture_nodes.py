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


def _wrap_pad(img, pad_y, pad_x):
    h, w = img.shape[:2]
    return img[torch.arange(-pad_y, h + pad_y) % h][:, torch.arange(-pad_x, w + pad_x) % w]


def _resize(img, h, w, tileable):
    """Antialiased bicubic resize of (H, W, C). A tileable image is resized with its edges wrapped around."""
    if img.shape[:2] == (h, w):
        return img
    pads = [0, 0]
    if tileable:
        # Whole output pixels of padding, so the crop lands exactly on the original edges.
        steps = [(n // math.gcd(n, m), m // math.gcd(n, m)) for n, m in zip(img.shape, (h, w))]
        k = [math.ceil(16 / min(step)) for step in steps]
        img = _wrap_pad(img, *(i * step[0] for i, step in zip(k, steps)))
        pads = [i * step[1] for i, step in zip(k, steps)]
    y, x = pads
    out = torch.nn.functional.interpolate(img.movedim(-1, 0)[None], size=(h + 2 * y, w + 2 * x), mode="bicubic", antialias=True)[0].movedim(0, -1)
    return out[y:y + h, x:x + w]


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


def _slope(height, tileable):
    """Change of a (H, W, 1) map per pixel, along x and y."""
    p = torch.nn.functional.pad(height.movedim(-1, 0)[None], (1,) * 4, mode="circular" if tileable else "replicate")[0, 0]
    return torch.stack([p[1:-1, 2:] - p[1:-1, :-2], p[2:, 1:-1] - p[:-2, 1:-1]], -1) / 2


def _gain(a, b):
    """Least-squares k of b = k * a."""
    return ((a * b).sum() / (a * a).sum().clamp(min=1e-12)).item()


def _best_cut(cost, closed):
    """Cheapest path through a (length, width) cost map, moving at most one step sideways per row. A closed path ends where it starts."""
    def walk(cost):
        steps, total = [], cost[0]
        for row in cost[1:]:
            p = np.pad(total, 1, constant_values=np.inf)
            step = np.argmin([p[:-2], p[1:-1], p[2:]], 0) - 1
            steps.append(step)
            total = row + p[np.arange(len(row)) + step + 1]
        path = [int(np.argmin(total))]
        for step in reversed(steps):
            path.append(path[-1] + int(step[path[-1]]))
        return np.array(path[::-1])

    path = walk(cost)
    if closed:
        cost = cost.copy()
        side = np.arange(cost.shape[1]) != path[len(path) // 2]
        half = len(path) // 2
        cost = np.roll(cost, -half, 0)
        cost[0, side] = cost[-1, side] = np.inf
        path = np.roll(walk(cost), half)
    return path


def _join_ring(parts, lap, closed):
    """Joins (H, W, C) parts along the first axis, the last one back to the first. Each part overlaps the next by lap rows, along the
    path where they differ least. Broad tones fade over the whole overlap and fine detail close to the path, so nothing shows double.
    closed: the parts already repeat along the second axis, and the joins have to as well."""
    m = parts[0].shape[1]
    margin = math.ceil(3 * lap / 7)
    pos = torch.arange(lap, device=parts[0].device)[:, None]
    pad = margin if closed else 0
    wrap = torch.arange(-pad, m + pad, device=parts[0].device) % m
    out = []
    for i, part in enumerate(parts):
        a, b = parts[i - 1][-lap - margin:], part[:lap + margin]
        cost = _blur(((a[-lap:] - b[:lap]) ** 2).sum(-1, keepdim=True), 1.5, False)[..., 0].T
        cut = torch.from_numpy(_best_cut(cost.cpu().numpy(), closed)).to(part.device)[wrap]
        a, b = a[:, wrap], b[:, wrap]
        (a_broad, a_medium), (b_broad, b_medium) = ([_blur(x, lap / 7, False), _blur(x, lap / 28, False)] for x in (a, b))
        strip = 0
        for band_a, band_b, fade in ((a_broad, b_broad, lap), (a_medium - a_broad, b_medium - b_broad, lap / 4), (a - a_medium, b - b_medium, lap / 16)):
            w = ((cut.clamp(fade / 2, lap - fade / 2) - pos) / fade + 0.5).clamp(0, 1)
            w = (w * w * (3 - 2 * w))[..., None]
            strip = strip + band_a[-lap:] * w + band_b[:lap] * (1 - w)
        out += [strip[:, pad:pad + m], part[lap:len(part) - lap]]
    return torch.cat(out)


def _make_seamless(img, amount):
    """Makes (H, W, C) repeat by overlapping opposite edges by amount (0-0.5) of the side."""
    img = img.to(comfy.model_management.get_torch_device())
    for axis in (1, 0):
        x = img.transpose(0, axis)
        n = x.shape[0]
        lap = n - max(math.ceil(n / 2), round(n * (1 - amount) / 16) * 16)
        if lap >= 16:
            # Half of the joined strip goes to each side, which keeps the middle of the picture in the middle.
            img = _join_ring([x], lap, axis == 0).roll(-(lap // 2), 0).transpose(0, axis)
    return img.clamp(0, 1).cpu()


def _scatter(img, h, w, copies, rotation, seed):
    """Fills (h, w) with copies x copies of a repeating texture, each turned by up to +-rotation degrees and shifted, and joined so the
    result repeats too."""
    rng = np.random.default_rng(seed)
    count = copies * copies

    def spread():
        # One random value per copy, evenly spread over 0-1 so that no two copies come out alike.
        return (rng.permutation(count) + rng.random(count)) / count

    angles, shift_y, shift_x = np.radians((spread() * 2 - 1) * rotation), spread(), spread()
    dev = comfy.model_management.get_torch_device()
    sh, sw = img.shape[:2]
    padded = _wrap_pad(img, 4, 4).to(dev).movedim(-1, 0)[None]
    lap = min(h, w) // copies // 3
    ys, xs = ([round(i * n / copies) for i in range(copies + 1)] for n in (h, w))
    rows = []
    for r in range(copies):
        parts = []
        for c in range(copies):
            i = r * copies + c
            ph, pw = ys[r + 1] - ys[r] + lap, xs[c + 1] - xs[c] + lap
            dy = (torch.arange(ph, device=dev) - ph / 2)[:, None]
            dx = (torch.arange(pw, device=dev) - pw / 2)[None]
            cos, sin = math.cos(angles[i]), math.sin(angles[i])
            y = (dy * cos + dx * sin + shift_y[i] * sh) % sh
            x = (dx * cos - dy * sin + shift_x[i] * sw) % sw
            grid = torch.stack([(x + 4.5) / (sw + 8), (y + 4.5) / (sh + 8)], -1) * 2 - 1
            parts.append(torch.nn.functional.grid_sample(padded, grid[None], mode="bicubic", align_corners=False)[0].movedim(0, -1).transpose(0, 1))
        # A finished row repeats sideways, so it can slide. That keeps the joins from lining up in a grid.
        rows.append(_join_ring(parts, lap, False).roll(int(rng.integers(w)), 0).transpose(0, 1))
    return _join_ring(rows, lap, True).clamp(0, 1).cpu()


class TextureTiles:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "image": ("IMAGE", {"tooltip": "The texture. Only the first image of a batch is used."}),
            "size": (list(SIZES), {"default": "2K (2048)", "tooltip": "Longest side of the maps. The aspect ratio is kept."}),
            "detail": (["normal", "high (process at 2x)"], {"default": "normal", "tooltip": "These models soften fine grain at the size they run at. high runs at twice the size and Texture Merge reduces the maps to size, which is sharper but takes about 3-4x the tiles."}),
            "tileable": ("BOOLEAN", {"default": True, "tooltip": "On for a texture that repeats: tiles read across the edges, so the maps repeat too. If the photo does not repeat by itself, raise seam_blend. Off for a photo that does not need to repeat."}),
            "tile_size": ("INT", {"default": 1024, "min": 512, "max": 2048, "step": 64, "tooltip": "Size of the pieces the model sees. Lower uses less VRAM."}),
            "overlap": ("INT", {"default": 192, "min": 64, "max": 512, "step": 32, "tooltip": "Shared border between neighbouring tiles."}),
        }, "optional": {
            "upscale_model": ("UPSCALE_MODEL", {"tooltip": "Used only when the source is smaller than the size being processed. Without it the source is enlarged with bicubic, which adds no detail."}),
            "seam_blend": ("INT", {"default": 0, "min": 0, "max": 50, "tooltip": "Used when tileable is on. Turns a normal photo into a repeating texture by blending opposite edges over this much of each side, in percent. 0 = off, for a texture that already repeats. 10-20 suits most photos. Higher blends more softly but uses up more of the picture."}),
            "rotation": ("INT", {"default": 0, "min": 0, "max": 180, "tooltip": "Hides the repeat on a large surface, when tileable is on. The map is filled with several copies of the texture, each shifted and turned by a random angle up to this many degrees, and blended together. 0 = off. 180 for ground, gravel or concrete, about 5 for layers, wood or fabric. If the photo does not repeat by itself, use seam_blend too."}),
            "rotation_copies": ("INT", {"default": 3, "min": 2, "max": 4, "tooltip": "Used when rotation is on. Copies along each side of the map: 3 = 3x3. More hides the repeat better, but each copy gets fewer pixels, so pick a bigger size. In 3D, repeat the map this many times less to keep the texture at the same scale."}),
            "rotation_seed": ("INT", {"default": 0, "min": 0, "max": 9999, "tooltip": "Used when rotation is on. Change it for another arrangement of the copies."}),
        }}

    RETURN_TYPES = ("IMAGE", TILE_INFO, "IMAGE")
    RETURN_NAMES = ("tiles", "tile_info", "source")
    OUTPUT_TOOLTIPS = ("For Texture Encode.", "For Texture Merge and Texture Detail.", "The whole texture at the size of the maps, for Texture Detail.")
    OUTPUT_IS_LIST = (True, False, False)
    FUNCTION = "split"
    CATEGORY = CATEGORY
    DESCRIPTION = ("Resizes a texture to 1K/2K/4K and splits it into overlapping tiles that are processed a few at a time, so VRAM use does not "
                   "grow with the size. The first tile is a small view of the whole texture, which Texture Merge uses to keep all tiles consistent.")

    def split(self, image, size, detail, tileable, tile_size, overlap, upscale_model=None, seam_blend=0, rotation=0, rotation_copies=3, rotation_seed=0):
        overlap = min(overlap, tile_size // 2)
        src = image[0, ..., :3].float().cpu()
        sh, sw = src.shape[:2]
        long = SIZES[size] or max(sh, sw)
        h, w = (max(16, round(s * long / max(sh, sw) / 16) * 16) for s in (sh, sw))
        out_size = (h, w)
        if detail != "normal":
            h, w = 2 * h, 2 * w
        if tileable and seam_blend:
            src = _make_seamless(src, seam_blend / 100)
            sh, sw = src.shape[:2]
        if tileable and rotation:
            scale = max(h, w) / (rotation_copies * max(sh, sw))
            if scale < 1:
                src = _scatter(_resize(src, round(sh * scale), round(sw * scale), True).clamp(0, 1), h, w, rotation_copies, rotation, rotation_seed)
            else:
                src = _scatter(src, sh * rotation_copies, sw * rotation_copies, rotation_copies, rotation, rotation_seed)
            sh, sw = src.shape[:2]
        if upscale_model is not None and max(h, w) > max(sh, sw):
            pad = 32 if tileable else 0
            up = ImageUpscaleWithModel.execute(upscale_model, _wrap_pad(src, pad, pad)[None])[0][0].float().cpu()
            f = up.shape[0] // (sh + 2 * pad)
            src = up[pad * f:(pad + sh) * f, pad * f:(pad + sw) * f]
        img = _resize(src, h, w, tileable).clamp(0, 1)

        # Overview: the whole texture in one tile, with wrapped context around it when it repeats.
        pad = overlap // 2 if tileable else 0
        room = tile_size - 2 * pad
        k = min(1.0, room / max(h, w))
        gh, gw = (max(16, round(s * k / 16) * 16) for s in (h, w))
        overview = _wrap_pad(_resize(img, gh, gw, tileable).clamp(0, 1), pad, pad) if pad else _resize(img, gh, gw, False).clamp(0, 1)
        tiles, boxes = [overview[None]], []
        if (gh, gw) != (h, w):
            th, tw = (tile_size if tileable else min(tile_size, s) for s in (h, w))
            for y in _starts(h, th, overlap, tileable):
                for x in _starts(w, tw, overlap, tileable):
                    boxes.append((y, x, th, tw))
                    tiles.append(img[torch.arange(y, y + th) % h][:, torch.arange(x, x + tw) % w][None])
        logging.info(f"[Texture Tiles] {sw}x{sh} -> {w}x{h}, seam blend {seam_blend if tileable else 0}%, rotation {rotation if tileable else 0}, overview + {len(boxes)} tile(s) of {tile_size}, output {out_size[1]}x{out_size[0]}")
        return (tiles, {"size": (h, w), "out_size": out_size, "overview": (gh, gw), "pad": pad, "boxes": boxes, "overlap": overlap, "tileable": tileable},
                _resize(img, *out_size, tileable).clamp(0, 1)[None])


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


class TextureDetail:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "source": ("IMAGE", {"tooltip": "The source output of Texture Tiles."}),
            "tile_info": (TILE_INFO, {"tooltip": "From Texture Tiles."}),
            "basecolor": ("IMAGE", {"tooltip": "The finished map, right before saving."}),
            "normal": ("IMAGE", {"tooltip": "The finished map, right before saving."}),
            "height": ("IMAGE", {"tooltip": "The finished map, right before saving."}),
            "color_detail": ("FLOAT", {"default": 0.8, "min": 0.0, "max": 2.0, "step": 0.05, "tooltip": "How much of the source's fine grain goes back into basecolor. 0 = off, 1 = as strong as in the source. Lower it if the grain looks like baked-in light and shadow."}),
            "relief_detail": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 3.0, "step": 0.05, "tooltip": "Fine bumps added to height and normal. 0 = off, 1 = as strong as the model draws the slightly larger bumps."}),
            "detail_size": ("FLOAT", {"default": 3.0, "min": 1.0, "max": 16.0, "step": 0.5, "tooltip": "Detail up to about this many pixels comes from the source, larger shapes stay as the model made them."}),
        }}

    RETURN_TYPES = ("IMAGE", "IMAGE", "IMAGE")
    RETURN_NAMES = ("basecolor", "normal", "height")
    FUNCTION = "restore"
    CATEGORY = CATEGORY
    DESCRIPTION = ("Puts back the fine grain an image-to-material model smooths away. Basecolor gets it from the source's colour. Height and normal get it "
                   "from the source's shading (source divided by basecolor), so a painted streak does not become a bump. The relief is read from light and "
                   "dark, so it is an estimate.")

    def restore(self, source, tile_info, basecolor, normal, height, color_detail, relief_detail, detail_size):
        tileable = tile_info["tileable"]
        dev = comfy.model_management.get_torch_device()

        def fine(x, size=detail_size):
            return x - _blur(x.to(dev), size, tileable).cpu()

        def mid(x):
            return fine(x, detail_size * 2) - fine(x, detail_size / 2)

        src, base = (torch.log(x[0, ..., :3].float().cpu().clamp(0, 1) + 0.05) for x in (source, basecolor))
        color = torch.exp(base + color_detail * fine(src - base).clamp(-0.7, 0.7)) - 0.05

        # The model does draw bumps a little larger than the lost ones. They tell how much height a change in shading stands for.
        h = height[0, ..., :3].float().cpu().mean(-1, keepdim=True)
        luma = torch.tensor([0.2126, 0.7152, 0.0722])
        shading = torch.log(((src.exp() - 0.05) @ luma)[..., None] + 0.05) - torch.log(((base.exp() - 0.05) @ luma)[..., None] + 0.05)
        relief = relief_detail * (max(0.0, _gain(mid(shading), mid(h))) * fine(shading) - fine(h)).clamp(-0.05, 0.05)

        # Same for the normal map: its own slopes tell how steep a height difference is, and which way Y points.
        n = normal[0, ..., :3].float().cpu() * 2 - 1
        z = n[..., 2:].clamp(min=0.1)
        steep = n[..., :2] / z
        a, b = mid(_slope(h, tileable)), mid(steep)
        steep = steep + _slope(relief, tileable) * torch.tensor([_gain(a[..., i], b[..., i]) for i in range(2)])
        n = torch.nn.functional.normalize(torch.cat([steep, torch.ones_like(z)], -1), dim=-1)
        return (color.clamp(0, 1)[None], (n * 0.5 + 0.5)[None], (h + relief).clamp(0, 1).expand(-1, -1, 3)[None])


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
    "VFXShowdown_TextureDetail": TextureDetail,
    "VFXShowdown_VersionName": VersionName,
    "VFXShowdown_SaveTextures": SaveTextures,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "VFXShowdown_TextureTiles": "Texture Tiles 1K/2K/4K (VFXShowdown)",
    "VFXShowdown_TextureEncode": "Texture Encode (VFXShowdown)",
    "VFXShowdown_TextureMerge": "Texture Merge (VFXShowdown)",
    "VFXShowdown_TextureDetail": "Texture Detail (VFXShowdown)",
    "VFXShowdown_VersionName": "Version Name (VFXShowdown)",
    "VFXShowdown_SaveTextures": "Save Textures 16-bit (VFXShowdown)",
}
