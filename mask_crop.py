"""Mask Crop / Mask Uncrop: cut the region around a masked subject out of a video and paste it back.

Works on any IMAGE, SDR or HDR scene values: resampling is float bicubic (never 8-bit) and values are not clamped.
"""
import logging
import math

import numpy as np
import torch
import torch.nn.functional as F

CATEGORY = "VFXShowdown/Crop"


def resize(x_chw, h, w, mode="bicubic"):
    if x_chw.shape[-2:] == (h, w):
        return x_chw
    down = h < x_chw.shape[-2] or w < x_chw.shape[-1]
    out = F.interpolate(x_chw[None], size=(h, w), mode=mode, antialias=down, align_corners=False)[0]
    if mode == "bicubic":
        # bicubic rings past the source range, which shows on HDR highlights; keep each channel inside it
        out = out.clamp(x_chw.amin(dim=(-2, -1), keepdim=True), x_chw.amax(dim=(-2, -1), keepdim=True))
    return out


def _extents(binary):
    """Per-frame (x0, x1, y0, y1) of the mask, end exclusive. Empty frames take the nearest frame that has one."""
    ext = []
    for b in binary:
        cols, rows = np.flatnonzero(b.any(0)), np.flatnonzero(b.any(1))
        ext.append((int(cols[0]), int(cols[-1]) + 1, int(rows[0]), int(rows[-1]) + 1) if len(cols) else None)
    have = [i for i, e in enumerate(ext) if e is not None]
    if not have:
        raise ValueError("All masks are empty, nothing to crop")
    return np.array([ext[min(have, key=lambda j: abs(j - i))] for i in range(len(ext))], dtype=np.float64)


def _follow(lo, hi, size, limit):
    """Box start per frame on one axis: holds still while the subject stays inside a margin, moves only as far as
    needed when it would leave, then is lightly smoothed. The subject itself is always kept inside when it fits."""
    margin = max(0.0, (size - (hi - lo).max()) / 4)
    pos = np.empty(len(lo))
    x = (lo[0] + hi[0] - size) / 2
    for i in range(len(lo)):
        x = min(x, lo[i] - margin)
        x = max(x, hi[i] + margin - size)
        pos[i] = x
    k = min(5, len(pos))
    pos = np.convolve(np.pad(pos, (k // 2, k - 1 - k // 2), mode="edge"), np.ones(k) / k, mode="valid")
    fits = hi - lo <= size
    pos = np.where(fits, np.clip(pos, hi - size, lo), (lo + hi - size) / 2)
    return np.clip(np.round(pos), 0, limit - size).astype(int)


class MaskCrop:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "images": ("IMAGE", {"tooltip": "Frames to crop, SDR or HDR."}),
            "masks": ("MASK", {"tooltip": "What to crop around, one mask per frame, at any resolution (scaled to the images)."}),
            "mode": (["tracked", "static"], {"default": "tracked", "tooltip": "tracked: a constant-size box that holds still and only moves when the subject would leave it. static: one box over the subject's whole travel."}),
            "crop_scale": ("FLOAT", {"default": 2.0, "min": 0.0, "max": 8.0, "step": 0.05, "tooltip": "Box size as a multiple of the subject's size, the rest is context. 0 = whole frame."}),
            "divisible_by": ("INT", {"default": 32, "min": 1, "max": 256, "tooltip": "Crop output width and height are a multiple of this."}),
            "megapixels": ("FLOAT", {"default": -0.9, "min": -16.0, "max": 16.0, "step": 0.05, "tooltip": "Resample the crop. Negative = about this many megapixels (up or down), positive = at least this many, 0 = source pixels."}),
        }}

    RETURN_TYPES = ("IMAGE", "MASK", "BOUNDING_BOX")
    RETURN_NAMES = ("cropped_images", "cropped_masks", "bboxes")
    FUNCTION = "crop"
    CATEGORY = CATEGORY
    DESCRIPTION = ("Crops a constant-size region around the masked subject from every frame. bboxes are in the images' pixels, "
                   "for Mask Uncrop. Resampling is float, so HDR values pass through unchanged.")

    def crop(self, images, masks, mode, crop_scale, divisible_by, megapixels):
        n = min(images.shape[0], masks.shape[0])
        H, W = images.shape[1:3]
        m = masks[:n].float().cpu()
        if m.shape[1:] != (H, W):
            m = F.interpolate(m[:, None], size=(H, W), mode="bilinear", align_corners=False)[:, 0].clamp(0.0, 1.0)

        if crop_scale <= 0:
            bw, bh = W, H
            xs, ys = np.zeros(n, int), np.zeros(n, int)
        else:
            x0, x1, y0, y1 = _extents((m > 0.1).numpy()).T
            if mode == "static":
                x0, x1, y0, y1 = (np.full(n, v) for v in (x0.min(), x1.max(), y0.min(), y1.max()))
            bw = min(W, math.ceil((x1 - x0).max() * crop_scale / divisible_by) * divisible_by)
            bh = min(H, math.ceil((y1 - y0).max() * crop_scale / divisible_by) * divisible_by)
            xs, ys = _follow(x0, x1, bw, W), _follow(y0, y1, bh, H)

        tw, th = math.ceil(bw / divisible_by) * divisible_by, math.ceil(bh / divisible_by) * divisible_by
        if megapixels:
            s = math.sqrt(abs(megapixels) * 1024 * 1024 / (bw * bh))
            if megapixels < 0 or s > 1:
                tw, th = max(1, round(bw * s / divisible_by)) * divisible_by, max(1, round(bh * s / divisible_by)) * divisible_by

        crops, cmasks, boxes = [], [], []
        for i in range(n):
            x, y = int(xs[i]), int(ys[i])
            crops.append(resize(images[i, y:y + bh, x:x + bw].movedim(-1, 0).float(), th, tw).movedim(0, -1))
            cmasks.append(resize(m[i, y:y + bh, x:x + bw][None], th, tw, "bilinear")[0].clamp(0.0, 1.0))
            boxes.append([{"x": x, "y": y, "width": bw, "height": bh}])
        logging.info(f"[Mask Crop] {mode}: box {bw}x{bh} of {W}x{H} -> {tw}x{th}, {len(set(zip(xs.tolist(), ys.tolist())))} position(s)")
        return (torch.stack(crops), torch.stack(cmasks), boxes)


class MaskUncrop:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "cropped_images": ("IMAGE", {"tooltip": "Processed crops."}),
            "original_images": ("IMAGE", {"tooltip": "Frames to paste into, the same size Mask Crop measured the boxes on."}),
            "bboxes": ("BOUNDING_BOX", {"forceInput": True, "tooltip": "Boxes from Mask Crop."}),
            "feather": ("INT", {"default": 24, "min": 0, "max": 1024, "tooltip": "Blend width inward from the box border, in pixels. Sides touching the frame edge are not feathered."}),
        }, "optional": {
            "cropped_masks": ("MASK", {"tooltip": "Confines the paste, one per crop at any resolution. Pre-blur it for a soft edge."}),
        }}

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("images",)
    FUNCTION = "uncrop"
    CATEGORY = CATEGORY
    DESCRIPTION = ("Pastes processed crops back into the original frames with a feathered border, optionally confined by a mask. "
                   "Pixels outside the paste keep their exact values. Feed HDR scene values to blend in linear light.")

    def uncrop(self, cropped_images, original_images, bboxes, feather, cropped_masks=None):
        if isinstance(bboxes, dict):
            boxes = [bboxes]
        elif isinstance(bboxes, list) and bboxes and all(isinstance(f, list) and f for f in bboxes):
            boxes = [f[0] for f in bboxes]
        else:
            raise ValueError("bboxes must be a single box or a per-frame list of box lists")

        counts = [original_images.shape[0], cropped_images.shape[0]]
        if len(boxes) > 1:
            counts.append(len(boxes))
        if cropped_masks is not None and cropped_masks.shape[0] > 1:
            counts.append(cropped_masks.shape[0])
        n = min(counts)
        if n < max(counts):
            logging.warning(f"[Mask Uncrop] Frame counts differ {counts}, pasting the first {n}")

        H, W = original_images.shape[1:3]
        out = original_images[:n].clone()
        for i in range(n):
            b = boxes[i if len(boxes) > 1 else 0]
            x0, y0 = max(0, round(b["x"])), max(0, round(b["y"]))
            x1, y1 = min(W, round(b["x"] + b["width"])), min(H, round(b["y"] + b["height"]))
            w, h = x1 - x0, y1 - y0
            if w <= 0 or h <= 0:
                continue
            crop = resize(cropped_images[i].movedim(-1, 0).to(out), h, w).movedim(0, -1)

            alpha = torch.ones(h, w, dtype=out.dtype, device=out.device)
            fx, fy = min(feather, w // 2), min(feather, h // 2)
            if fy > 0:
                ramp = torch.linspace(0, 1, fy + 2, dtype=out.dtype, device=out.device)[1:-1]
                if y0 > 0:
                    alpha[:fy] *= ramp[:, None]
                if y1 < H:
                    alpha[h - fy:] *= ramp.flip(0)[:, None]
            if fx > 0:
                ramp = torch.linspace(0, 1, fx + 2, dtype=out.dtype, device=out.device)[1:-1]
                if x0 > 0:
                    alpha[:, :fx] *= ramp[None]
                if x1 < W:
                    alpha[:, w - fx:] *= ramp.flip(0)[None]
            if cropped_masks is not None:
                mk = cropped_masks[i if cropped_masks.shape[0] > 1 else 0].to(out)
                alpha *= resize(mk[None], h, w, "bilinear")[0].clamp(0.0, 1.0)
            alpha = alpha[..., None]

            region = out[i, y0:y1, x0:x1]
            out[i, y0:y1, x0:x1] = torch.where(alpha > 0, crop * alpha + region * (1.0 - alpha), region)
        return (out,)


class SmoothChunkSeams:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "images": ("IMAGE", {"tooltip": "Frames from a video model, e.g. a decoded crop."}),
            "block": ("INT", {"default": 17, "min": 2, "max": 1024, "tooltip": "Frames per temporal block of the model's video VAE. MiniMax H3: 17."}),
            "offset": ("INT", {"default": 0, "min": 0, "max": 1024, "tooltip": "Frame of the first block start in these images (0 when the model got exactly these frames)."}),
            "spread": ("INT", {"default": 4, "min": 1, "max": 32, "tooltip": "Frames on each side of a seam the jump is spread over."}),
        }}

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("images",)
    FUNCTION = "smooth"
    CATEGORY = CATEGORY
    DESCRIPTION = ("Video VAEs that work in temporal blocks (MiniMax H3: 17 frames) make the content jump where blocks meet. "
                   "At every block start this measures, per pixel, the change that the surrounding motion does not explain, and "
                   "spreads it over a few frames on both sides, so the cut becomes a short invisible blend.")

    def smooth(self, images, block, offset, spread):
        x = images.float().clone()
        n = x.shape[0]
        for b in range(offset + block, n, block):
            if b < 2 or b > n - 2:
                continue
            # jump between b-1 and b, minus the average change of the frames around it
            jump = (x[b] - x[b - 1]) - 0.5 * ((x[b - 1] - x[b - 2]) + (x[b + 1] - x[b]))
            for t in range(max(0, b - spread), min(n, b + spread)):
                r = (t - (b - spread) + 0.5) / (2 * spread)
                ramp = r * r * (3.0 - 2.0 * r)
                x[t] -= jump * ((1.0 if t >= b else 0.0) - ramp)
        return (x,)


def _blur(x, sigma):
    """Separable gaussian over the last two dims of [N, C, H, W]."""
    r = max(1, int(3 * sigma))
    k = torch.exp(-0.5 * (torch.arange(-r, r + 1, dtype=x.dtype) / sigma) ** 2)
    k = k / k.sum()
    c = x.shape[1]
    x = F.conv2d(F.pad(x, (r, r, 0, 0), mode="replicate"), k.view(1, 1, 1, -1).expand(c, 1, 1, -1), groups=c)
    return F.conv2d(F.pad(x, (0, 0, r, r), mode="replicate"), k.view(1, 1, -1, 1).expand(c, 1, -1, 1), groups=c)


class MatchToSource:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "images": ("IMAGE", {"tooltip": "What the model returned, e.g. decoded crops."}),
            "source": ("IMAGE", {"tooltip": "What the model was given (before any green paint), same framing and frame count."}),
            "masks": ("MASK", {"tooltip": "Where the model made new content. Everything outside it is the reference."}),
            "protect": ("INT", {"default": 16, "min": 0, "max": 256, "tooltip": "Pixels grown around the mask that are not used as reference (soft edges, shadows)."}),
            "smoothness": ("FLOAT", {"default": 0.1, "min": 0.01, "max": 2.0, "step": 0.01, "tooltip": "Size of the correction, as a fraction of the frame. Small follows local differences, large is a near-global offset per frame."}),
        }}

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("images",)
    FUNCTION = "match"
    CATEGORY = CATEGORY
    DESCRIPTION = ("Matches a regenerated frame to its source. Outside the mask the output should equal the source; that difference is "
                   "measured on every frame and removed as a smooth correction that also runs through the masked area, so a fill "
                   "pasted back over the source has no tone step at its edge.")

    def match(self, images, source, masks, protect, smoothness):
        n = min(images.shape[0], source.shape[0])
        img = images[:n, ..., :3].float().cpu()
        src = source[:n, ..., :3].float().cpu()
        H, W = img.shape[1:3]
        if src.shape[1:3] != (H, W):
            src = torch.stack([resize(x.movedim(-1, 0), H, W).movedim(0, -1) for x in src])
        m = masks.float().cpu()
        m = m[:n] if m.shape[0] >= n else m[:1].expand(n, -1, -1)
        if m.shape[1:] != (H, W):
            m = F.interpolate(m[:, None], size=(H, W), mode="bilinear", align_corners=False)[:, 0]
        m = (m > 0.05).float()[:, None]
        if protect > 0:
            m = F.max_pool2d(m, 2 * protect + 1, stride=1, padding=protect)
        ref = 1.0 - m

        # measured at 1/8 size, where a frame-wide blur is cheap
        h, w = max(1, H // 8), max(1, W // 8)
        err = F.interpolate((src - img).movedim(-1, 1) * ref, size=(h, w), mode="area")
        wt = F.interpolate(ref, size=(h, w), mode="area")
        sigma = max(1.0, smoothness * max(h, w))
        num, den = _blur(err, sigma), _blur(wt, sigma)
        mean = err.sum((2, 3), keepdim=True) / wt.sum((2, 3), keepdim=True).clamp(min=1e-6)
        k = (den / 0.05).clamp(max=1.0)  # far from any reference, use the frame's mean difference
        field = (k * num / den.clamp(min=1e-6) + (1.0 - k) * mean) * (wt.sum((2, 3), keepdim=True) > 0)
        field = F.interpolate(field, size=(H, W), mode="bilinear", align_corners=False).movedim(1, -1)
        return (img + field,)


NODE_CLASS_MAPPINGS = {"VFXShowdown_MaskCrop": MaskCrop, "VFXShowdown_MaskUncrop": MaskUncrop, "VFXShowdown_SmoothChunkSeams": SmoothChunkSeams,
                       "VFXShowdown_MatchToSource": MatchToSource}
NODE_DISPLAY_NAME_MAPPINGS = {"VFXShowdown_MaskCrop": "Mask Crop (VFXShowdown)", "VFXShowdown_MaskUncrop": "Mask Uncrop (VFXShowdown)",
                              "VFXShowdown_SmoothChunkSeams": "Smooth Chunk Seams (VFXShowdown)",
                              "VFXShowdown_MatchToSource": "Match To Source (VFXShowdown)"}
