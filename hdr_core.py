"""Colour spaces, the reversible model view, and source-preserving EXR I/O for the VFXShowdown HDR nodes.

H3 is an SDR model. The plate is shown to it through an invertible view transform, only the
generated fill is mapped back to scene-linear, and every untouched pixel is written back from
the source file in its own pixel type.
"""
import math
import os
import re

import numpy as np
import OpenImageIO as oiio
import torch
from scipy import ndimage

# Bradford, from colour-science 0.4.7 (same source LTX's hdr_color uses)
_AP1_TO_709 = torch.tensor([[1.7050509927, -0.6217921207, -0.0832588720],
                            [-0.1302564175, 1.1408047366, -0.0105483191],
                            [-0.0240033568, -0.1289689761, 1.1529723329]], dtype=torch.float64)
_AP0_TO_AP1 = torch.tensor([[1.4514393161, -0.2365107469, -0.2149285693],
                            [-0.0765537733, 1.1762296998, -0.0996759265],
                            [0.0083161484, -0.0060324498, 0.9977163014]], dtype=torch.float64)
_EYE = torch.eye(3, dtype=torch.float64)

# source space -> matrix taking its scene-linear RGB to ACEScg (AP1)
_TO_AP1 = {
    "srgb_linear": torch.linalg.inv(_AP1_TO_709),
    "acescg": _EYE,
    "acescct": _EYE,
    "aces2065_1": _AP0_TO_AP1,
}
SOURCE_SPACES = ["auto"] + list(_TO_AP1)
VIEWS = ["hdr_log", "srgb_rolloff", "acescct"]

# EXR chromaticities (Rx, Ry, Gx, Gy, Bx, By, Wx, Wy) used by "auto"
_CHROMA = {
    "acescg": (0.713, 0.293, 0.165, 0.83, 0.128, 0.044, 0.32168, 0.33767),
    "aces2065_1": (0.7347, 0.2653, 0.0, 1.0, 0.0001, -0.077, 0.32168, 0.33767),
}
_REC709 = (0.64, 0.33, 0.30, 0.60, 0.15, 0.06, 0.3127, 0.3290)
# space -> (chromaticities, colorSpace header) written when saving in that space
EXR_TAGS = {
    "srgb_linear": (_REC709, "Linear Rec.709 (sRGB)"),
    "acescg": (_CHROMA["acescg"], "ACEScg"),
    "acescct": (_CHROMA["acescg"], "ACEScct"),
    "aces2065_1": (_CHROMA["aces2065_1"], "ACES2065-1"),
}
COMPRESSIONS = ["none", "rle", "zips", "zip", "piz", "pxr24", "b44", "b44a", "dwaa", "dwab"]

# ACEScct (S-2016-001)
_CCT_A, _CCT_B, _CCT_XBRK, _CCT_YBRK = 10.5402377416545, 0.0729055341958355, 0.0078125, 0.155251141552511

# srgb_rolloff: identity up to KNEE (display-linear), then a Reinhard shoulder that never clips
KNEE = 0.75


def compress_acescct(x):
    x = x.clamp(min=0.0)
    log = (torch.log2(x.clamp(min=1e-12)) + 9.72) / 17.52
    return torch.where(x > _CCT_XBRK, log, _CCT_A * x + _CCT_B).clamp(0.0, 1.0)


def decompress_acescct(v):
    v = v.clamp(0.0, 1.0)
    return torch.where(v > _CCT_YBRK, torch.pow(2.0, v * 17.52 - 9.72), (v - _CCT_B) / _CCT_A)


def to_linear(rgb, space):
    """File values -> scene-linear RGB in the source primaries."""
    return decompress_acescct(rgb) if space == "acescct" else rgb


def from_linear(lin, space):
    return compress_acescct(lin) if space == "acescct" else lin


def _matmul(rgb, m):
    return rgb @ m.T.to(device=rgb.device, dtype=rgb.dtype)


def convert_space(rgb, src, dst):
    """File values in one source space -> file values in another (primaries and ACEScct encoding)."""
    if src == dst:
        return rgb
    return from_linear(_matmul(to_linear(rgb, src), torch.linalg.inv(_TO_AP1[dst]) @ _TO_AP1[src]), dst)


def _view_matrix(space, view):
    """Source linear -> the primaries the view works in (Rec.709 for sRGB, AP1 for ACEScct)."""
    m = _TO_AP1[space]
    return _AP1_TO_709 @ m if view == "srgb_rolloff" else m


def _srgb_oetf(x):
    return torch.where(x <= 0.0031308, 12.92 * x, 1.055 * torch.pow(x.clamp(min=0.0031308), 1.0 / 2.4) - 0.055)


def _srgb_eotf(v):
    return torch.where(v <= 0.04045, v / 12.92, torch.pow((v + 0.055) / 1.055, 2.4))


def view_linear(rgb, space, view, exposure):
    """File values -> exposed scene-linear in the view's primaries, before the curve."""
    return _matmul(to_linear(rgb.float(), space), _view_matrix(space, view)) * (2.0 ** exposure)


def _log_toe(peak):
    """Toe c of the hdr_log curve y = ln(1 + x/c) / ln(1 + peak/c), solved so mid grey 0.18 lands on code 0.41
    (where ACEScct puts it). The plate's peak lands on 1.0, so every stop up to it gets an equal share of codes."""
    lo, hi = 1e-7, 0.18
    for _ in range(60):
        c = math.sqrt(lo * hi)
        if math.log1p(0.18 / c) / math.log1p(peak / c) > 0.41:
            lo = c
        else:
            hi = c
    return c


def encode_view(x, view, peak):
    """Exposed scene-linear -> [0, 1] codes the model sees."""
    x = torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0).clamp(min=0.0)
    if view == "acescct":
        return compress_acescct(x)
    if view == "hdr_log":
        c = _log_toe(peak)
        return (torch.log1p(x / c) / math.log1p(peak / c)).clamp(0.0, 1.0)
    t = (x - KNEE) / (1.0 - KNEE)
    y = torch.where(x > KNEE, KNEE + (1.0 - KNEE) * t / (1.0 + t.clamp(min=0.0)), x)
    return _srgb_oetf(y).clamp(0.0, 1.0)


def _roll_off(x, white, limit):
    """Bring values up to `white` down to at most `limit` without a flat spot: untouched below the knee
    limit^2 / white, then a parabola in log space that lands on `limit` with zero slope. RGB is scaled
    together, so colour is kept."""
    knee = limit * limit / white
    top = x.amax(dim=-1, keepdim=True).clamp(min=1e-6, max=white)
    t = torch.log(top / knee).clamp(min=0.0)
    span = math.log(white / knee)
    return x * torch.exp(-0.5 * t * t / span)


def _fit_highlights(v, x, white, limit, rebuild):
    """Fit what a model painted in the headroom to the plate's range. v: codes [N, H, W, 3], x: their linear values.

    An SDR model paints its brightest areas as flat, neutral 'clipped white' wherever the white point is. When
    such plateaus exist they are rebuilt like clipped camera highlights: the plateau is brought down to `rebuild`
    stops under the plate's peak, takes the colour of the lit rim around it, and gets a smooth dome that peaks
    at the plate's peak. Without plateaus (or rebuild = 0) the highlights are only rolled off to the peak."""
    code = v.amax(dim=-1)
    flat = code[:, ::4, ::4].flatten()
    top = float(flat.kthvalue(max(1, int(0.9995 * flat.numel()))).values)
    # the plateau is not perfectly flat: count everything within about a stop of the model's maximum
    clipped = code > top - 0.06
    if rebuild <= 0 or float(clipped.float().mean()) < 5e-4:
        return _roll_off(x, white, limit)

    level = float(x.amax(dim=-1)[clipped].median())
    base = limit / 2.0 ** rebuild
    x = x * (level / x.amax(dim=-1, keepdim=True).clamp(min=level))
    if level > base:
        x = _roll_off(x, level, base)
    mask = ((code - (top - 0.10)) / 0.05).clamp(0.0, 1.0)
    mask = (mask * mask * (3.0 - 2.0 * mask)).numpy()
    px = x.numpy()
    lum = px.max(-1, keepdims=True)  # brightest channel, so the rebuilt peak cannot pass the plate's peak
    chroma = px / np.maximum(lum, 1e-6)
    sigma = 0.04 * max(x.shape[1:3])
    rim = np.empty_like(px)
    dome = np.zeros(mask.shape, dtype=np.float32)
    for i in range(x.shape[0]):
        w = (1.0 - mask[i]) * lum[i, ..., 0]
        norm = ndimage.gaussian_filter(w, sigma)[..., None]
        r = np.stack([ndimage.gaussian_filter(chroma[i, ..., k] * w, sigma) for k in range(3)], -1)
        fallback = (chroma[i] * w[..., None]).sum((0, 1)) / max(float(w.sum()), 1e-6)
        r = (r + 1e-4 * fallback) / (norm + 1e-4)
        rim[i] = r / np.maximum(r.max(-1, keepdims=True), 1e-6)
        inside = mask[i] > 0.5
        if inside.any():
            labels, count = ndimage.label(inside)
            dist = ndimage.distance_transform_edt(inside)
            peaks = np.asarray(ndimage.maximum(dist, labels, index=np.arange(1, count + 1)))
            dd = np.where(inside, dist / np.maximum(peaks[np.maximum(labels, 1) - 1], 1.0), 0.0)
            dome[i] = ndimage.gaussian_filter(1.0 - (1.0 - dd) ** 2, 2.0)
    # the plateau's outline changes from frame to frame; smoothing over time keeps the rebuild from flickering
    if x.shape[0] > 1:
        mask = ndimage.gaussian_filter1d(mask, 1.5, axis=0)
        dome = ndimage.gaussian_filter1d(dome, 1.5, axis=0)
        rim = ndimage.gaussian_filter1d(rim, 1.5, axis=0)
    mm = mask[..., None]
    out = lum * (chroma * (1.0 - mm) + rim * mm) * 2.0 ** (rebuild * dome[..., None])
    return torch.from_numpy(out.astype(np.float32))


def decode_view(v, space, view, exposure, peak, plate_peak=None, rebuild=0.0):
    """[0, 1] model codes -> file values. `peak` is the value at white; with a lower `plate_peak` the fill's
    highlights are fitted to end at the plate's own peak (see _fit_highlights)."""
    v = v.float().clamp(0.0, 1.0)
    if view == "acescct":
        x = decompress_acescct(v)
    elif view == "hdr_log":
        c = _log_toe(peak)
        x = c * torch.expm1(v * math.log1p(peak / c))
    else:
        y = _srgb_eotf(v)
        s = ((y - KNEE) / (1.0 - KNEE)).clamp(max=1.0 - 1e-6)
        x = torch.where(y > KNEE, KNEE + (1.0 - KNEE) * s / (1.0 - s), y)
    x = x.clamp(0.0, peak)
    if plate_peak is not None and plate_peak < peak:
        x = _fit_highlights(v, x, peak, plate_peak, rebuild)
    x = x / (2.0 ** exposure)
    lin = _matmul(x, torch.linalg.inv(_view_matrix(space, view)))
    return from_linear(lin, space)


def list_exr(path):
    if os.path.isfile(path):
        if not path.lower().endswith(".exr"):
            raise ValueError(f"Not an .exr file: {path}")
        return [path]
    if os.path.isdir(path):
        key = lambda n: [int(p) if p.isdigit() else p.casefold() for p in re.split(r"(\d+)", n)]
        files = sorted((f for f in os.listdir(path) if f.lower().endswith(".exr")), key=key)
        if not files:
            raise ValueError(f"No .exr files in {path}")
        return [os.path.join(path, f) for f in files]
    raise FileNotFoundError(f"EXR path not found: {path}")


def frame_number(path):
    """Trailing frame number and its padding (shot.1001.exr -> 1001, 4), or (None, 0)."""
    m = re.search(r"(\d+)\.exr$", os.path.basename(path), re.IGNORECASE)
    return (int(m.group(1)), len(m.group(1))) if m else (None, 0)


def rgb_channels(names):
    names = list(names)
    for prefix in ("", "rgba.", "RGBA.", "beauty.", "Beauty."):
        want = [prefix + c for c in "RGB"]
        if all(c in names for c in want):
            return [names.index(c) for c in want]
    if len(names) >= 3:
        return [0, 1, 2]
    raise ValueError(f"EXR needs RGB channels, it has {names}")


def detect_space(spec):
    chroma = spec.getattribute("chromaticities")
    if chroma is not None:
        for space, ref in _CHROMA.items():
            if max(abs(a - b) for a, b in zip(chroma, ref)) < 2e-3:
                return space
    if "acescct" in str(spec.getattribute("colorSpace") or "").lower():
        return "acescct"
    return "srgb_linear"


def _open(path):
    inp = oiio.ImageInput.open(path)
    if inp is None:
        raise RuntimeError(f"OpenImageIO cannot open {path}: {oiio.geterror()}")
    return inp


def read_exr(path):
    """RGB as float32 [H, W, 3] (exact for half and float files), the RGB channel indices and the spec."""
    inp = _open(path)
    try:
        spec = oiio.ImageSpec(inp.spec())
        if spec.deep:
            raise ValueError(f"Deep EXR is not supported: {path}")
        rgb_idx = rgb_channels(spec.channelnames)
        px = inp.read_image(0, 0, 0, spec.nchannels, oiio.FLOAT)
    finally:
        inp.close()
    if px is None:
        raise RuntimeError(f"OpenImageIO failed to read {path}: {oiio.geterror()}")
    px = np.asarray(px, dtype=np.float32).reshape(spec.height, spec.width, spec.nchannels)
    return np.ascontiguousarray(px[..., rgb_idx]), rgb_idx, spec


def pixel_type(spec):
    fmts = {str(f) for f in spec.channelformats} or {str(spec.format)}
    return fmts.pop() if len(fmts) == 1 else "mixed"




def write_exr_like(src_path, dst_path, rgb, pixel_format=None, compression=None, keep_extra=True, tags=None):
    """Write dst as a copy of src (header, channels, pixel types, compression, tiling). RGB values that differ
    from the source are replaced from `rgb` [H, W, 3]; every other value is written back unchanged.

    pixel_format ("half"/"float"), compression, keep_extra=False (RGB only) and tags (chromaticities, colorSpace)
    override what is copied from the source."""
    inp = _open(src_path)
    try:
        spec = oiio.ImageSpec(inp.spec())
        # float32 holds half and float pixels exactly, so untouched values survive the round trip
        px = inp.read_image(0, 0, 0, spec.nchannels, oiio.FLOAT)
    finally:
        inp.close()
    if px is None:
        raise RuntimeError(f"OpenImageIO failed to read {src_path}: {oiio.geterror()}")
    px = np.array(px, dtype=np.float32).reshape(spec.height, spec.width, spec.nchannels)
    if rgb.shape != (spec.height, spec.width, 3):
        raise ValueError(f"Image is {rgb.shape[1]}x{rgb.shape[0]} but {os.path.basename(src_path)} is {spec.width}x{spec.height}")

    rgb_idx = rgb_channels(spec.channelnames)
    to_half = pixel_format == "half" or (pixel_format is None and pixel_type(spec) == "half")
    for c, ch in enumerate(rgb_idx):
        old, new = px[..., ch], rgb[..., c]
        changed = (new != old) & ~(np.isnan(new) & np.isnan(old))
        px[..., ch][changed] = np.clip(new, -65504.0, 65504.0)[changed] if to_half else new[changed]

    if not keep_extra:
        px = np.ascontiguousarray(px[..., rgb_idx])
        spec.nchannels = 3
        spec.channelnames = ("R", "G", "B")
        spec.alpha_channel = -1
        spec.channelformats = ()
    if pixel_format is not None:
        spec.set_format(oiio.HALF if pixel_format == "half" else oiio.FLOAT)
        spec.channelformats = ()
    if compression is not None:
        spec.attribute("compression", compression)
    if tags is not None:
        spec.attribute("chromaticities", "float[8]", tags[0])
        spec.attribute("colorSpace", tags[1])

    out = oiio.ImageOutput.create(dst_path)
    if out is None:
        raise RuntimeError(f"OpenImageIO cannot write {dst_path}: {oiio.geterror()}")
    try:
        if not out.open(dst_path, spec):
            raise RuntimeError(f"Cannot open {dst_path} for writing: {out.geterror()}")
        if not out.write_image(px):
            raise RuntimeError(f"Failed to write {dst_path}: {out.geterror()}")
    finally:
        out.close()
