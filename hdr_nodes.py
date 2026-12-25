"""HDR nodes: load 16/32-bit EXR plates, convert them to and from a view an SDR model can work on, and save EXRs
that match their source bit for bit outside what changed."""
import logging
import os

import comfy.sd
import comfy.utils
import folder_paths
import numpy as np
import torch

from . import hdr_core as core

EXR_INFO = "EXR_INFO"
HDR_VIEW = "HDR_VIEW"
CATEGORY = "VFXShowdown/HDR"


class LoadEXR:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "path": ("STRING", {"default": "", "tooltip": "A .exr still or a folder of .exr frames. Relative paths are looked up in ComfyUI's input folder."}),
            "frame_rate": ("FLOAT", {"default": 24.0, "min": 1.0, "max": 120.0, "step": 0.001, "tooltip": "EXR has no frame rate."}),
            "frame_start": ("INT", {"default": 0, "min": 0, "max": 100000, "tooltip": "Index of the first frame in the folder (not the frame number)."}),
            "frame_cap": ("INT", {"default": 0, "min": 0, "max": 100000, "tooltip": "Frames to load, 0 = all."}),
        }}

    RETURN_TYPES = ("IMAGE", EXR_INFO, "VHS_VIDEOINFO", "FLOAT", "INT", "INT", "INT")
    RETURN_NAMES = ("images", "exr_info", "video_info", "fps", "frame_count", "width", "height")
    FUNCTION = "load"
    CATEGORY = CATEGORY
    DESCRIPTION = ("Loads a half or float EXR plate at full precision. images are the file's RGB values, unclamped (HDR). "
                   "exr_info remembers the source files for HDR To View and Save EXR.")

    def load(self, path, frame_rate, frame_start, frame_cap):
        root = path.strip().strip('"')
        if not os.path.isabs(root):
            root = os.path.join(folder_paths.get_input_directory(), root)
        files = core.list_exr(root)[frame_start:]
        if frame_cap > 0:
            files = files[:frame_cap]
        if not files:
            raise ValueError(f"No EXR frames left after frame_start={frame_start}")

        rgb, specs = [], []
        for f in files:
            px, _, spec = core.read_exr(f)
            if rgb and px.shape != rgb[0].shape:
                raise ValueError(f"{os.path.basename(f)} is {px.shape[1]}x{px.shape[0]}, the first frame is {rgb[0].shape[1]}x{rgb[0].shape[0]}")
            rgb.append(px)
            specs.append(spec)
        images = torch.from_numpy(np.stack(rgb))

        frames, pads = zip(*(core.frame_number(f) for f in files))
        if None in frames:
            frames, pads = [frame_start + i + 1 for i in range(len(files))], [4] * len(files)
        n, h, w = images.shape[:3]
        info = {"files": list(files), "frames": list(frames), "pads": list(pads), "space": core.detect_space(specs[0])}
        video_info = {}
        for k in ("source", "loaded"):
            video_info.update({f"{k}_fps": frame_rate, f"{k}_frame_count": n, f"{k}_duration": n / frame_rate, f"{k}_width": w, f"{k}_height": h})
        logging.info(f"[Load EXR] {n} frame(s) {w}x{h}, {core.pixel_type(specs[0])}, {info['space']}")
        return (images, info, video_info, frame_rate, n, w, h)


class HDRToView:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "images": ("IMAGE", {"tooltip": "HDR frames, e.g. from Load EXR."}),
            "source_space": (core.SOURCE_SPACES, {"default": "auto", "tooltip": "Colour space of the HDR frames. auto uses the EXR header from exr_info (ACEScg / ACES2065-1 / ACEScct), otherwise sRGB/Rec.709 linear."}),
            "view": (core.VIEWS, {"default": "hdr_log", "tooltip": "hdr_log: log curve fitted to the plate, its peak = white, so highlights keep their full range and a fill cannot go brighter than the plate (use for real HDR plates). srgb_rolloff: normal looking sRGB, only for plates that barely go above 1.0. acescct: fixed ACES log."}),
            "exposure": ("FLOAT", {"default": 0.0, "min": -10.0, "max": 10.0, "step": 0.1, "tooltip": "Stops applied before the view, for a dark or hot plate. Undone exactly by View To HDR."}),
            "headroom": ("FLOAT", {"default": 2.0, "min": 0.0, "max": 6.0, "step": 0.5, "tooltip": "hdr_log only: stops left free above the plate's peak. A model paints the brightest thing it sees as flat clipped white; headroom lets it paint highlights with a gradient instead."}),
        }, "optional": {
            "exr_info": (EXR_INFO, {"tooltip": "From Load EXR, for source_space auto."}),
        }}

    RETURN_TYPES = ("IMAGE", HDR_VIEW)
    RETURN_NAMES = ("images", "hdr_view")
    FUNCTION = "convert"
    CATEGORY = CATEGORY
    DESCRIPTION = ("Turns HDR frames into [0, 1] frames an SDR model can work on, through a reversible view. "
                   "hdr_view carries the settings View To HDR needs to bring a result back.")

    def convert(self, images, source_space, view, exposure, headroom, exr_info=None):
        space = source_space
        if space == "auto":
            space = exr_info["space"] if exr_info is not None else "srgb_linear"
        rgb = images[..., :3].cpu()
        peak = 1.0
        for chunk in rgb.split(8):
            lin = core.view_linear(chunk, space, view, exposure)
            peak = max(peak, float(torch.nan_to_num(lin, nan=0.0, posinf=0.0).max()))
        white = peak * 2.0 ** headroom if view == "hdr_log" else peak
        out = torch.cat([core.encode_view(core.view_linear(chunk, space, view, exposure), view, white) for chunk in rgb.split(8)])
        return (out, {"space": space, "view": view, "exposure": exposure, "peak": white, "plate_peak": peak})


class ViewToHDR:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "images": ("IMAGE", {"tooltip": "[0, 1] frames in the view, e.g. a decoded fill."}),
            "hdr_view": (HDR_VIEW, {"tooltip": "From the HDR To View node the plate went through."}),
            "rebuild_clipped": ("FLOAT", {"default": 1.5, "min": 0.0, "max": 4.0, "step": 0.25, "tooltip": "A model paints its brightest areas (a sun, a lamp) as flat, colourless clipped white. This rebuilds them like clipped camera highlights: colour from the lit rim and a smooth dome this many stops high, peaking at the plate's peak. 0 = off (only roll the highlights off)."}),
        }}

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("images",)
    FUNCTION = "convert"
    CATEGORY = CATEGORY
    DESCRIPTION = "Inverse of HDR To View: brings view frames back to the plate's HDR values. Highlights painted in the headroom are fitted to end at the plate's peak, and flat clipped areas are rebuilt with a smooth, coloured gradient."

    def convert(self, images, hdr_view, rebuild_clipped):
        v = hdr_view
        return (core.decode_view(images[..., :3].cpu(), v["space"], v["view"], v["exposure"], v["peak"], v["plate_peak"], rebuild_clipped),)


class SaveEXR:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "images": ("IMAGE", {"tooltip": "HDR frames at the EXR size, in the source's values (e.g. Mask Uncrop of View To HDR into Load EXR images)."}),
            "exr_info": (EXR_INFO, {"tooltip": "From the Load EXR the plate came from."}),
            "filename_prefix": ("STRING", {"default": "VFXShowdown/EXR", "tooltip": "Folder and name under the output folder. Frames are written as <folder>/<name>/<name>.<frame>.exr"}),
            "bit_depth": (["match source", "16-bit half", "32-bit float"], {"default": "match source", "tooltip": "Pixel type of every channel. match source keeps each channel's own type. Half to float is lossless; float to half rounds."}),
            "color_space": (["match source"] + list(core.EXR_TAGS), {"default": "match source", "tooltip": "Convert the frames to this space and tag the header (chromaticities + colorSpace), like LTX's exr_color_space. Any other choice than match source changes every pixel."}),
            "compression": (["match source"] + core.COMPRESSIONS, {"default": "match source", "tooltip": "Lossless: none, rle, zips, zip, piz. Lossy: pxr24 (float), b44/b44a (half), dwaa/dwab."}),
            "keep_extra_channels": ("BOOLEAN", {"default": True, "tooltip": "Keep the source's alpha and any other channels (AOVs). Off writes RGB only."}),
            "frame_start": ("INT", {"default": -1, "min": -1, "max": 10000000, "tooltip": "Number of the first written frame, e.g. 1001. -1 keeps the source frame numbers."}),
        }, "optional": {
            "hdr_view": (HDR_VIEW, {"tooltip": "From HDR To View. Tells color_space which space the frames are in when it was set by hand there; otherwise the EXR header is used."}),
        }}

    RETURN_TYPES = ()
    OUTPUT_NODE = True
    FUNCTION = "save"
    CATEGORY = CATEGORY
    DESCRIPTION = ("Writes each frame as a copy of its source EXR: bit depth, channels, alpha, header, colour space, compression "
                   "and frame numbers match the source unless overridden. Only RGB values that changed are replaced.")

    def save(self, images, exr_info, filename_prefix, bit_depth, color_space, compression, keep_extra_channels, frame_start, hdr_view=None):
        out_root = os.path.abspath(folder_paths.get_output_directory())
        prefix = filename_prefix.strip().replace("\\", "/").strip("/")
        folder = os.path.abspath(os.path.join(out_root, prefix))
        if os.path.commonpath([out_root, folder]) != out_root or folder == out_root:
            raise ValueError(f"filename_prefix must stay inside the output folder: {filename_prefix!r}")
        name = os.path.basename(folder)
        os.makedirs(folder, exist_ok=True)

        src_space = hdr_view["space"] if hdr_view is not None else exr_info["space"]
        dst_space = src_space if color_space == "match source" else color_space
        fmt = {"16-bit half": "half", "32-bit float": "float"}.get(bit_depth)
        n = min(len(exr_info["files"]), images.shape[0])
        for i in range(n):
            rgb = core.convert_space(images[i, ..., :3].float().cpu(), src_space, dst_space).numpy()
            num, pad = (exr_info["frames"][i], exr_info["pads"][i]) if frame_start < 0 else (frame_start + i, max(4, exr_info["pads"][i]))
            dst = os.path.join(folder, f"{name}.{num:0{pad}d}.exr")
            core.write_exr_like(exr_info["files"][i], dst, rgb, pixel_format=fmt,
                                compression=None if compression == "match source" else compression,
                                keep_extra=keep_extra_channels,
                                tags=None if color_space == "match source" else core.EXR_TAGS[dst_space])
        logging.info(f"[Save EXR] {n} frame(s) to {folder} ({bit_depth}, {dst_space}, {compression})")
        return {"ui": {"text": [folder]}}


class VAELoaderFP32:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"vae_name": (folder_paths.get_filename_list("vae"),)}}

    RETURN_TYPES = ("VAE",)
    FUNCTION = "load"
    CATEGORY = CATEGORY
    DESCRIPTION = "Loads a VAE that encodes and decodes in float32, so the fill is not rounded to half precision. Separate from any other VAE loader."

    def load(self, vae_name):
        sd, metadata = comfy.utils.load_torch_file(folder_paths.get_full_path_or_raise("vae", vae_name), return_metadata=True)
        vae = comfy.sd.VAE(sd=sd, metadata=metadata, dtype=torch.float32)
        vae.throw_exception_if_invalid()
        return (vae,)


NODE_CLASS_MAPPINGS = {
    "VFXShowdown_LoadEXR": LoadEXR,
    "VFXShowdown_HDRToView": HDRToView,
    "VFXShowdown_ViewToHDR": ViewToHDR,
    "VFXShowdown_SaveEXR": SaveEXR,
    "VFXShowdown_VAELoaderFP32": VAELoaderFP32,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "VFXShowdown_LoadEXR": "Load EXR (VFXShowdown)",
    "VFXShowdown_HDRToView": "HDR To View (VFXShowdown)",
    "VFXShowdown_ViewToHDR": "View To HDR (VFXShowdown)",
    "VFXShowdown_SaveEXR": "Save EXR Match Source (VFXShowdown)",
    "VFXShowdown_VAELoaderFP32": "VAE Loader float32 (VFXShowdown)",
}
