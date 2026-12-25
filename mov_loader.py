"""MOV loader nodes for ComfyUI VFXShowdown.

Decodes QuickTime .mov files (ProRes, DNxHD, H.264/HEVC, MJPEG, PNG, Animation...)
with PyAV, keeping 10/12-bit precision, embedded timecode and the correct YUV->RGB matrix.
"""

import hashlib
import math
import os
import re
import threading
from fractions import Fraction

import av
import numpy as np
import psutil
import torch
from av.video.reformatter import ColorRange, Colorspace, Interpolation

import comfy.model_management
import comfy.utils
import folder_paths

MOV_EXTENSIONS = (".mov", ".qt")
OTHER_VIDEO_EXTENSIONS = (".mp4", ".m4v", ".mxf", ".mkv", ".avi", ".webm")

# FFmpeg AVColorSpace / AVColorPrimaries / AVColorTransferCharacteristic ids -> names
COLORSPACE_NAMES = {0: "rgb", 1: "bt709", 4: "fcc", 5: "bt470bg (601)", 6: "smpte170m (601)",
                    7: "smpte240m", 9: "bt2020nc", 10: "bt2020c"}
PRIMARIES_NAMES = {1: "bt709", 4: "bt470m", 5: "bt470bg", 6: "smpte170m", 7: "smpte240m",
                   9: "bt2020", 11: "smpte431 (DCI-P3)", 12: "smpte432 (P3-D65)"}
TRC_NAMES = {1: "bt709", 4: "gamma22", 5: "gamma28", 6: "smpte170m", 8: "linear",
             13: "srgb", 14: "bt2020-10", 15: "bt2020-12", 16: "smpte2084 (PQ)", 18: "arib-std-b67 (HLG)"}

# Color tag ids -> human color space names
GAMUT_FROM_PRIMARIES = {1: "Rec.709", 4: "Rec.601 (NTSC)", 5: "Rec.601 (PAL)", 6: "Rec.601 (NTSC)",
                        7: "SMPTE 240M", 9: "Rec.2020", 11: "DCI-P3", 12: "Display P3"}
GAMUT_FROM_MATRIX = {1: "Rec.709", 5: "Rec.601 (PAL)", 6: "Rec.601 (NTSC)", 9: "Rec.2020", 10: "Rec.2020"}
GAMUT_FROM_TRC = {1: "Rec.709", 6: "Rec.601 (NTSC)", 14: "Rec.2020", 15: "Rec.2020"}
# Nuke / OCIO colorspace names (lowercase substring -> label), most specific first
NUKE_COLORSPACES = [("acescg", "ACEScg"), ("aces2065", "ACES2065-1"), ("acescct", "ACEScct"), ("acescc", "ACEScc"),
                    ("logc", "ARRI LogC"), ("alexa", "ARRI LogC"), ("slog3", "Sony S-Log3"), ("s-log3", "Sony S-Log3"),
                    ("log3g10", "RED Log3G10"), ("rec.2020", "Rec.2020"), ("rec2020", "Rec.2020"),
                    ("p3", "P3"), ("rec.709", "Rec.709"), ("rec709", "Rec.709"), ("bt.709", "Rec.709"),
                    ("srgb", "sRGB"), ("gamma2.2", "Gamma 2.2"), ("linear", "Linear")]

# AVColorSpace id -> swscale matrix
YUV_MATRIX = {1: Colorspace.ITU709, 4: Colorspace.FCC, 5: Colorspace.ITU601, 6: Colorspace.SMPTE170M,
              7: Colorspace.SMPTE240M, 9: Colorspace.BT2020, 10: Colorspace.BT2020}
MATRIX_OVERRIDES = {"Rec.709": Colorspace.ITU709, "Rec.601": Colorspace.ITU601, "Rec.2020": Colorspace.BT2020}
RESIZE_FILTERS = {"lanczos": Interpolation.LANCZOS, "bicubic": Interpolation.BICUBIC,
                  "bilinear": Interpolation.BILINEAR, "area": Interpolation.AREA}

PREVIEW_MAX_SIDE = 768
SILENT_SAMPLE_RATE = 44100  # same defaults as ComfyUI's EmptyAudio node
SILENT_CHANNELS = 2


def list_video_files():
    input_dir = folder_paths.get_input_directory()
    files = [f for f in os.listdir(input_dir) if os.path.isfile(os.path.join(input_dir, f))]
    movs = sorted(f for f in files if f.lower().endswith(MOV_EXTENSIONS))
    others = sorted(f for f in files if f.lower().endswith(OTHER_VIDEO_EXTENSIONS))
    return movs + others


def _enum_int(value):
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _color_name(table, value):
    v = _enum_int(value)
    if v is None or v == 2:  # 2 == unspecified in all three FFmpeg enums
        return "unspecified"
    return table.get(v, str(v))


def detect_colorspace(info):
    """Return (label, source) describing the clip's color space."""
    nuke = info["nuke_colorspace"]
    if nuke:
        lowered = nuke.lower().replace(" ", "")
        for key, label in NUKE_COLORSPACES:
            if key in lowered:
                if label in ("sRGB", "Rec.709") and "linear" in lowered:
                    label = f"Linear ({label} primaries)"
                return label, f"Nuke metadata '{nuke}'"
        # Roles such as 'color_picking' don't name a space; fall back to the file tags.

    primaries, trc, matrix = info["primaries_id"], info["trc_id"], info["colorspace"]
    if trc == 16:
        return "Rec.2100 PQ (HDR)", "file color tags"
    if trc == 18:
        return "Rec.2100 HLG (HDR)", "file color tags"
    gamut = GAMUT_FROM_PRIMARIES.get(primaries) or GAMUT_FROM_MATRIX.get(matrix) or GAMUT_FROM_TRC.get(trc)
    if gamut:
        if trc == 13:
            label = "sRGB" if gamut == "Rec.709" else f"{gamut} / sRGB curve"
        elif trc == 8:
            label = f"Linear ({gamut} primaries)"
        elif trc in (4, 5):
            label = f"{gamut} / Gamma {'2.2' if trc == 4 else '2.8'}"
        else:
            label = gamut
        return label, "file color tags"

    if info["is_rgb"]:
        return "sRGB (assumed)", "untagged RGB codec"
    if info["coded_height"] >= 720:
        return "Rec.709 (assumed)", "untagged, HD resolution"
    return "Rec.601 (assumed)", "untagged, SD resolution"


def _timecode_to_frames(tc, fps_base, drop):
    h, m, s, f = (int(x) for x in re.split(r"[:;.]", tc))
    frames = ((h * 60 + m) * 60 + s) * fps_base + f
    if drop:
        dropped = fps_base // 15  # 2 frames at 29.97, 4 at 59.94
        total_minutes = h * 60 + m
        frames -= dropped * (total_minutes - total_minutes // 10)
    return frames


def _frames_to_timecode(frames, fps_base, drop):
    if drop:
        dropped = fps_base // 15
        per_10min = fps_base * 600 - dropped * 9
        per_min = fps_base * 60 - dropped
        d, r = divmod(frames, per_10min)
        frames += dropped * 9 * d + (dropped * ((r - dropped) // per_min) if r > dropped else 0)
    f = frames % fps_base
    s = (frames // fps_base) % 60
    m = (frames // (fps_base * 60)) % 60
    h = (frames // (fps_base * 3600)) % 24
    return f"{h:02d}:{m:02d}:{s:02d}{';' if drop else ':'}{f:02d}"


def offset_timecode(tc, offset, fps):
    """Return timecode `tc` advanced by `offset` frames, or None if it can't be parsed."""
    if not tc:
        return None
    try:
        fps_base = max(1, int(round(float(fps))))
        drop = ";" in tc and fps_base in (30, 60)
        return _frames_to_timecode(_timecode_to_frames(tc, fps_base, drop) + offset, fps_base, drop)
    except (ValueError, ZeroDivisionError):
        return None


def _find_timecode(container, vs):
    for meta in [vs.metadata, container.metadata] + [s.metadata for s in container.streams]:
        tc = meta.get("timecode")
        if tc:
            return tc
    return None


def _first_frame_rotation(container, vs):
    try:
        for frame in container.decode(vs):
            return int(round(frame.rotation or 0)) % 360
    except (av.FFmpegError, AttributeError):
        pass
    return 0


def probe(path):
    """Read stream properties without decoding the whole clip."""
    with av.open(path) as container:
        if not container.streams.video:
            raise ValueError(f"No video stream in {os.path.basename(path)}")
        vs = container.streams.video[0]
        cc = vs.codec_context
        fmt = cc.format
        bits = max((c.bits for c in fmt.components), default=8) if fmt else 8
        has_alpha = bool(fmt) and any(c.is_alpha for c in fmt.components)
        fps = vs.average_rate or vs.guessed_rate or vs.base_rate or Fraction(24)
        duration = float(vs.duration * vs.time_base) if vs.duration else (
            container.duration / av.time_base if container.duration else 0.0)
        frames = vs.frames or int(round(duration * float(fps)))
        audio = container.streams.audio[0] if container.streams.audio else None
        info = {
            "path": path,
            "file": os.path.basename(path),
            "size_mb": os.path.getsize(path) / 2**20,
            "container": container.format.long_name,
            "codec": cc.codec.long_name if cc.codec else cc.name,
            "codec_name": cc.name,
            "profile": cc.profile,
            "pix_fmt": fmt.name if fmt else "unknown",
            "is_rgb": bool(fmt) and fmt.is_rgb,
            "full_range": (fmt.name.startswith("yuvj") if fmt else False) or _enum_int(cc.color_range) == 2,
            "bits": bits,
            "has_alpha": has_alpha,
            "coded_width": cc.width,
            "coded_height": cc.height,
            "sar": vs.sample_aspect_ratio,
            "fps": fps,
            "frames": frames,
            "duration": duration,
            "bit_rate": container.bit_rate,
            "colorspace": _enum_int(cc.colorspace),
            "primaries_id": _enum_int(cc.color_primaries),
            "trc_id": _enum_int(cc.color_trc),
            "colorspace_name": _color_name(COLORSPACE_NAMES, cc.colorspace),
            "primaries": _color_name(PRIMARIES_NAMES, cc.color_primaries),
            "trc": _color_name(TRC_NAMES, cc.color_trc),
            "timecode": _find_timecode(container, vs),
            "nuke_colorspace": container.metadata.get("uk.co.thefoundry.Colorspace"),
            "encoder": container.metadata.get("encoder") or vs.metadata.get("encoder"),
            "audio": None,
        }
        if audio is not None:
            info["audio"] = {"codec": audio.codec_context.name, "sample_rate": audio.rate,
                             "channels": audio.channels, "layout": audio.layout.name}
        info["rotation"] = _first_frame_rotation(container, vs)
    swap = info["rotation"] in (90, 270)
    info["width"] = info["coded_height"] if swap else info["coded_width"]
    info["height"] = info["coded_width"] if swap else info["coded_height"]
    info["colorspace_label"], info["colorspace_source"] = detect_colorspace(info)
    return info


def info_json(path):
    """JSON-safe subset of probe() for the frontend."""
    info = probe(path)
    fps = info["fps"]
    return {
        "file": info["file"], "codec": info["codec_name"], "profile": info["profile"], "pix_fmt": info["pix_fmt"],
        "bits": info["bits"], "has_alpha": info["has_alpha"], "width": info["width"], "height": info["height"],
        "fps": float(fps), "fps_rational": f"{fps.numerator}/{fps.denominator}", "frames": info["frames"],
        "duration": info["duration"], "timecode": info["timecode"], "rotation": info["rotation"],
        "colorspace": info["colorspace_label"], "colorspace_source": info["colorspace_source"],
        "has_audio": info["audio"] is not None, "audio": info["audio"],
    }


def format_info(info, loaded=None):
    fps = info["fps"]
    lines = [
        f"File:        {info['file']} ({info['size_mb']:.1f} MB)",
        f"Container:   {info['container']}",
        f"Codec:       {info['codec']}" + (f" [{info['profile']}]" if info["profile"] else ""),
        f"Pixel fmt:   {info['pix_fmt']}  ({info['bits']}-bit{', alpha' if info['has_alpha'] else ''}"
        f"{', full range' if info['full_range'] else ''})",
        f"Resolution:  {info['width']}x{info['height']}"
        + (f"  (rotated {info['rotation']}°, coded {info['coded_width']}x{info['coded_height']})" if info["rotation"] else ""),
    ]
    if info["sar"] and info["sar"] != 1:
        lines.append(f"Pixel aspect: {info['sar']} (anamorphic)")
    lines += [
        f"Frame rate:  {float(fps):.3f} fps ({fps.numerator}/{fps.denominator})",
        f"Frames:      {info['frames']}",
        f"Duration:    {info['duration']:.3f} s",
        f"Timecode:    {info['timecode'] or 'none'}",
        f"Color space: {info['colorspace_label']}  (from {info['colorspace_source']})",
        f"Color tags:  matrix {info['colorspace_name']}, primaries {info['primaries']}, transfer {info['trc']}",
    ]
    if info["bit_rate"]:
        lines.append(f"Bit rate:    {info['bit_rate'] / 1e6:.1f} Mb/s")
    if info["encoder"]:
        lines.append(f"Encoder:     {info['encoder']}")
    a = info["audio"]
    lines.append(f"Audio:       {a['codec']}, {a['sample_rate']} Hz, {a['channels']} ch ({a['layout']})" if a else "Audio:       none")
    if loaded:
        lines += ["", "--- Loaded ---"] + [f"{k}: {v}" for k, v in loaded.items()]
    return "\n".join(lines)


def _target_size(width, height, max_side, divisible_by):
    if max_side > 0 and max(width, height) > max_side:
        scale = max_side / max(width, height)
        width, height = max(1, round(width * scale)), max(1, round(height * scale))
    if divisible_by > 1:
        width = max(divisible_by, width // divisible_by * divisible_by)
        height = max(divisible_by, height // divisible_by * divisible_by)
    return width, height


def _reformat_args(info, width, height, pix_fmt, resize_filter="lanczos", yuv_matrix="auto"):
    args = {"width": width, "height": height, "format": pix_fmt,
            "interpolation": RESIZE_FILTERS[resize_filter] | Interpolation.ACCURATE_RND | Interpolation.FULL_CHR_H_INT}
    if not info["is_rgb"]:
        if yuv_matrix != "auto":
            matrix = MATRIX_OVERRIDES[yuv_matrix]
        else:
            matrix = YUV_MATRIX.get(info["colorspace"]) or (
                Colorspace.ITU709 if info["coded_height"] >= 720 else Colorspace.ITU601)
        args.update(src_colorspace=matrix, dst_colorspace=matrix,
                    src_color_range=ColorRange.JPEG if info["full_range"] else ColorRange.MPEG,
                    dst_color_range=ColorRange.JPEG)
    return args


def _iter_indexed_frames(container, vs, fps, start_frame):
    """Yield (frame_index, frame), seeking near start_frame when timestamps allow it."""
    tb = vs.time_base
    start_pts = vs.start_time or 0
    if start_frame > 0 and tb:
        container.seek(start_pts + int(start_frame / fps / tb), stream=vs, backward=True, any_frame=False)
    counter = None
    for frame in container.decode(vs):
        if frame.pts is not None and tb:
            yield int(round(float((frame.pts - start_pts) * tb * fps))), frame
        else:
            # No timestamps: fall back to counting from the very start.
            if counter is None:
                if start_frame > 0:
                    container.seek(0, stream=vs)
                    yield from _iter_counted(container, vs)
                    return
                counter = 0
            yield counter, frame
            counter += 1


def _iter_counted(container, vs):
    for i, frame in enumerate(container.decode(vs)):
        yield i, frame


def _select_frames(container, vs, fps, start_frame, frame_load_cap, select_every_nth):
    """Yield (frame_index, frame) for exactly the frames the loader keeps."""
    count = 0
    for idx, frame in _iter_indexed_frames(container, vs, fps, start_frame):
        if idx < start_frame or (idx - start_frame) % select_every_nth:
            continue
        yield idx, frame
        count += 1
        if frame_load_cap and count >= frame_load_cap:
            return


def _load_audio(path, start_sec, end_sec):
    with av.open(path) as container:
        if not container.streams.audio:
            return None
        stream = container.streams.audio[0]
        resampler = av.AudioResampler(format="fltp")
        chunks, first_time = [], None
        for frame in container.decode(stream):
            for out in resampler.resample(frame):
                if first_time is None:
                    first_time = out.time or 0.0
                chunks.append(out.to_ndarray())
        for out in resampler.resample(None):
            chunks.append(out.to_ndarray())
        if not chunks:
            return None
        rate = stream.rate
        samples = np.concatenate(chunks, axis=1)
        a = max(0, int(round((start_sec - (first_time or 0.0)) * rate)))
        b = max(a, int(round((end_sec - (first_time or 0.0)) * rate)))
        if b <= a:
            return None
        waveform = torch.from_numpy(np.ascontiguousarray(samples[:, a:b])).float().unsqueeze(0)
        return {"waveform": waveform, "sample_rate": rate}


def silent_audio(seconds):
    samples = max(1, int(round(seconds * SILENT_SAMPLE_RATE)))
    return {"waveform": torch.zeros((1, SILENT_CHANNELS, samples), dtype=torch.float32),
            "sample_rate": SILENT_SAMPLE_RATE}


_preview_locks = {}
_preview_locks_guard = threading.Lock()


def build_preview(path, start_frame=0, frame_load_cap=0, select_every_nth=1, auto_rotate=True):
    """Encode the exact frames the loader would keep into a small browser-playable H.264 MP4.

    Plays at source fps / select_every_nth so timing matches the loaded batch. Cached in the temp folder.
    """
    st = os.stat(path)
    key = hashlib.sha1(f"{os.path.abspath(path)}|{st.st_mtime_ns}|{st.st_size}|{start_frame}|{frame_load_cap}|"
                       f"{select_every_nth}|{auto_rotate}|{PREVIEW_MAX_SIDE}|v1".encode()).hexdigest()[:20]
    out_dir = os.path.join(folder_paths.get_temp_directory(), "vfxshowdown_preview")
    out_path = os.path.join(out_dir, key + ".mp4")
    with _preview_locks_guard:
        lock = _preview_locks.setdefault(key, threading.Lock())
    with lock:
        if os.path.exists(out_path):
            return out_path
        os.makedirs(out_dir, exist_ok=True)
        info = probe(path)
        fps = info["fps"]
        if info["frames"] and start_frame >= info["frames"]:
            raise ValueError(f"start_frame {start_frame} is past the end of the clip ({info['frames']} frames).")
        width, height = _target_size(info["coded_width"], info["coded_height"], PREVIEW_MAX_SIDE, 2)
        rotation = info["rotation"] if auto_rotate else 0
        out_w, out_h = (height, width) if rotation in (90, 270) else (width, height)
        args = _reformat_args(info, width, height, "rgb24", "bilinear")
        rate = Fraction(fps) / select_every_nth
        tmp_path = f"{out_path}.{threading.get_ident()}.tmp.mp4"
        written = 0
        with av.open(path) as src, av.open(tmp_path, "w", format="mp4", options={"movflags": "+faststart"}) as dst:
            vs = src.streams.video[0]
            vs.thread_type = "AUTO"
            stream = dst.add_stream("h264", rate=rate)
            stream.width, stream.height, stream.pix_fmt = out_w, out_h, "yuv420p"
            stream.options = {"preset": "veryfast", "crf": "20"}
            cc = stream.codec_context
            for attr in ("color_primaries", "color_trc", "colorspace"):
                try:
                    setattr(cc, attr, 1)  # tag as bt709 so browsers decode the colors we encoded
                except (AttributeError, TypeError, ValueError):
                    pass
            for _, frame in _select_frames(src, vs, fps, start_frame, frame_load_cap, select_every_nth):
                arr = frame.reformat(**args).to_ndarray()
                if rotation:
                    arr = np.rot90(arr, k=rotation // 90)
                yuv = av.VideoFrame.from_ndarray(np.ascontiguousarray(arr), format="rgb24").reformat(
                    format="yuv420p", dst_colorspace=Colorspace.ITU709, dst_color_range=ColorRange.MPEG)
                yuv.pts = written
                yuv.time_base = 1 / rate
                for packet in stream.encode(yuv):
                    dst.mux(packet)
                written += 1
            for packet in stream.encode():
                dst.mux(packet)
        if not written:
            os.remove(tmp_path)
            raise ValueError("No frames in the selected range.")
        os.replace(tmp_path, out_path)
        return out_path


class LoadMOV:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "video": (list_video_files(), {
                          "tooltip": "Video file from the ComfyUI input folder. .mov files are listed first."}),
                "start_frame": ("INT", {"default": 0, "min": 0, "max": 10**7, "step": 1,
                                "tooltip": "First frame to load (0-based, relative to the clip start)."}),
                "frame_load_cap": ("INT", {"default": 0, "min": 0, "max": 10**7, "step": 1,
                                   "tooltip": "Maximum number of frames to load. 0 = all. The preview plays only these frames."}),
                "select_every_nth": ("INT", {"default": 1, "min": 1, "max": 1000, "step": 1,
                                     "tooltip": "Keep every Nth frame (2 = half the frames)."}),
                "max_side": ("INT", {"default": 0, "min": 0, "max": 16384, "step": 8,
                             "tooltip": "Downscale so the longest side fits this size. 0 = native resolution."}),
                "divisible_by": ("INT", {"default": 1, "min": 1, "max": 256, "step": 1,
                                 "tooltip": "Resize width/height down to a multiple of this (8/16/32/64 for models). 1 = off."}),
                "resize_filter": (list(RESIZE_FILTERS), {"default": "lanczos"}),
                "bit_depth": (["auto", "8-bit", "16-bit"], {"default": "auto",
                              "tooltip": "auto decodes 10/12-bit sources (ProRes, DNxHR) at 16-bit precision instead of crushing to 8-bit."}),
                "yuv_matrix": (["auto"] + list(MATRIX_OVERRIDES), {"default": "auto",
                               "tooltip": "YUV->RGB matrix. auto uses the file's tag, or Rec.709 for HD/UHD and Rec.601 for SD when untagged."}),
                "auto_rotate": ("BOOLEAN", {"default": True,
                                "tooltip": "Apply the rotation stored by phones/cameras."}),
                "load_audio": ("BOOLEAN", {"default": True,
                               "tooltip": "Use the clip's audio. Clips without audio (or with this off) output silence automatically."}),
            },
        }

    RETURN_TYPES = ("IMAGE", "AUDIO", "FLOAT", "INT", "INT", "INT", "STRING")
    RETURN_NAMES = ("images", "audio", "fps", "frame_count", "width", "height", "info")
    OUTPUT_TOOLTIPS = (
        "RGB frames, float 0-1.",
        "The clip's audio trimmed to the loaded frames. Clips without audio output stereo 44.1 kHz silence "
        "of the same length, so no Empty Audio node is needed.",
        "Frame rate of the loaded frames (source fps / select_every_nth).",
        "Number of frames loaded.",
        "Width of the loaded frames.",
        "Height of the loaded frames.",
        "Clip report: codec, color space, timecode, audio and what was loaded.",
    )
    FUNCTION = "load"
    CATEGORY = "VFXShowdown"
    DESCRIPTION = "Load a .mov (or other video) with fps, resolution, frame count, color space, timecode and audio."

    def load(self, video, start_frame, frame_load_cap, select_every_nth, max_side, divisible_by,
             resize_filter, bit_depth, yuv_matrix, auto_rotate, load_audio):
        path = folder_paths.get_annotated_filepath(video)
        info = probe(path)
        fps = info["fps"]

        total = info["frames"]
        if total and start_frame >= total:
            raise ValueError(f"start_frame {start_frame} is past the end of the clip ({total} frames).")
        remaining = max(1, total - start_frame) if total else 0
        expected = math.ceil(remaining / select_every_nth) if remaining else 0
        if frame_load_cap > 0:
            expected = min(expected, frame_load_cap) if expected else frame_load_cap

        width, height = _target_size(info["coded_width"], info["coded_height"], max_side, divisible_by)
        rotation = info["rotation"] if auto_rotate else 0
        out_w, out_h = (height, width) if rotation in (90, 270) else (width, height)

        high_bit = bit_depth == "16-bit" or (bit_depth == "auto" and info["bits"] > 8)
        if expected:
            # float32 RGB output plus the compact decoded frames held until conversion
            per_pixel = 3 * 4 + 3 * (2 if high_bit else 1)
            needed = expected * out_w * out_h * per_pixel
            available = psutil.virtual_memory().available
            if needed > available * 0.9:
                raise MemoryError(
                    f"Loading {expected} frames at {out_w}x{out_h} needs ~{needed / 2**30:.1f} GB RAM but only "
                    f"{available / 2**30:.1f} GB is free. Lower frame_load_cap, raise select_every_nth or set max_side.")

        pix_fmt = "rgb48le" if high_bit else "rgb24"
        reformat_args = _reformat_args(info, width, height, pix_fmt, resize_filter, yuv_matrix)

        raw, indices = [], []
        pbar = comfy.utils.ProgressBar(expected or 1)
        with av.open(path) as container:
            vs = container.streams.video[0]
            vs.thread_type = "AUTO"
            for idx, frame in _select_frames(container, vs, fps, start_frame, frame_load_cap, select_every_nth):
                comfy.model_management.throw_exception_if_processing_interrupted()
                arr = frame.reformat(**reformat_args).to_ndarray()
                if rotation:
                    # FFmpeg rotation is counter-clockwise; np.rot90 with k>0 also rotates counter-clockwise.
                    arr = np.ascontiguousarray(np.rot90(arr, k=rotation // 90))
                raw.append(arr)
                indices.append(idx)
                pbar.update(1)

        if not raw:
            raise ValueError(f"No frames decoded from {video} starting at frame {start_frame}.")

        scale = 65535.0 if high_bit else 255.0
        n, h, w = len(raw), raw[0].shape[0], raw[0].shape[1]
        images = torch.empty((n, h, w, 3), dtype=torch.float32)
        for i in range(n):
            images[i] = torch.from_numpy(raw[i].astype(np.float32 if high_bit else np.uint8, copy=False)).float() / scale
            raw[i] = None

        loaded_fps = fps / select_every_nth
        start_sec = indices[0] / float(fps)
        end_sec = (indices[-1] + 1) / float(fps)
        audio = None
        if load_audio and info["audio"]:
            try:
                audio = _load_audio(path, start_sec, end_sec)
            except av.FFmpegError as e:
                print(f"[VFXShowdown] Could not decode audio of {video}, using silence instead: {e}")
        has_audio = audio is not None
        if not has_audio:
            audio = silent_audio(end_sec - start_sec)

        start_tc = offset_timecode(info["timecode"], indices[0], fps) or ""
        if not info["audio"]:
            audio_note = " (clip has no audio -> silence)"
        elif not has_audio:
            audio_note = " (silence)"
        else:
            audio_note = ""
        report = format_info(info, {
            "frames": f"{n} (source frames {indices[0]}-{indices[-1]}, every {select_every_nth})",
            "size": f"{w}x{h}",
            "fps": f"{float(loaded_fps):.3f}",
            "precision": f"{'16' if high_bit else '8'}-bit decode -> float32",
            "yuv->rgb": "n/a (RGB source)" if info["is_rgb"] else
                        f"{reformat_args['src_colorspace'].name}, {'full' if info['full_range'] else 'limited'} range",
            "timecode": f"{start_tc or 'none'} -> {offset_timecode(info['timecode'], indices[-1], fps) or 'none'}",
            "audio": f"{audio['waveform'].shape[-1] / audio['sample_rate']:.2f} s{audio_note}",
            "memory": f"{images.numel() * 4 / 2**30:.2f} GB",
        })
        return (images, audio, float(loaded_fps), n, w, h, report)

    @classmethod
    def IS_CHANGED(cls, video, **kwargs):
        path = folder_paths.get_annotated_filepath(video)
        st = os.stat(path)
        return f"{st.st_mtime_ns}-{st.st_size}"

    @classmethod
    def VALIDATE_INPUTS(cls, video, **kwargs):
        if not folder_paths.exists_annotated_filepath(video):
            return f"Invalid video file: {video}"
        return True


class MOVInfo:
    """Inspect a clip without decoding it, e.g. to plan frame ranges before loading."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"video": (list_video_files(),)}}

    RETURN_TYPES = ("FLOAT", "INT", "INT", "INT", "FLOAT", "STRING", "BOOLEAN", "STRING", "STRING", "BOOLEAN")
    RETURN_NAMES = ("fps", "frame_count", "width", "height", "duration", "timecode", "has_alpha", "info",
                    "colorspace", "has_audio")
    FUNCTION = "inspect"
    CATEGORY = "VFXShowdown"
    OUTPUT_NODE = True
    DESCRIPTION = "Read fps, resolution, frame count, duration, timecode, color space, codec and audio from a video file."

    def inspect(self, video):
        info = probe(folder_paths.get_annotated_filepath(video))
        report = format_info(info)
        return {"ui": {"text": [report]},
                "result": (float(info["fps"]), info["frames"], info["width"], info["height"],
                           info["duration"], info["timecode"] or "", info["has_alpha"], report,
                           info["colorspace_label"], info["audio"] is not None)}

    IS_CHANGED = LoadMOV.IS_CHANGED
    VALIDATE_INPUTS = LoadMOV.VALIDATE_INPUTS


NODE_CLASS_MAPPINGS = {"VFXShowdown_LoadMOV": LoadMOV, "VFXShowdown_MOVInfo": MOVInfo}
NODE_DISPLAY_NAME_MAPPINGS = {"VFXShowdown_LoadMOV": "Load MOV (VFXShowdown)", "VFXShowdown_MOVInfo": "MOV Info (VFXShowdown)"}
