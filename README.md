# ComfyUI VFXShowdown

VFXShowdown custom nodes for ComfyUI.

## Install

Search for **VFXShowdown** in ComfyUI Manager, or clone this repository into `ComfyUI/custom_nodes`, run
`pip install -r requirements.txt` with ComfyUI's Python and restart ComfyUI.

## Load MOV (VFXShowdown)

Loads QuickTime `.mov` files (ProRes 422/4444, DNxHD/HR, H.264/HEVC, MJPEG, PNG, Animation/qtrle, ...)
with PyAV. Other video files in `input/` (mp4, mxf, mkv, avi, webm) work too; `.mov` files are listed first.

| Input | What it does |
|---|---|
| video | File from `ComfyUI/input`. Use the upload button or drag a file onto the node |
| start_frame | First frame to load, 0-based. Uses seeking, so late start frames are fast |
| frame_load_cap | Max frames to load, 0 = all |
| select_every_nth | Keep every Nth frame |
| max_side | Downscale so the longest side fits, 0 = native |
| divisible_by | Resize to a multiple of 8/16/32/64 for models, 1 = off |
| resize_filter | lanczos / bicubic / bilinear / area |
| bit_depth | auto keeps 10/12-bit sources at 16-bit precision instead of 8-bit |
| yuv_matrix | auto reads the file's tag (Rec.709 for untagged HD, Rec.601 for SD); override if a file is mistagged |
| auto_rotate | Applies phone/camera rotation metadata |
| load_audio | Uses the clip's audio, trimmed to the loaded frames |

Outputs: `images`, `audio`, `fps` (source fps / select_every_nth), `frame_count`, `width`, `height`,
`info` (text report with codec, color space, timecode and audio).

**Audio:** clips without audio (typical VFX renders) automatically output stereo 44.1 kHz silence matching the
loaded length, the same as ComfyUI's Empty Audio node, so video save nodes never fail on a missing audio input.

**Range preview:** the node's player plays only the frames that will be loaded (start_frame, frame_load_cap,
select_every_nth, rotation) at the loaded frame rate, with a frame counter showing the batch frame and the source
frame. It is a small H.264 proxy built on the server, so ProRes and other codecs the browser can't play also preview.
Proxies are cached in `ComfyUI/temp/vfxshowdown_preview` (cleared when ComfyUI restarts).

**Color space:** detected from Nuke's colorspace metadata when it names a space, otherwise from the file's
color tags (primaries / transfer / matrix): Rec.709, sRGB, Rec.601, Rec.2020, Rec.2100 PQ/HLG, Display P3, DCI-P3,
linear, ACES, log curves. Untagged files are marked "(assumed)". Shown on the node and in `info`.

A RAM check runs before decoding and stops with a clear message if the frames would not fit.

## MOV Info (VFXShowdown)

Reads fps, frame count, resolution, duration, timecode, alpha, color space, codec, pixel format and audio
without decoding the clip, and previews the whole clip.


## Mask Crop / Mask Uncrop (VFXShowdown)

Cut the region around a masked subject out of a video, process it, and paste it back. They work on any IMAGE, SDR or
HDR: resampling is float bicubic (never 8-bit) and values are not clamped.

| Node | What it does |
|---|---|
| Mask Crop | `tracked`: a constant-size box that holds still and moves only when the subject would leave it. `static`: one box for the whole shot. `crop_scale` = box size as a multiple of the subject, `megapixels` resamples the crop (negative = about that many MP, positive = at least, 0 = source pixels). Outputs crops, cropped masks and bboxes |
| Mask Uncrop | Pastes crops back with a feathered border, optionally confined by the cropped mask. Pixels outside the paste keep their exact values |
| Smooth Chunk Seams | Video VAEs that work in temporal blocks (MiniMax H3: 17 frames) make generated content jump where blocks meet. At each block start it measures the per-pixel jump the surrounding motion does not explain and spreads it over `spread` frames on both sides. Put it right after the VAE decode |
| Match To Source | Corrects a regenerated frame to its source: the difference outside the mask is measured on every frame and removed as a smooth correction that also runs through the masked area, so a pasted fill has no tone step at its edge. Use after the decode when the model regenerates the whole frame (e.g. the MiniMax H3 Person Remover LoRA) |

## HDR / EXR (VFXShowdown)

Separate nodes, so a workflow can be SDR or HDR without changing the crop/paste part.

| Node | What it does |
|---|---|
| Load EXR | Loads a `.exr` still or a folder of frames at full precision (half or float). `images` are the file's own RGB values, unclamped. `exr_info` remembers the source files. `video_info` plugs into nodes that expect a VHS loader |
| HDR To View | Turns HDR frames into [0, 1] frames an SDR model can work on, through a reversible view. `hdr_view` carries the settings |
| View To HDR | The inverse: brings view frames (e.g. a decoded fill) back to the plate's HDR values. Highlights are capped at the plate's peak |
| Save EXR Match Source | Writes each frame as a copy of its source EXR: same pixel type (half stays half, float stays float), channels, alpha, header, chromaticities, compression and frame number. Only RGB values that changed are replaced. Options below override that |
| VAE Loader float32 | Loads a VAE with float32 encode/decode |

Save EXR options (all `match source` by default, which keeps the bit-exact copy):

| Option | What it does |
|---|---|
| bit_depth | `16-bit half` or `32-bit float` for every channel. Half to float is lossless; float to half rounds |
| color_space | Convert to `srgb_linear`, `acescg`, `acescct` or `aces2065_1` and tag the header (chromaticities + colorSpace). Changes every pixel. Connect `hdr_view` if the source space was set by hand in HDR To View |
| compression | Lossless `none`, `rle`, `zips`, `zip`, `piz`; lossy `pxr24`, `b44`, `b44a`, `dwaa`, `dwab` |
| keep_extra_channels | Off writes RGB only, dropping alpha and AOVs |
| frame_start | Renumber from e.g. 1001; -1 keeps the source frame numbers |

Source spaces: `auto` (from the EXR header), `srgb_linear`, `acescg`, `acescct`, `aces2065_1`.
Views: `hdr_log` (default; a log curve fitted to the shot, so highlights keep their full range), `srgb_rolloff` (normal-looking footage, only for plates that barely go above 1.0: it crushes real highlights and the fill comes back blocky) and `acescct` (fixed ACES log).

Highlights of a generated fill: an SDR model paints the brightest thing it sees as flat, colourless clipped white. Two controls deal with that. HDR To View `headroom` (2 stops) leaves range free above the plate's peak so the model paints highlights with a gradient. View To HDR `rebuild_clipped` (1.5 stops) then fits them to the plate: areas the model still clipped (a sun, a lamp) take the colour of the lit rim around them and get a smooth dome that peaks at the plate's own peak, like highlight reconstruction on clipped camera footage. 0 = only roll off.

HDR inpaint chain: Load EXR → HDR To View → (mask, Mask Crop, model, decode) → View To HDR → Mask Uncrop into the
Load EXR images → Save EXR. Mask Uncrop on HDR values blends in linear light for linear EXRs.

Limits: single-part scanline/tiled EXR (no deep or multi-part). With `srgb_rolloff` the fill is limited to the Rec.709 gamut.

## Texture (VFXShowdown)

Run an image-to-material model (Comfy Tatami, Marigold V2) on 2K and 4K textures on a 16 GB card, and save the maps as
versioned 16/32-bit files. Example workflow: `example_workflows/image_tatami_i2mat_16bit.json`.

| Node | What it does |
|---|---|
| Texture Tiles 1K/2K/4K | Resizes the texture and splits it into overlapping tiles, plus a small overview of the whole texture. `tileable` reads tiles across the edges, so the maps repeat like the source. `seam_blend` turns a normal photo into a repeating texture first, by blending opposite edges over that percentage of each side (0 = off, for a texture that already repeats). `rotation` hides the repeat on large surfaces: the map is filled with `rotation_copies` x `rotation_copies` copies of the texture, each shifted and turned by a random angle up to that many degrees, and still repeats as a whole. `detail` high processes at 2x and reduces the maps to `size`, which keeps more fine grain. `upscale_model` is used only when the source is smaller than the processed size |
| Texture Encode | VAE-encodes the tiles one by one and groups the latents. `tiles_at_once` sets how many the sampler handles per call: higher is faster, lower uses less VRAM |
| Texture Merge | Joins the decoded tiles: fine detail from the tiles, overall tone and shape from the overview. `scale + offset` for height, `offset` for everything else. Put it right after VAE Decode, before any post-process |
| Texture Detail | Puts back the fine grain the model smooths away, taken from the `source` output of Texture Tiles. `color_detail` for basecolor, `relief_detail` for height and normal. The relief is estimated from light and dark. Put it right before Save Textures |
| Version Name | Builds `<out_folder>/<out_name>_v<Versions>`. `Versions` counts up after each run |
| Save Textures 16-bit | Writes basecolor, normal, height, roughness and AO as EXR (16-bit half or 32-bit float), 16-bit PNG, or both. Height defaults to 32-bit float in EXR. Basecolor is scene-linear in EXR and sRGB in PNG; the other maps are raw data, and height, roughness and AO have 1 channel. Never overwrites. **Open texture folder** opens the folder of the last run (Windows), or shows its path (macOS, Linux) |
