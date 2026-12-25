import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

// Widgets that change which frames get loaded (and therefore what the preview shows).
const RANGE_WIDGETS = ["video", "start_frame", "frame_load_cap", "select_every_nth", "auto_rotate"];
const VIDEO_EXTENSIONS = [".mov", ".qt", ".mp4", ".m4v", ".mxf", ".mkv", ".avi", ".webm"];
const INFO_HEIGHT = 84;

function widget(node, name) {
  return node.widgets?.find((w) => w.name === name);
}

function widgetValue(node, name, fallback) {
  const w = widget(node, name);
  return w ? w.value : fallback;
}

function isVideoFile(file) {
  const name = file.name.toLowerCase();
  return VIDEO_EXTENSIONS.some((ext) => name.endsWith(ext)) || file.type.startsWith("video/");
}

// The frames the loader keeps, mirroring LoadMOV.load().
function selection(node, info) {
  const start = widgetValue(node, "start_frame", 0);
  const cap = widgetValue(node, "frame_load_cap", 0);
  const nth = widgetValue(node, "select_every_nth", 1);
  let count = Math.ceil(Math.max(0, (info.frames || 0) - start) / nth);
  if (cap > 0) count = Math.min(count, cap);
  return { start, nth, count, last: start + Math.max(0, count - 1) * nth };
}

function renderInfo(node, state = "") {
  const info = node.__mov.info;
  const lines = [];
  if (!info) {
    lines.push(state);
  } else if (info.error) {
    lines.push(`Could not read clip: ${info.error}`);
  } else {
    if (node.__mov.isLoader) {
      const s = selection(node, info);
      const secs = s.count > 0 ? (s.last - s.start + 1) / info.fps : 0;
      lines.push(s.count > 0
        ? `Loading ${s.count} of ${info.frames} frames  (${s.start}–${s.last}${s.nth > 1 ? `, every ${s.nth}` : ""})  ·  ${secs.toFixed(2)} s`
        : `Loading 0 of ${info.frames} frames`);
    } else {
      lines.push(`${info.frames} frames  ·  ${info.duration.toFixed(2)} s`);
    }
    lines.push(`${info.width}x${info.height}  ·  ${+info.fps.toFixed(3)} fps  ·  ${info.codec} ${info.bits}-bit${info.has_alpha ? " + alpha" : ""}`);
    lines.push(`Color space: ${info.colorspace}  (${info.colorspace_source})`);
    lines.push((info.has_audio
      ? `Audio: ${info.audio.sample_rate} Hz, ${info.audio.channels} ch`
      : "Audio: none → silent audio output") + `  ·  TC ${info.timecode || "none"}`);
    if (state) lines.push(state);
  }
  node.__mov.infoEl.textContent = lines.join("\n");
}

function updateFrameLabel(node) {
  const { video, frameEl, info } = node.__mov;
  if (!info || info.error || !video.duration) {
    frameEl.textContent = "";
    return;
  }
  if (!node.__mov.isLoader) {
    frameEl.textContent = `frame ${Math.min(info.frames - 1, Math.floor(video.currentTime * info.fps + 1e-3))}`;
    return;
  }
  const s = selection(node, info);
  const i = Math.min(s.count - 1, Math.floor((video.currentTime * info.fps) / s.nth + 1e-3));
  frameEl.textContent = `${i + 1} / ${s.count}   ·   source frame ${s.start + i * s.nth}`;
}

function resizeToVideo(node) {
  const { video } = node.__mov;
  if (!video.videoWidth) return;
  node.__mov.aspect = video.videoHeight / video.videoWidth;
  node.setSize([node.size[0], node.computeSize([node.size[0], node.size[1]])[1]]);
  node.setDirtyCanvas(true, true);
}

async function refresh(node) {
  const mov = node.__mov;
  const filename = widgetValue(node, "video", "");
  if (!filename) return;
  const token = ++mov.token;

  if (mov.infoFile !== filename) {
    mov.info = null;
    renderInfo(node, "Reading clip…");
    try {
      const res = await api.fetchApi(`/vfxshowdown/info?filename=${encodeURIComponent(filename)}`);
      mov.info = await res.json();
    } catch (e) {
      mov.info = { error: String(e) };
    }
    if (token !== mov.token) return;
    mov.infoFile = filename;
  }
  if (mov.info?.error) {
    renderInfo(node);
    return;
  }
  if (mov.isLoader && selection(node, mov.info).count === 0) {
    mov.previewUrl = null;
    mov.video.removeAttribute("src");
    mov.video.load();
    renderInfo(node, `⚠ start_frame is past the end of the clip (${mov.info.frames} frames) — nothing to load.`);
    return;
  }

  const params = new URLSearchParams({ filename });
  if (mov.isLoader) {
    for (const name of ["start_frame", "frame_load_cap", "select_every_nth", "auto_rotate"]) {
      params.set(name, widgetValue(node, name, ""));
    }
  }
  const url = api.apiURL(`/vfxshowdown/preview?${params}`);
  if (url === mov.previewUrl) {
    renderInfo(node);
    return;
  }
  mov.previewUrl = url;
  renderInfo(node, "Building preview of the selected frames…");
  mov.video.src = url;
  mov.video.play().catch(() => {});
}

function scheduleRefresh(node, delay = 350) {
  clearTimeout(node.__mov.timer);
  node.__mov.timer = setTimeout(() => refresh(node), delay);
}

async function uploadFile(node, file) {
  const body = new FormData();
  body.append("image", file);  // ComfyUI's upload endpoint takes any file in the "image" field
  body.append("type", "input");
  renderInfo(node, `Uploading ${file.name}…`);
  const res = await api.fetchApi("/upload/image", { method: "POST", body });
  if (res.status !== 200) {
    renderInfo(node, `Upload failed: ${res.status} ${res.statusText}`);
    return;
  }
  const data = await res.json();
  const path = data.subfolder ? `${data.subfolder}/${data.name}` : data.name;
  const w = widget(node, "video");
  if (!w.options.values.includes(path)) w.options.values.push(path);
  w.value = path;
  w.callback?.(path);
}

function setup(node, isLoader) {
  const container = document.createElement("div");
  container.style.cssText = "display:flex; flex-direction:column; gap:4px; width:100%; height:100%;";

  const stage = document.createElement("div");
  stage.style.cssText = "position:relative; flex:1 1 auto; min-height:0; background:#000; border-radius:4px; overflow:hidden;";
  const video = document.createElement("video");
  Object.assign(video, { controls: true, loop: true, muted: true, autoplay: true, playsInline: true });
  video.style.cssText = "width:100%; height:100%; object-fit:contain; display:block;";
  const frameEl = document.createElement("div");
  frameEl.style.cssText =
    "position:absolute; top:4px; left:4px; padding:1px 6px; border-radius:3px; pointer-events:none;" +
    "font:11px ui-monospace, Consolas, monospace; color:#fff; background:rgba(0,0,0,0.6);";
  stage.append(video, frameEl);

  const infoEl = document.createElement("div");
  infoEl.style.cssText =
    `flex:0 0 ${INFO_HEIGHT}px; font:11px/1.45 ui-monospace, Consolas, monospace; white-space:pre-wrap;` +
    "padding:4px 6px; color:var(--descrip-text, #aaa); background:rgba(0,0,0,0.25); border-radius:4px; overflow:hidden;";
  container.append(stage, infoEl);

  node.__mov = { isLoader, video, frameEl, infoEl, info: null, infoFile: null, previewUrl: null, token: 0, aspect: 9 / 16 };

  // File picker for uploads (sits where the built-in upload button used to be).
  const picker = document.createElement("input");
  Object.assign(picker, { type: "file", accept: VIDEO_EXTENSIONS.join(",") + ",video/*" });
  picker.style.display = "none";
  picker.onchange = () => picker.files[0] && uploadFile(node, picker.files[0]);
  document.body.append(picker);
  node.addWidget("button", "choose video to upload", "video", () => picker.click(), { serialize: false });

  node.addDOMWidget("mov_preview", "mov_preview", container, {
    serialize: false,
    getMinHeight: () => INFO_HEIGHT + 4 + Math.max(80, (node.size[0] - 20) * node.__mov.aspect),
  });

  video.addEventListener("loadedmetadata", () => resizeToVideo(node));
  video.addEventListener("loadeddata", () => renderInfo(node));
  video.addEventListener("timeupdate", () => updateFrameLabel(node));
  video.addEventListener("seeked", () => updateFrameLabel(node));
  if (video.requestVideoFrameCallback) {
    const tick = () => {
      updateFrameLabel(node);
      video.requestVideoFrameCallback(tick);
    };
    video.requestVideoFrameCallback(tick);
  }
  video.addEventListener("error", () => {
    if (node.__mov.previewUrl) renderInfo(node, "Preview failed to build — see the ComfyUI console.");
  });

  for (const name of RANGE_WIDGETS) {
    const w = widget(node, name);
    if (!w) continue;
    const callback = w.callback;
    w.callback = function () {
      const r = callback?.apply(this, arguments);
      scheduleRefresh(node, name === "video" ? 50 : 350);
      return r;
    };
  }

  const onRemoved = node.onRemoved;
  node.onRemoved = function () {
    picker.remove();
    video.removeAttribute("src");
    video.load();
    return onRemoved?.apply(this, arguments);
  };

  scheduleRefresh(node, 200);
}

app.registerExtension({
  name: "VFXShowdown.MOVPreview",
  async beforeRegisterNodeDef(nodeType, nodeData) {
    if (nodeData.name !== "VFXShowdown_LoadMOV" && nodeData.name !== "VFXShowdown_MOVInfo") return;
    const isLoader = nodeData.name === "VFXShowdown_LoadMOV";

    const onNodeCreated = nodeType.prototype.onNodeCreated;
    nodeType.prototype.onNodeCreated = function () {
      const r = onNodeCreated?.apply(this, arguments);
      setup(this, isLoader);
      return r;
    };

    // Saved workflows restore widget values after creation; refresh with the restored values.
    const onConfigure = nodeType.prototype.onConfigure;
    nodeType.prototype.onConfigure = function () {
      const r = onConfigure?.apply(this, arguments);
      scheduleRefresh(this, 300);
      return r;
    };

    // Drag a video file from the desktop onto the node to upload and select it.
    nodeType.prototype.onDragOver = function (e) {
      return !!e.dataTransfer?.types?.includes("Files");
    };
    nodeType.prototype.onDragDrop = function (e) {
      const file = [...(e.dataTransfer?.files ?? [])].find(isVideoFile);
      if (!file) return false;
      uploadFile(this, file);
      return true;
    };
  },
});
