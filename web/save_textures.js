import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

// Before the first run: the folder the connected Version Name node points at. The server opens the closest one that exists.
function plannedFolder(node) {
  const input = node.inputs?.find((i) => i.name === "out_path");
  const link = input?.link != null ? node.graph?.getLink?.(input.link) ?? node.graph?.links?.[input.link] : null;
  const value = (n, name) => n?.widgets?.find((w) => w.name === name)?.value;
  if (link) return value(node.graph.getNodeById(link.origin_id), "out_folder") ?? "";
  return value(node, "out_path") ?? "";
}

async function openFolder(node) {
  let error;
  try {
    const res = await api.fetchApi("/vfxshowdown/open_folder", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ folder: node.properties?.last_folder ?? plannedFolder(node) }),
    });
    if (!res.ok) {
      error = await res.text();
    } else {
      const { opened, path } = await res.json();
      if (!opened) app.extensionManager.toast.add({ severity: "info", summary: "Texture folder", detail: path });
    }
  } catch (e) {
    error = String(e);
  }
  if (error) app.extensionManager.toast.add({ severity: "error", summary: "Open texture folder", detail: error, life: 6000 });
}

app.registerExtension({
  name: "VFXShowdown.SaveTextures",
  async beforeRegisterNodeDef(nodeType, nodeData) {
    if (nodeData.name !== "VFXShowdown_SaveTextures") return;

    const onNodeCreated = nodeType.prototype.onNodeCreated;
    nodeType.prototype.onNodeCreated = function () {
      const r = onNodeCreated?.apply(this, arguments);
      const button = this.addWidget("button", "📂 Open texture folder", null, () => openFolder(this));
      button.serialize = false;
      button.tooltip = "Opens the folder of the last run. On macOS and Linux it shows the folder's path.";
      return r;
    };

    // Kept relative to the output folder, so a shared workflow does not carry a path from this PC.
    const onExecuted = nodeType.prototype.onExecuted;
    nodeType.prototype.onExecuted = function (message) {
      const r = onExecuted?.apply(this, arguments);
      if (message?.folder?.[0]) this.properties.last_folder = message.folder[0];
      return r;
    };
  },
});
