"""HTTP routes used by the nodes' frontend: clip info, the frame-range preview and opening an output folder."""

import asyncio
import ipaddress
import os
import subprocess
import sys

from aiohttp import web

import folder_paths
from server import PromptServer

from .mov_loader import build_preview, info_json

if sys.platform == "win32":
    from .win_folder import open_folder


def _resolve(filename):
    if not filename or not folder_paths.exists_annotated_filepath(filename):
        raise web.HTTPNotFound(text=f"No such file: {filename}")
    path = os.path.abspath(folder_paths.get_annotated_filepath(filename))
    for root in (folder_paths.get_input_directory(), folder_paths.get_output_directory(),
                 folder_paths.get_temp_directory()):
        root = os.path.abspath(root)
        try:
            if os.path.commonpath([path, root]) == root:
                return path
        except ValueError:  # different drives on Windows
            continue
    raise web.HTTPForbidden(text="File is outside the ComfyUI input/output/temp folders.")


def _int_param(request, name, default, minimum):
    try:
        return max(minimum, int(request.query.get(name, default)))
    except ValueError:
        raise web.HTTPBadRequest(text=f"{name} must be an integer")


routes = PromptServer.instance.routes


@routes.get("/vfxshowdown/info")
async def vfxshowdown_info(request):
    path = _resolve(request.query.get("filename"))
    try:
        data = await asyncio.get_running_loop().run_in_executor(None, info_json, path)
    except Exception as e:
        return web.json_response({"error": str(e)}, status=500)
    return web.json_response(data)


@routes.get("/vfxshowdown/preview")
async def vfxshowdown_preview(request):
    path = _resolve(request.query.get("filename"))
    start = _int_param(request, "start_frame", 0, 0)
    cap = _int_param(request, "frame_load_cap", 0, 0)
    nth = _int_param(request, "select_every_nth", 1, 1)
    rotate = request.query.get("auto_rotate", "true").lower() != "false"
    try:
        out = await asyncio.get_running_loop().run_in_executor(None, build_preview, path, start, cap, nth, rotate)
    except Exception as e:
        return web.Response(status=500, text=str(e))
    return web.FileResponse(out, headers={"Cache-Control": "no-cache"})


@routes.post("/vfxshowdown/open_folder")
async def vfxshowdown_open_folder(request):
    # The window opens on the machine ComfyUI runs on, so only that machine may ask for it.
    if not ipaddress.ip_address(request.remote).is_loopback:
        raise web.HTTPForbidden(text="The folder can only be opened from the computer ComfyUI runs on.")
    root = os.path.realpath(folder_paths.get_output_directory())
    path = os.path.realpath(os.path.join(root, str((await request.json()).get("folder", "")).strip().strip("/\\")))
    while not os.path.isdir(path) and os.path.dirname(path) != path:
        path = os.path.dirname(path)
    try:
        inside = os.path.commonpath([path, root]) == root
    except ValueError:  # different drives on Windows
        inside = False
    if not inside:
        raise web.HTTPForbidden(text="The folder is outside ComfyUI's output folder.")
    if sys.platform == "win32":
        await asyncio.get_running_loop().run_in_executor(None, open_folder, path)
    else:
        subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", path])
    return web.json_response({"folder": os.path.relpath(path, root).replace("\\", "/")})
