from . import hdr_nodes, mask_crop, mov_loader, texture_nodes

try:
    from . import server_routes  # noqa: F401  (registers /vfxshowdown/* routes on the running server)
except (ImportError, AttributeError):
    pass  # imported outside a running ComfyUI server (e.g. tests)

NODE_CLASS_MAPPINGS = {}
NODE_DISPLAY_NAME_MAPPINGS = {}
for _m in (mov_loader, mask_crop, hdr_nodes, texture_nodes):
    NODE_CLASS_MAPPINGS.update(_m.NODE_CLASS_MAPPINGS)
    NODE_DISPLAY_NAME_MAPPINGS.update(_m.NODE_DISPLAY_NAME_MAPPINGS)

WEB_DIRECTORY = "./web"

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]
