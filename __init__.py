"""Odezva Studio Custom Nodes for ComfyUI (Clean Photo Processor + Resolution Presets + Dataset Creator)."""

from .clean_photo_processor import (
    NODE_CLASS_MAPPINGS as _CPP_CLASSES,
    NODE_DISPLAY_NAME_MAPPINGS as _CPP_NAMES,
)
from .dataset_creator import (
    NODE_CLASS_MAPPINGS as _DC_CLASSES,
    NODE_DISPLAY_NAME_MAPPINGS as _DC_NAMES,
)

NODE_CLASS_MAPPINGS = {**_CPP_CLASSES, **_DC_CLASSES}
NODE_DISPLAY_NAME_MAPPINGS = {**_CPP_NAMES, **_DC_NAMES}
WEB_DIRECTORY = "./web"

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]
