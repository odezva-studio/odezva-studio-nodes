"""Odezva Studio Custom Nodes for ComfyUI (Clean Photo Processor + Resolution Presets)."""

from .clean_photo_processor import (
    NODE_CLASS_MAPPINGS,
    NODE_DISPLAY_NAME_MAPPINGS,
)

WEB_DIRECTORY = "./web"

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]
