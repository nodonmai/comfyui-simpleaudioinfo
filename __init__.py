"""comfyui-simpleaudioinfo: standalone Simple Audio Info node.

Adapted from the AudioInfo node of ComfyUI_RyanOnTheInside (MIT License).
Registers under the unique node type ``SimpleAudioInfo`` (display name
``Simple Audio Info``) so it can be installed alongside the RyanOnTheInside
pack without either pack shadowing the other.
"""

from __future__ import annotations

from .simpleaudioinfo.audio_info import SimpleAudioInfo

__version__ = "0.1.1"

NODE_CLASS_MAPPINGS = {
    "SimpleAudioInfo": SimpleAudioInfo,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "SimpleAudioInfo": "Simple Audio Info",
}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "__version__"]
