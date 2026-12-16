"""``reliquary_portrait_v1``: the reliquary diorama seen through a 9:16 Shorts frame.

Same station and layer cards as ``reliquary_v1`` (art is reused via ``ART_REF_BY_SET`` in the
registry); only the camera crop and the glass rect differ, both from ``reliquary_math``.
bpy imports are isolated so pytest can import this module without Blender.
"""

from __future__ import annotations

from sets import reliquary as _base

SET_REF = "reliquary_portrait_v1"
ART_REF = _base.SET_REF


def build(ctx: dict):
    """Build the shared layer cards under a portrait root; return the root."""
    root = _base.build({**ctx, "art_ref": ART_REF})
    if root is not None:
        root.name = "ReliquaryPortraitSet"
    return root
