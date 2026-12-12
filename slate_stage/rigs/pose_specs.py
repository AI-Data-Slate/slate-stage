"""Pose-sheet render plan shared by the Blender renderer and the QA gate.

Pure Python (no bpy, no art): the gate derives the labels every rig must have
rendered from the same plan the renderer uses, so an incomplete limits.json
cannot pass.
"""

from __future__ import annotations

from slate_stage.perform.channels import CHANNEL_SPECS
from slate_stage.rigs.paths import REPO_ROOT
from slate_stage.rigs.poses import RIG_TO_ACTOR, library_for_rig

RIGS = {"ferrum": "adept_v3", "nine": "skull_mk3"}


def render_specs(rig_slug: str) -> list[dict]:
    """Ordered render plan: rest, every library pose, every channel min/max.

    Values are absolute channel targets, already inside the documented clamp
    table.
    """
    rig_ref = RIGS[rig_slug]
    actor = RIG_TO_ACTOR[rig_ref]
    library = library_for_rig(rig_ref, REPO_ROOT / "assets" / "poses")
    if library is None:
        raise ValueError(f"no pose library for {rig_slug}")
    specs = CHANNEL_SPECS[actor]
    rest = {name: float(spec["rest"]) for name, spec in specs.items()}
    out = [{"label": "rest", "values": dict(rest)}]
    for pose_name in library.poses:
        if pose_name == "rest":
            continue
        values = dict(rest)
        values.update(library.offsets(pose_name))
        out.append({"label": f"pose_{pose_name}", "values": values})
    for channel, spec in specs.items():
        for edge in ("min", "max"):
            values = dict(rest)
            values[channel] = float(spec[edge])
            out.append(
                {
                    "label": f"{channel}_{edge}",
                    "channel": channel,
                    "value": float(spec[edge]),
                    "values": values,
                }
            )
    return out


def expected_labels(rig_slug: str) -> list[str]:
    """Labels a complete render of ``rig_slug`` must contain."""
    return [spec["label"] for spec in render_specs(rig_slug)]
