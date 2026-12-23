"""Set post: bloom, vignette and grain in the compositor (show and hero profiles only).

Graph, with no compositor mask or noise node (Blender 5.x compositor node group):
``Render Layers -> Glare (Bloom) -> Mix Multiply (vignette image) -> Mix Add (grain image)
-> Group Output``. Every number comes from ``slate_stage.sets.look_math``.

* Vignette: a 480x270 float image of ``vignette_gain(r)``, scaled to the render size.
* Grain: a float image at half the render size of ``(random() - 0.5) * 2 * grain_strength()``
  greys (``random.Random(0)``), scaled to the render size and moved by a Translate node keyed
  per frame from ``random.Random(frame)``.

bpy imports are isolated so pytest can import this module without Blender.
"""

from __future__ import annotations

import math
import random

try:
    import bpy

    HAS_BPY = True
except ImportError:  # pragma: no cover - exercised only outside Blender
    HAS_BPY = False
    bpy = None  # type: ignore

VIGNETTE_SIZE = (480, 270)


def vignette_pixels(width: int, height: int, gain) -> list[float]:
    """Flat RGBA floats, row 0 at the bottom (Blender order), of ``gain(r)``."""
    half = math.hypot(width, height) / 2
    out: list[float] = []
    for y in range(height):
        for x in range(width):
            r = math.hypot(x + 0.5 - width / 2, y + 0.5 - height / 2) / half
            g = gain(r)
            out += (g, g, g, 1.0)
    return out


def grain_pixels(width: int, height: int, strength: float) -> list[float]:
    """Flat RGBA floats of zero-mean grey grain from ``random.Random(0)``."""
    rng = random.Random(0)
    out: list[float] = []
    for _ in range(width * height):
        v = (rng.random() - 0.5) * 2 * strength
        out += (v, v, v, 0.0)
    return out


def _float_image(name: str, width: int, height: int, pixels: list[float]):
    image = bpy.data.images.new(name, width, height, alpha=True, float_buffer=True)
    image.colorspace_settings.name = "Non-Color"
    image.pixels.foreach_set(pixels)
    image.update()
    image.pack()
    return image


def _sock(sockets, identifier: str):
    """Socket by identifier (the Mix node repeats names across its float/vector/colour sets)."""
    for socket in sockets:
        if socket.identifier == identifier:
            return socket
    raise KeyError(identifier)


def _mix(nodes, blend: str):
    node = nodes.new("ShaderNodeMix")
    node.data_type = "RGBA"
    node.blend_type = blend
    node.clamp_result = False
    _sock(node.inputs, "Factor_Float").default_value = 1.0
    return node


def _scaled_image(nodes, links, image):
    """An Image node followed by a Scale node that stretches it to the render size."""
    source = nodes.new("CompositorNodeImage")
    source.image = image
    scale = nodes.new("CompositorNodeScale")
    scale.inputs["Type"].default_value = "Render Size"
    scale.inputs["Frame Type"].default_value = "Stretch"
    links.new(source.outputs["Image"], scale.inputs["Image"])
    return scale


def build(ctx: dict) -> None:
    """Attach the post graph to the scene compositor."""
    if not HAS_BPY:
        return
    from slate_stage.sets import look_math

    scene = bpy.context.scene
    render = scene.render
    tree = bpy.data.node_groups.new("SlatePost", "CompositorNodeTree")
    tree.interface.new_socket("Image", in_out="OUTPUT", socket_type="NodeSocketColor")
    scene.compositing_node_group = tree
    render.use_compositing = True
    nodes, links = tree.nodes, tree.links

    layers = nodes.new("CompositorNodeRLayers")
    glare = nodes.new("CompositorNodeGlare")
    glare.inputs["Type"].default_value = "Bloom"
    glare.inputs["Threshold"].default_value = look_math.bloom_threshold(ctx.get("set_ref"))
    links.new(layers.outputs["Image"], glare.inputs["Image"])

    vw, vh = VIGNETTE_SIZE
    vignette = _float_image(
        "SlateVignette", vw, vh, vignette_pixels(vw, vh, look_math.vignette_gain)
    )
    vignette_scaled = _scaled_image(nodes, links, vignette)
    multiply = _mix(nodes, "MULTIPLY")
    links.new(glare.outputs["Image"], _sock(multiply.inputs, "A_Color"))
    links.new(vignette_scaled.outputs["Image"], _sock(multiply.inputs, "B_Color"))

    gw = max(1, render.resolution_x * render.resolution_percentage // 200)
    gh = max(1, render.resolution_y * render.resolution_percentage // 200)
    amplitude = look_math.grain_linear_amplitude()
    grain = _float_image("SlateGrain", gw, gh, grain_pixels(gw, gh, amplitude))
    grain_scaled = _scaled_image(nodes, links, grain)
    shift = nodes.new("CompositorNodeTranslate")
    shift.inputs["Extension X"].default_value = "Repeat"
    shift.inputs["Extension Y"].default_value = "Repeat"
    links.new(grain_scaled.outputs["Image"], shift.inputs["Image"])
    for frame in range(1, int(ctx.get("frame_count", 1)) + 1):
        rng = random.Random(frame)
        shift.inputs["X"].default_value = rng.uniform(0, render.resolution_x)
        shift.inputs["Y"].default_value = rng.uniform(0, render.resolution_y)
        shift.inputs["X"].keyframe_insert("default_value", frame=frame)
        shift.inputs["Y"].keyframe_insert("default_value", frame=frame)

    add = _mix(nodes, "ADD")
    links.new(_sock(multiply.outputs, "Result_Color"), _sock(add.inputs, "A_Color"))
    links.new(shift.outputs["Image"], _sock(add.inputs, "B_Color"))

    out = nodes.new("NodeGroupOutput")
    links.new(_sock(add.outputs, "Result_Color"), out.inputs["Image"])
