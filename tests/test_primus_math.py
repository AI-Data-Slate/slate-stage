"""Tests for the Cogitator Primus math-video stage (no real Blender required)."""

from __future__ import annotations

import hashlib
import json
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from PIL import Image, ImageDraw

from slate_stage.camera_program import camera_state_at
from slate_stage.sets import primus_hud, primus_math
from slate_stage.sets.manifest import load_manifest, load_masks, manifest_path, masks_path
from slate_stage.tools import set_assets, stage_build
from slate_stage.validate import load_scene, validate_semantics

ROOT = Path(__file__).resolve().parents[1]
PRIMUS_PLATE_SHA = "2ff783ac592c3fe4d891db833fc85ea8fdc858b0c1ce15e7d7e596ec13570514"


def test_primus_manifest_matches_committed_plate():
    m = load_manifest(manifest_path("primus_math_v1"))
    assert m.plate.sha256 == PRIMUS_PLATE_SHA
    assert (m.plate.width, m.plate.height) == (2752, 1536)
    assert m.layers == ["wall", "housing", "vox", "candles"]
    masks = load_masks(masks_path("primus_math_v1"))
    for name in ("housing", "vox", "candles"):
        assert masks.polygons(name), name


def test_primus_camera_presets_and_geometry():
    wide = primus_math.camera_for("primus_wide")
    glass = primus_math.camera_for("primus_glass")
    macro = primus_math.camera_for("primus_macro")
    assert wide["position"][1] < glass["position"][1] < macro["position"][1] < 0.0
    assert macro["focus_m"] < glass["focus_m"] < wide["focus_m"]
    w0, h0 = primus_math.card_dims_at(0.0)
    assert w0 == pytest.approx(0.48 * 5.567, abs=1e-4)
    assert h0 == pytest.approx(w0 * (1536 / 2752), abs=1e-4)
    verts, faces, uvs = primus_math.convex_crt_mesh_data(primus_math.CRT_BOX, 0.055, 0.030, 8, 6)
    assert len(verts) == 9 * 7
    assert len(faces) == 8 * 6
    assert len(uvs) == len(verts)


def test_primus_stage_and_verify_synthetic_plate(tmp_path: Path):
    src = tmp_path / "src"
    (src / "assets" / "cogitator_primus").mkdir(parents=True)
    plate = src / "assets" / "cogitator_primus" / "plate_primus.png"
    size = (688, 384)
    Image.new("RGB", size, (40, 30, 20)).save(plate)
    manifest_file = tmp_path / "manifest.yaml"
    manifest_file.write_text(
        yaml.safe_dump({
            "set_ref": "primus_math_v1",
            "plate": {
                "path": "assets/cogitator_primus/plate_primus.png",
                "sha256": hashlib.sha256(plate.read_bytes()).hexdigest(),
                "width": size[0],
                "height": size[1],
            },
            "layers": ["wall", "housing", "vox", "candles"],
        }),
        encoding="utf-8",
    )
    dest = tmp_path / "cache"
    assert set_assets.run([
        "stage", "--set", "primus_math_v1",
        "--manifest", str(manifest_file), "--source", str(src), "--dest", str(dest),
    ]) == 0
    assert set_assets.run([
        "verify", "--set", "primus_math_v1",
        "--manifest", str(manifest_file), "--dest", str(dest),
    ]) == 0


def test_primus_hud_glyph_coverage_and_render():
    books = primus_hud.FontBook()
    for ch in "ηελ∇√θ‖₁₂ₜ₋·≤≥×σΣ":
        assert books.has_glyph("math_mono", 28, ch), f"missing {ch!r} in math_mono"
        assert books.has_glyph("math_sans", 28, ch), f"missing {ch!r} in math_sans"
    # ShareTechMono lacks Greek/subscripts: must return False to trigger fallback
    if books.paths["mono"] and "ShareTechMono" in books.paths["mono"].name:
        for ch in "θ₁₂κληβ‖∇":
            assert not books.has_glyph("mono", 28, ch), f"expected fallback for {ch!r} in mono"
    canvas = primus_hud.build_backdrop()
    assert canvas.size == (1600, 1280)
    d = ImageDraw.Draw(canvas)
    primus_hud.draw_header(d, books, "// TEST", "LINEAR OPERATOR W", "[STEP 01/48] OK")
    primus_hud.draw_watch_rows(
        d, books, "REGISTER WATCH", [("σ₁ / σ₂", "2.41 / 0.38", primus_hud.CORE)]
    )
    primus_hud.draw_invariant_banner(d, books, "Singular vectors Vᵀ rotate into orthogonal axes Σ.")


def test_primus_scenes_validate_cues_and_dolly():
    scenes = (
        "set_primus_math_wide.yaml",
        "set_primus_math_glass.yaml",
        "set_primus_math_macro.yaml",
        "set_primus_math_dolly.yaml",
    )
    for name in scenes:
        path = ROOT / "scenes" / name
        scene, errors = load_scene(path)
        assert not errors, errors
        assert validate_semantics(scene, path) == []
        cues = path.parent / scene.audio.cues_ref
        assert cues.is_file(), f"missing cues_ref {cues}"
        assert cues in stage_build.input_files(ROOT, path, scene)

    dolly, _ = load_scene(ROOT / "scenes" / "set_primus_math_dolly.yaml")
    st0 = camera_state_at(dolly, 0.5)
    st_mid = camera_state_at(dolly, 3.0)
    st1 = camera_state_at(dolly, 5.5)
    assert st0.position[1] == pytest.approx(-5.567, abs=1e-4)
    assert st1.position[1] == pytest.approx(-2.62, abs=1e-4)
    assert st0.position[1] < st_mid.position[1] < st1.position[1]


def test_registry_builds_primus_math_v1(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    sys.path.insert(0, str(ROOT / "blender"))
    from sets import registry

    art = tmp_path / "primus_math_v1"
    (art / "layers").mkdir(parents=True)
    (art / "plate.png").write_bytes(b"x")
    for layer in ("wall", "housing", "vox", "candles"):
        (art / "layers" / f"{layer}.png").write_bytes(b"x")

    calls: list[str] = []
    root = object()

    def _mod(name: str, fn):
        m = types.ModuleType(name)
        m.build = fn
        monkeypatch.setitem(sys.modules, name, m)

    _mod("sets.primus", lambda ctx: calls.append("primus") or root)
    for h in ("atmosphere", "crt_glass", "post"):
        _mod(f"sets.{h}", lambda ctx, h=h: calls.append(h))

    class Setup:
        set_ref = "primus_math_v1"
        glass_ref = None

    built = registry.build_set(None, Setup(), ROOT, "show", {"art_root": tmp_path})
    assert built is root
    assert calls == ["primus", "atmosphere", "crt_glass", "post"]


def test_primus_standby_glass_and_default_resolution():
    sys.path.insert(0, str(ROOT / "blender"))
    from sets import crt_glass

    standby = ROOT / "assets" / "sets" / "primus_math_v1" / "glass" / "standby.png"
    assert standby.is_file()
    with Image.open(standby) as im:
        assert im.size == (1600, 1280)

    class Setup:
        glass_ref = None

    resolved = crt_glass.resolve_glass_png(
        {"repo_root": ROOT, "set_ref": "primus_math_v1", "setup": Setup(), "opts": {}}
    )
    assert resolved == standby


class _FakeSocket:
    def __init__(self, name: str):
        self.name = name
        self.default_value = None


class _FakeSockets:
    def __init__(self, names: tuple[str, ...] = ()):
        self._by_name = {n: _FakeSocket(n) for n in names}

    def __getitem__(self, key):
        if isinstance(key, int):
            keys = list(self._by_name)
            while len(keys) <= key:
                k = f"arg{len(keys)}"
                self._by_name[k] = _FakeSocket(k)
                keys.append(k)
            return self._by_name[keys[key]]
        return self._by_name.setdefault(key, _FakeSocket(key))

    def __contains__(self, key: str) -> bool:
        return key in self._by_name


class _FakeNode:
    def __init__(self, kind: str):
        self.kind = kind
        self.inputs = _FakeSockets(
            ("Base Color", "Metallic", "Roughness", "IOR", "Alpha", "Coat Weight", "Coat Roughness")
            if kind == "ShaderNodeBsdfPrincipled"
            else ("Strength",)
            if kind == "ShaderNodeBackground"
            else ()
        )
        self.outputs = _FakeSockets(("Color", "Alpha", "Emission", "BSDF", "Shader", "Result"))
        self.image = None
        self.image_user = SimpleNamespace(
            frame_duration=0, frame_start=0, frame_offset=0, use_auto_refresh=False
        )
        self.interpolation = ""
        self.operation = ""
        self.data_type = ""
        self.blend_type = ""


class _FakeNodes:
    def __init__(self, default_names: tuple[str, ...] = ()):
        self._nodes = {n: _FakeNode(n) for n in default_names}

    def clear(self) -> None:
        self._nodes.clear()

    def new(self, kind: str) -> _FakeNode:
        node = _FakeNode(kind)
        self._nodes[f"{kind}_{len(self._nodes)}"] = node
        return node

    def get(self, name: str) -> _FakeNode | None:
        return self._nodes.get(name)


def _make_fake_bpy():
    created: dict[str, list] = {"objects": [], "lights": [], "materials": [], "images": []}
    edit_prefs = SimpleNamespace(keyframe_new_interpolation_type="BEZIER")

    class _Mesh:
        def __init__(self, name: str):
            self.name = name
            self.verts: list = []
            self.faces: list = []
            self.loops: list = []
            self.polygons: list = []
            self.materials: list = []
            self._uv = None
            self.uv_layers = SimpleNamespace(
                new=self._new_uv,
                active=None,
            )

        def _new_uv(self, name: str):
            data = [SimpleNamespace(uv=None) for _ in self.loops]
            self._uv = SimpleNamespace(name=name, data=data)
            self.uv_layers.active = self._uv
            return self._uv

        def from_pydata(self, verts, edges, faces):
            self.verts = list(verts)
            self.faces = list(faces)
            for face in faces:
                base = len(self.loops)
                for vi in face:
                    self.loops.append(SimpleNamespace(vertex_index=vi, index=len(self.loops)))
                self.polygons.append(
                    SimpleNamespace(loop_indices=range(base, len(self.loops)), use_smooth=False)
                )

        def update(self):
            return None

    class _Material:
        def __init__(self, name: str, nodes=()):
            self.name = name
            self.use_nodes = False
            self.surface_render_method = "DITHERED"
            self.diffuse_color = None
            self.node_tree = SimpleNamespace(
                nodes=_FakeNodes(nodes),
                links=SimpleNamespace(new=lambda a, b: None),
            )
            created["materials"].append(self)

    class _Light:
        def __init__(self, name: str, type: str):
            self.name = name
            self.type = type
            self.energy = 0.0
            self.size = 0.0
            self.color = (1.0, 1.0, 1.0)
            self.keyframes: list[tuple[str, int, object, str]] = []
            created["lights"].append(self)

        def keyframe_insert(self, data_path: str, frame: int):
            interp = edit_prefs.keyframe_new_interpolation_type
            self.keyframes.append((data_path, frame, getattr(self, data_path), interp))

    class _Object(dict):
        def __init__(self, name: str, data):
            super().__init__()
            self.name = name
            self.data = data
            self.location = (0.0, 0.0, 0.0)
            self.rotation_euler = (0.0, 0.0, 0.0)
            self.parent = None
            self.visible_shadow = True
            created["objects"].append(self)

    class _World:
        def __init__(self, name: str):
            self.name = name
            self.use_nodes = False
            self.node_tree = SimpleNamespace(nodes=_FakeNodes(("Background",)))

    def _new_material(name: str):
        default = ("Principled BSDF",) if name == "AgedBrass_mat" else ()
        return _Material(name, default)

    def _load_image(path: str, check_existing: bool = True):
        img = SimpleNamespace(
            filepath=path,
            check_existing=check_existing,
            colorspace_settings=SimpleNamespace(name=""),
            alpha_mode="",
            source="FILE",
        )
        created["images"].append(img)
        return img

    linked: list[_Object] = []
    bpy = SimpleNamespace(
        data=SimpleNamespace(
            meshes=SimpleNamespace(new=_Mesh),
            materials=SimpleNamespace(new=_new_material),
            images=SimpleNamespace(load=_load_image),
            lights=SimpleNamespace(new=_Light),
            objects=SimpleNamespace(new=_Object),
            worlds=SimpleNamespace(new=_World),
        ),
        context=SimpleNamespace(
            collection=SimpleNamespace(objects=SimpleNamespace(link=linked.append)),
            scene=SimpleNamespace(world=None),
            preferences=SimpleNamespace(edit=edit_prefs),
        ),
    )
    return bpy, created, linked, edit_prefs


def test_blender_primus_crt_glass_and_atmosphere_with_fake_bpy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    sys.path.insert(0, str(ROOT / "blender"))
    from sets import atmosphere, crt_glass, primus

    bpy, created, linked, edit_prefs = _make_fake_bpy()
    monkeypatch.setattr(primus, "HAS_BPY", True)
    monkeypatch.setattr(primus, "bpy", bpy)
    monkeypatch.setattr(crt_glass, "HAS_BPY", True)
    monkeypatch.setattr(crt_glass, "bpy", bpy)
    monkeypatch.setattr(atmosphere, "HAS_BPY", True)
    monkeypatch.setattr(atmosphere, "bpy", bpy)

    art = tmp_path / "art"
    layers_dir = art / "primus_math_v1" / "layers"
    layers_dir.mkdir(parents=True)
    for layer in ("wall", "housing", "vox", "candles"):
        (layers_dir / f"{layer}.png").write_bytes(b"png")

    seq_frame = tmp_path / "glass_0001.png"
    seq_frame.write_bytes(b"png")
    trace_file = tmp_path / "trace.json"
    trace_file.write_text(
        json.dumps([
            {"status": "OK", "phase": "DESCEND"},
            {"status": "OK", "phase": "SPIKE"},
            {"status": "DIVERGENCE FAULT", "phase": "SPIKE"},
        ]),
        encoding="utf-8",
    )

    root = primus.build({"art_root": art, "frame_count": 9, "fps": 24})
    assert root.name == "PrimusMathSet"
    obj_by_name = {o.name: o for o in linked}
    assert set(obj_by_name) >= {
        "PrimusMathSet",
        "Set_wall",
        "Set_housing",
        "Set_vox",
        "Set_candles",
        "CRT_BrassRecess",
        "GlassSpec_0",
        "GlassSpec_1",
        "Candle_0",
        "Candle_1",
    }
    assert obj_by_name["Set_wall"].visible_shadow is True
    assert obj_by_name["Set_housing"].visible_shadow is False
    assert obj_by_name["Set_housing"].data.materials[0].surface_render_method == "BLENDED"
    assert (
        bpy.context.scene.world.node_tree.nodes.get("Background").inputs["Strength"].default_value
        == 0.0
    )

    # Atmosphere hook must no-op for primus_math_v1 without touching anchors or preferences.
    monkeypatch.setattr(
        atmosphere, "_load_anchors", lambda ctx: (_ for _ in ()).throw(AssertionError("skip"))
    )
    atmosphere.build({"set_ref": "primus_math_v1", "root": root})

    # Build convex CRT + image sequence + trace-synced bounce light.
    ctx = {
        "root": root,
        "repo_root": ROOT,
        "set_ref": "primus_math_v1",
        "setup": SimpleNamespace(glass_ref=None),
        "frame_count": 7,
        "fps": 24,
        "start_s": 2.0,
        "opts": {"glass_ref": str(seq_frame), "trace_ref": str(trace_file)},
    }
    crt_glass.build(ctx)
    obj_by_name = {o.name: o for o in linked}
    assert {"CRT_Phosphor", "CRT_Glass_Specular", "CRT_Bounce"} <= set(obj_by_name)
    assert obj_by_name["CRT_Glass_Specular"].data.materials[0].surface_render_method == "BLENDED"

    seq_img = next(im for im in created["images"] if im.filepath == str(seq_frame))
    assert seq_img.source == "SEQUENCE"
    p_mat = next(m for m in created["materials"] if m.name == "CRT_Phosphor_mat")
    tex_node = next(
        n for n in p_mat.node_tree.nodes._nodes.values() if n.kind == "ShaderNodeTexImage"
    )
    assert (tex_node.image_user.frame_duration, tex_node.image_user.frame_start) == (7, 1)
    assert tex_node.image_user.frame_offset == 48
    assert tex_node.image_user.use_auto_refresh is True

    bounce = next(lt for lt in created["lights"] if lt.name == "CRT_Bounce")
    energy_keys = [(f, v, interp) for path, f, v, interp in bounce.keyframes if path == "energy"]
    assert energy_keys == [
        (1, 14.0, "LINEAR"),
        (4, 18.0, "LINEAR"),
        (7, 28.0, "LINEAR"),
    ]
    assert edit_prefs.keyframe_new_interpolation_type == "BEZIER"
