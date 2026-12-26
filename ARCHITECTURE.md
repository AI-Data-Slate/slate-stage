# Slate Stage Architecture

## Module boundaries

```
slate_stage/               Pure Python, no bpy dependency
  __init__.py              Version
  schema.py                Pydantic models for scene.yaml <= 250 LOC
  validate.py              Semantic checks + CLI (python -m slate_stage.validate)
  qa/                      (later card) Contact sheets, gates

blender/                   Blender-only code (bpy imports isolated)
  director.py              Scene -> empty set, placeholder cards, render + GLB export

schema/
  scene.schema.json        JSON Schema for scene.yaml (editor support / external validation)

scenes/
  sample.yaml              10 s two-actor sample
  audio/cues.json          Empty cue sheet for sample

tests/                     pytest suite - runs without Blender

.github/workflows/ci.yml   Lint, tests, validator + headless Blender smoke
```

## Rules

- **Max 400 LOC per file.** Split by responsibility when a module grows.
- **No `bpy` imports in `slate_stage/`.** The director script imports bpy inside a try/except
  so pytest can import it without Blender.
- Scene files are YAML + committed Python; `.blend` are build outputs, never sources.
- Assets are Godot-ready: Principled BSDF, textured cards not live Grease Pencil,
  1 m = 1 unit, `-col`/`-loop` naming, glTF export smoke test in CI.

## Where does new X belong?

| New thing | Location |
|---|---|
| New scene field (schema) | `schema/scene.schema.json` + `slate_stage/schema.py` + `docs/SCENE_FORMAT.md` |
| New semantic validation rule | `slate_stage/validate.py` (`validate_semantics`) |
| New director operation (e.g., place light, camera dolly) | `blender/director.py` or split into `blender/ops_*.py` |
| New rig / character asset | `assets/rigs/<name>/` (out of scope for scaffold) |
| New set / environment | `assets/sets/<name>/` (out of scope for scaffold) |
| New QA gate | `slate_stage/qa/gates.py` (later card) |
| New CLI tool | `slate_stage/tools/` with `python -m slate_stage.tools.<name>` entry |
| New test | `tests/test_<module>.py` |
| CI change | `.github/workflows/ci.yml` (infra gate: needs Ian) |

## Data flow

```
scene.yaml -> validate.py -> director.py (bpy) -> preview PNGs + scene.glb
                                                  -> qa/ contact sheet -> vision QA
                                                  -> final render -> shot.mp4
```

## Hosts (see PLAN.md §4)

- omarchy: control plane, validation, orchestration, QA. No Blender.
- skavenblight: unit tests via `skrun` only. No renders.
- gaming / mbp / felix / squig: real renders via `media-run`. Colab: burst lane (300 CU/month cap).
- squig also serves local models: the render queue takes its own lease; any other run (`stage_build`,
  `tools/render_scene.py`, `bench/batch.py`) holds the squig lease itself (`docs/HOSTS.md`, Leases).
