# Rig contract (2.5D cutout cast)

This document is the contract between the shared stage code and per-character
rig modules. Ticket 1 of SS-CAST1 lands the seams; tickets 2/3 only add files
under `blender/rigs/` and `assets/rigs/<rig_ref>/`.

## Asset manifests

`assets/rigs/<rig_ref>/manifest.yaml` is a pydantic-validated YAML file
(`slate_stage.rigs.manifest.RigManifest`) with:

- `rig_ref`, `description`
- `native_facing`: `left` or `right` as the character faces in the aired show.
  Ferrum (`adept_v3`) faces picture-left; Nine (`skull_mk3` R045) faces
  picture-right. Scenes must match; `slate_stage.validate` rejects a mismatch.
  Mirroring an asymmetric rig is never allowed (`mirror: false`, `scale.x > 0`).
- `height_m`: world height of the full cut-out (1 m = 1 Blender unit).
- `files`: each source by youtube-pilot-relative path, sha256, and (for PNGs)
  pixel width/height. Full-resolution art is **not** committed to this public
  MIT repo. `source_root` may override the source directory for synthetic
  fixtures only; real rigs use the staging CLI's `--source`.
- `variants`: named `png` + `rig_json` pairs, both paths listed in `files`.
- `emitters`: hand-placed polygons in rig-percent units (x of width, y of
  height measured downward), each naming the SS-PERF channel that drives it.
  Coordinates come from the approved warp rig JSON points/boxes/regions, not
  from painting masks.

Stage the art before rendering:

```sh
uv run python -m slate_stage.tools.rig_assets stage   # --source ~/lab/youtube-pilot
uv run python -m slate_stage.tools.rig_assets verify  # check only, writes nothing
```

Both verify sha256 **and** pixel size for every file, and exit 1 on any
mismatch before copying anything. Staged files land in gitignored
`cache/rig_art/<rig_ref>/`; render hosts receive them via
`media-run run --sync cache/rig_art`. Staging flattens to basenames, so
manifests reject duplicate basenames, and `rig_ref` allows only
`[a-z0-9_]+`. All files are verified, including rig/view JSON that ticket 2/3
read. Render hosts need Pillow for pixel-size verification and mask generation.

## Rig module contract

A rig module lives at `blender/rigs/<name>.py` and exposes:

- `CHANNELS: tuple[str, ...]` — exact SS-PERF channel names it consumes.
- `build(actor, art_dir: Path, manifest: RigManifest) -> root_obj` — build the
  cutout cards/armature from the staged PNGs. `blender/rigs/cards.py` provides
  `build_card(name, png_path, height_m, origin_pct, uv_crop=None, location=...)`:
  an upright alpha-textured plane with Principled BSDF, aspect derived from the
  pixel size, pivot at a rig-percent point, and optional sub-rect UV crop for
  region cards. `scale.x` stays positive. The pivot is the quad's local origin:
  rig y grows downward while Blender z grows upward, so a top-edge pivot
  (y=0%) hangs the card below the origin and a feet pivot (y=100%) stands it
  above; `uv_crop=(x0, y0, x1, y1)` keeps that same pivot frame.
- `bake(root_obj, plan, start_frame) -> None` — insert baked keyframes from
  `plan` (`{channel: [(video_frame, value), ...]}`) for transforms and emission.
  Map frames with `render_frame = video_frame - start_frame + 1`. No drivers,
  no expressions: output must be a plain baked Action suitable for glTF.

`blender/rigs/registry.py` maps `rig_ref -> module` lazily:

| rig_ref | module | owner |
|---|---|---|
| `adept_v3` | `rigs.ferrum` | ticket 2 |
| `skull_mk3` | `rigs.nine` | ticket 3 |
| `_test_card` | `rigs._test_card` | fixture (this ticket) |

`registry.build_actor(...)` raises `RuntimeError` for missing modules, invalid
manifests, unverified art or failed builds. Only synthetic fixtures should pass
`--allow-placeholder-rigs` to the director (`allow_placeholder_rigs=True` in
Python) to permit substitute cards.

Nine keeps the painted lens and candle steady; legacy `optic` is accepted but
not rendered. The split mandible uses 1.20× drive by default, capped at full
opening and limited to 0.199 opening per frame on either side of a closure.
Ferrum accepts `grille_b0` (bottom) through `grille_b3` (top) as independent
0–1 amber strengths. Omitted bands follow the legacy bottom-up `grille` fill.

When an actor object carries the `slate_rig` custom property, `ops_perform`
passes channel keys to the rig module's `bake` instead of creating proxy slabs;
`perf_<channel>` custom properties are still keyed for every actor. A rig bake
exception is logged and falls back to proxies — it never fails the render.

## Fixture rig

`assets/rigs/_test_card/` (synthetic 4x8 PNG, tiny rig JSON) plus
`blender/rigs/_test_card.py` prove the seam end to end: one alpha card, and a
`bake` that keys `location.z` from the `grille` channel. It is not a cast
member and does not affect production scenes.
