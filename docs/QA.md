# QA: contact sheet, blocking view, gates

Workflow for agents iterating on a scene before any full render.

0. **Blender-side dependencies** (once per host). Blender's embedded Python does not
   see the project venv, so `director.py` needs its own site-packages. From the repo root:

   ```sh
   sh tools/blender_site.sh
   # Linux/BLENDER_PY override: BLENDER_PY=/opt/blender/5.3/python/bin/python3.13 sh tools/blender_site.sh
   ```

   This builds `.bsite/` (gitignored) with pyyaml, pydantic and pillow. Pass it to every
   Blender invocation with `SLATE_SITE_PACKAGES=$PWD/.bsite` (the director prepends it to
   `sys.path`). `uv` must be on the host PATH.

1. **Render preview + QA artifacts** (on a render host via `media-run`, never omarchy):

   ```
   SLATE_SITE_PACKAGES=$PWD/.bsite blender -b --factory-startup -P blender/director.py -- scenes/sample.yaml out --fast --frames 24 --qa
   ```

   Artifacts in `out/`: `preview*.png`, `bbox_overlay*.png` (actor boxes drawn on each frame),
   `blocking.png` (top-down stations, facing arrows, camera frustum), `contact_sheet.png`.
   Contact sheet keyframes: t=0, scene end, each beat start, each camera-move midpoint; each
   `round(t*fps)+1`, nearest available if missing. The sheet is a 720px-wide 2-column grid
   (360px cells, three 28px caption lines: time / beat / setup) sized for phone viewing.
   `round(t*fps)+1`, nearest available if missing.

   Spatial QA add-ons (fast, Blender-side):

   - `--gray-blockout`: every surface becomes one matte neutral gray (`0.5, 0.5, 0.5`,
     roughness `0.9`, no emission), lights go white, world neutral gray, and atmosphere and
     glass objects are hidden. Zero colour leakage for human sign-off or video-model
     reference passes. Off by default; `preview`/`show`/`hero` are unchanged.
   - `--off-axis`: writes `off_axis_sheet.png`, three Workbench views (elevated 3/4,
     opposite side, rear) stacked in one phone-width column with large captions. Use it to
     spot floating geometry and missing backs the show camera never sees. The show camera is
     restored afterwards.
   - `--qa` also writes `qa_clearance.json` (`passed`, `min_clearance_m`, `worst_distance_m`,
     `violations` as `{frame, t_s, object, distance_m, cam_pos}`, `reasons`), picked up by
     `stage_build --merge-qa`. It builds one BVH per Blender session and checks every camera
     frame; any frame closer than 0.45 m to solid geometry fails. Atmosphere (dust, haze,
     fog, volumes, particles), cutout cards, glass and meshes under 5 cm are ignored; pass
     `ignore_prefixes` to `clearance_check.run` to skip more by name prefix. No solid
     geometry or no frames also fails.

   Rebuild just the sheet (pure Python): `uv run python -m slate_stage.contact_sheet scenes/sample.yaml out`

2. **Numeric gates** (no model needed; exit 0 pass / 1 fail, reasons printed):

   ```
   uv run python -m slate_stage.qa.gates --image out/preview0001.png --scene scenes/sample.yaml [--allow-overlap a,b] [--json]
   ```

   or `--boxes boxes.json` (list of `{x0,y0,x1,y1,label}`). Gates: black/empty frame, actor
   boxes inside the 5% safe area, no actor-actor overlap unless allowed, safe-zone (stub, always passes).

2b. **Lip-sync timing gate** (no model needed; exit 0 pass / 1 fail, reasons printed):

   ```sh
   uv run python -m slate_stage.qa.sync scenes/ep09_s02/cues.json scenes/ep09_s02/performance.json \
     [--json] [--tolerance-frames 1]
   ```

   Checks: (1) every Rhubarb viseme's jaw target lands within `--tolerance-frames`
   (default 1) of `round((t0 + lead_s) * fps)` — the baked step curve's held value counts,
   and visemes colliding on one frame accept any colliding shape's target; (2) speech
   channels (Nine `jaw`/`optic`, Ferrum `grille`/`head_lift`) stay at rest outside their actor's
   turns with a 2-frame ease allowance (idle channels exempt); checks 2 and 3 sample the
   *baked* curve frame by frame across the full keyed span, so a value held non-zero with
   no key in the gap — including before the first or after the last turn — still fails;
   (3) speaker glow rises within ~80 ms (+1 frame) of each own turn's speech start and decays
   within ~250 ms (+1 frame) after speech end (Nine `optic`, Ferrum `grille`); the rise must
   be an actual transition from rest, not a glow already held high. (4) each turn has at least
   one non-X viseme or non-zero grille value in the performance, catching dropped turns; a
   Nine turn whose only viseme is A (jaw target 0) is a valid closed-jaw beat. `words.json` is
   never used here: Rhubarb is the sync reference. Exit 2 (with `input error:` on stderr)
   means bad input: wrong/missing fields, a malformed, unsorted or duplicated channel curve,
   an unsupported actor, undecodable UTF-8, or `fps` that disagrees between cues and
   performance. One reason per line on failure, naming the turn and time. See [`CUES_FORMAT.md`](CUES_FORMAT.md) and
   [`PERFORMANCE_FORMAT.md`](PERFORMANCE_FORMAT.md) for the input formats.

3. **Vision check** (3 of 3 rule: run `vision_analyze` three independent times on each sheet;
   the sheet passes only if **all three** runs answer PASS, any FAIL or disagreement fails it):
   run `vision_analyze` on both artifacts. Use the contact-sheet
   prompt for `contact_sheet.png` and the blocking prompt for `blocking.png`.

   `contact_sheet.png`:

   > You are QA-ing a 2.5D animated scene contact sheet. Answer each question PASS or FAIL with one line of evidence.
   > 1. Is Nine (red card, label `nine >`) on the left facing right and Ferrum (blue card, label `< ferrum`) on the right facing left in every keyframe cell?
   > 2. Is any actor clipped by or touching the frame edges?
   > 3. Do actors overlap each other unexpectedly?
   > 4. Is any cell black, empty or obviously broken? (The cell explicitly captioned `PADDING CELL / no keyframe here` is intentional and is not a keyframe.)
   > 5. Do the labels (time, beat, setup) read legibly at phone size, and do they match the action? During a camera move the setup label reads `moving NN%` to match the interpolated framing.
   > End with `VERDICT: PASS` only if all answers are PASS, else `VERDICT: FAIL`.

   `phone_poses.png` (360 px-wide sheet built by
   `python -m slate_stage.qa.pose_sheet out/rigs` from the rig pose sheets):

   > You are QA-ing a 360 px-wide phone sheet of rig poses for a 2.5D animated scene.
   > Answer each question PASS or FAIL with one line of evidence.
   > 1. Is every cell legible at phone size (label and figure readable, no black or broken cell)?
   > 2. Does each figure hold together at every channel limit: no new holes, detached fragments, or mirrored figures?
   > 3. Does each figure read as the aired character (Nine = Mk III skull with optic + scroll, Ferrum = Adept with monocle, grille, servo arm, candle staff)?
   > End with `VERDICT: PASS` only if all answers are PASS, else `VERDICT: FAIL`.

   Numeric gate: `uv run python -m slate_stage.qa.rig_gates out/rigs` (exit 0 = pass).
   Rest IoU >= 0.98 vs approved alpha; at each channel limit (posed frame mapped back
   into the rest frame) new detached-fragment area <= 2% and new enclosed-hole area
   <= 5% of the rest silhouette, bbox-aligned coverage delta <= 0.40
   (`--coverage-tolerance`; worst measured 0.34); every scale.x > 0. A fragment or
   hole is "new" when it overlaps no fragment/hole of the rest silhouette (matched by
   overlap, so closing a rest hole cannot cancel holes opened elsewhere). The gate
   also fails unless every declared rig has rendered rest, every library pose and
   every channel min/max (plan: `slate_stage/rigs/pose_specs.py`), and the rest
   render must match the approved art's pixel size.

   `blocking.png`:

   > You are QA-ing a top-down blocking diagram for a 2.5D animated scene. Answer each question PASS or FAIL with one line of evidence.
   > 1. Is Nine (red) on the left facing right and Ferrum (blue) on the right facing left?
   > 2. Is any actor marker clipped by or touching the diagram edges?
   > 3. Do the actor markers overlap each other unexpectedly?
   > 4. Is any part of the diagram black, empty or obviously broken?
   > 5. Do the station labels (`setup:...`, `cam:...`) read legibly at phone size?
   > 6. Do the facing arrows and camera frusta agree with the station labels (the left-station camera frames from the left, the right-station camera from the right)?
   > End with `VERDICT: PASS` only if all answers are PASS, else `VERDICT: FAIL`.

## Set gates (SS-SET1)

Render a set scene on a host without the cast, then gate the frames:

```
python tools/render_scene.py <host> scenes/set_reliquary_<cam>.yaml out/<host>/<cam> \
  --profile show --frames 96 --hide-cast --timing --ensure-site     # on the host, via media-run
uv run python -m slate_stage.qa.set_gates out/<host>/<cam> --scene scenes/set_reliquary_<cam>.yaml --json
uv run python -m slate_stage.qa.set_gates sheet out/<host>/cog_wide out/<host>/cog_close \
  out/<host>/cog_gap out/<host>/cog_feed --out bench/qa/set_reliquary_sheet.png
```

`set_gates` exits 0 on pass, 1 on fail, 2 on a usage error. Checks (JSON
`{passed, scene, camera, frames, checks, reasons}`):

- `black_frame`: `gates.check_black_frame` on every frame.
- `flicker`: `qa.flicker` when the scene has a `candle_flicker` fx (skipped otherwise).
- `glass`: `qa.glass` on frame 1 (lit and green glass).
- `plate_parity`: `qa.plate_parity` with the glass masked. Reported with `informational: true`
  and never failing: the hosts and per-setup grading belong to `SS-SLICE`.

`sheet` writes frame 1 of up to four render dirs as a 2x2 sheet of 480x270 cells (960x540), in
the order given (wide, close, gap, feed). Pass it to `vision_analyze` with this prompt
(pass = yes, yes, yes, no):

> A 2x2 sheet of four camera setups of one set: top-left wide, top-right close, bottom-left gap, bottom-right feed. Answer yes or no with one sentence each: (1) Is every cell a readable, non-black image of a dark gothic machine shrine? (2) Does the wide cell show a green screen with bright green text or an emblem, and candles with warm light? (3) Does the feed cell show the same screen larger? (4) Is there an obvious rendering defect: magenta or pink areas, a hard rectangular seam or doubled outline around the machine housing or the candles, a blown-out white area, or a stretched image?

Halo wording: when a render shows a bright rim or glow around a cutout, card or housing edge, ask
it as its own question, `Is there a bright or colored halo (a fringe of lighter or tinted pixels)
along the outline of the actors, cards or machine housing?` (pass = no). Each sheet is read three
times (3 of 3 rule above); one FAIL in any read fails the sheet.

Plate parity has two modes. Plain `qa.plate_parity` (SSIM >= 0.85, luma ratio 0.90..1.10) is the
gate of the bare diorama and runs on a bare render: `SLATE_SET_HOOKS=off`, or
`tools/render_scene.py ... --bare-set`, with `--profile preview --frames 1 --hide-cast`. A frame
rendered with the hooks on (candles, lit glass) is checked with
`--mask-glass --min 0.80 --ratio 1.00,1.25` (`cog_wide`, epic Ticket 4).

Known non-goal: rig cards are Principled without emission and the set adds no key light, so
hosts read dark inside the set under EEVEE (fixed with the parity work in `SS-SLICE`).

## Temporal Transition QA (`qa.transitions`) and Cut-Pair Sheet

Deterministic temporal checks on rendered `preview*.png` sequences (no vision model required):

```sh
uv run python -m slate_stage.qa.transitions scenes/ep09_s02_excerpt.yaml out/   [--start 0.0] [--cut-tolerance-frames 1] [--freeze-frames 45] [--cues cues.json] [--check-axis] [--json]
```

Exit codes: `0` pass, `1` fail, `2` input/usage error. Checks:

- `cut_timing`: every scheduled hard cut inside the rendered window has a real frame-to-frame
  visual discontinuity (`1 - SSIM >= 0.15`) within `±1` frame of `Beat.t_start`.
- `flash_frame`: catches isolated 1-frame glitches where `SSIM(f-1, f)` and `SSIM(f, f+1)` drop
  below `0.75` while `SSIM(f-1, f+1) >= 0.92`.
- `unexpected_cut`: flags unscheduled hard discontinuities (`1 - SSIM >= 0.35`) outside scheduled
  beat boundaries and `camera_moves` endpoints.
- `abnormal_freeze`: flags `>= N` consecutive frozen frame steps (`MAD < 0.2`) inside active
  `camera_moves` or speech intervals (when `--cues` is supplied).
- `lighting_drift`: across `hold` (same-setup) boundaries without `expect_lighting_shift` or a
  `glass_ref` change, checks mean luma jump (`<= 12%`) and R/B white-balance shift (`<= 10%`).
- `screen_axis`: enforces 180° screen-space L/R continuity on beats with explicit `transition:`
  blocks (or all cuts with `--check-axis`).

For human or vision-model spot checks of cuts, build a 2-column outgoing/incoming cut-pair sheet:

```sh
uv run python -m slate_stage.contact_sheet scenes/ep09_s02_excerpt.yaml out/   --transitions --out out/transitions_sheet.png
```

Pass `transitions_sheet.png` to `vision_analyze` with this prompt (pass = yes, yes, no, yes):

> Each row is one cut pair: left cell is the outgoing frame (`OUT`), right cell is the incoming frame (`IN`). Answer yes or no with one sentence each: (1) Does every hard-cut row show a clean, crisp cut with no motion smear or half-interpolated camera between left and right? (2) Do recurring actors keep consistent left-to-right screen orientation unless labeled as an intentional cut reversal? (3) Are there any sudden unintended lighting pops, white-balance shifts, or broken rig poses across hold/same-setup pairs? (4) Is the composition in both cells legible, non-black, and free of clipped heads or props?

Audio/loudness QA stays in youtube-pilot.

## Look parity against aired EP16 v7 (`qa.look_parity`)

Fails a host frame that is brighter or more washed out than the aired look (the EP17 r007 golden
bloom passed every other gate). Pure Python; needs the `ffmpeg` binary for `--run`.

```sh
uv run python -m slate_stage.qa.look_parity --image F.png --camera cog_gap \
  --set-ref reliquary_mechanicus_v1 [--glass-ref G.png] [--config FILE] [--json OUT]
uv run python -m slate_stage.qa.look_parity --run RUN_DIR [--config FILE] [--json OUT]
```

Exit `0` pass, `1` gate failure, `2` input error. `--run` reads `manifest/long_manifest.json`,
takes camera from each `kind: host` window and set/`glass_ref` from the beat of
`stage_scenes/<scene>/scene.yaml` with the same frame range, and samples three frames of
`final/<episode>_final.mp4` (0.5 s inside the opening, the middle, 0.5 s inside the end; closer
together in a short window, but three different frames in every window of three or more). It never
touches `stage_qa.json` (scene receipts bind its sha).

**Input binding (`--run`).** The whole manifest passes `import_long_manifest.validate_manifest`
(structure, `manifest_sha256`, contiguous windows), and every window agrees with
`schema/routing_matrix.v1.json`, before host windows are picked; otherwise exit `2`. `setup` must be
known, `kind` and `camera` must equal its matrix entry, and so must `route`, except that a host
window with a truthy `controls.curse` takes the `censor` route (it is still measured). Frames are selected by decoded frame index in one full
decode pass, never by a timestamp seek. The video must run at exactly `fps_num/fps_den`, with
evenly spaced timestamps, and hold exactly `total_frames` frames; otherwise every host window fails
(exit `1`). The setup is resolved at the render timestamp of every sampled frame (`n / fps`, with
`n` the frame counted from the scene's first frame, as `blender/director.py` keys the camera). It
must be the same setup at all of them, and the beat's `setup_id` when it names one. At each of those
timestamps its set and `glass_ref` must be usable and the camera that `camera_program` computes
(position, rotation, lens, shift) must equal `reliquary_math.camera_for(camera)`. No `camera_moves`
entry may be active in the window (checked with half a frame of margin on both sides).

Luma is Rec.709 on the encoded RGB values, on a 1920x1080 frame only. The gated values are computed
and compared without rounding to 8 bits.

| Check | Fails when | Applies to |
|---|---|---|
| mean | `> 0.24` | every host frame |
| clip fraction (luma > 0.95) | `> 0.005` | every host frame |
| dark fraction (luma < 0.12) | outside `[0.35, 0.70]` | every host frame |
| rim-rail p95 (0-255) | `> 190` | `reliquary_mechanicus_v1` cameras that frame the rail: `cog_wide`, `cog_gap`, `cog_feed` |

p50 and p90 are reported (as 8-bit levels), not gated. The rail band is the right outer chamfer of the 3D brass
bezel, projected from `mechanicus_screen_math` / `reliquary_math` (`look_parity.rail_box`);
`cog_close` does not frame it. The value is the highest exact nearest-rank p95 of any
`RAIL_STRIP_PX` (8px) wide contiguous vertical strip of the band, sliding by 1px (the whole band if
it is narrower). Limit of the rule: a 1px strip shorter than 40% of the band height passes (it is at
most 5% of the 8px strip). A full-height 1px strip fails, and so can a bright prop covering more
than 5% of one 8px strip.

**Glass rule.** When the setup has a `glass_ref` (emissive CRT card), the on-screen part of
`reliquary_math.glass_rect_for_set` is left out of mean, p50, p90, clip and dark fraction.
`--image` cannot know the setup, so it masks only when `--glass-ref` is given. A `glass_ref` that is
neither null nor a non-empty string fails.

**Fail closed.** Unreadable or missing frame or video, missing manifest, zero host windows,
missing or schema-invalid `scene.yaml`, no matching beat, a camera/set outside `applies_to` of
`slate_stage/qa/reference/ep16_v7_look.json`, an effective camera that is not the calibrated one, or
a frame that is not 1920x1080. A NaN, infinite or oversized number in the config, manifest or scene
is an input error (exit `2`). Once the arguments parse, every error, expected or not, replaces the
`--json` file with a `passed: false` report.

**Overrides.** Only `--config FILE` (`config=` in Python), a JSON object with any of `max_mean`,
`max_clip_fraction`, `max_rail_p95`, `min_dark_fraction`, `max_dark_fraction`. Unknown keys and
non-finite or oversized values are errors. No environment variable is read. The report records the file name,
its sha256 and the values under `override`.

**Stage host.** `look_parity.stage_qa_check(frames, camera, set_ref, glass_ref)` returns the
`{"rc", "report"}` entry for `windows[wid].checks["look_parity"]`. For `stage_build --merge-qa`,
write `--json OUT_DIR/qa_look_parity.json` after the render; the merge then enforces it (it does
not require the receipt to exist).

**Calibration** (thresholds above, three frames per host window). The EP16 v7 figures are not
from the unmodified run: they need a manifest copy with a shortened outro (below).

- Aired EP16 v7 (scene files regenerated with `import_long_manifest`), all 91 host windows:
  7 fail. Rail p95 fails 6 in `cog_feed` (max 212.1), 0 in `cog_gap` (max 188.8), 0 in `cog_wide`
  and `cog_close`. Dark fraction fails 1 `cog_wide` window (0.742 with the glass left out, `scene_06` w12). The aired
  master is the painted-plate composite and has no 3D rail, so its rail readings are painted art:
  these rail failures say nothing about the 3D bezel, and a `--run` of this master does not pass.
  Its outro was cut to 19464 frames while its manifest still says 19555, so `--run` rejects the pair as is;
  these numbers come from a copy of the manifest with the outro window shortened and re-signed.
- EP17 r007: 98 of 98 fail on mean and clip.

## Portrait (9:16) gates

| Gate | Invocation | Rule |
|---|---|---|
| Shorts safe zone | `qa.gates --aspect 9:16 --safe-boxes safe_boxes.json` | Cast boxes and every `glass` box inside `SHORTS_SAFE_MARGINS` (left .05, right .14, top .08, bottom .20 = `[54, 153.6, 928.8, 1536]` at 1080x1920); cast overlap still checked, and no cast box may intersect a `glass` box. The `actor_boxes` in `--safe-boxes` are the cast when no `--boxes`/`--scene` is given; empty or malformed input exits 2; under `--framing punchin` the `glass` bounds are still checked. `--t` and `--framing` are unchanged. |
| Portrait glass | `qa.glass --camera portrait_wide [--tone receipt]` | Same luma / green (or receipt) rule on the portrait glass rect. |
| Set gates | `qa.set_gates ... --glass-tone receipt` | A 9:16 scene defaults the camera to `portrait_wide`; flicker and plate parity are skipped (`portrait frame`). |
| Sheets | `qa.contact_sheet` | `.jpg`/`.jpeg` sheets are written at JPEG quality 92. |

`stage_build --merge-qa OUT_DIR [--json PATH]` merges `render_metrics.json` and `qa_*.json` into
`OUT_DIR/qa.json` (fails closed: no receipts, an unreadable receipt or a non-`true` `passed`
is a failure).

## Scene health probe

`director.py --qa` also writes `OUT/probe.json` (read-only: Blender version, engine, `view_transform`
and `look`, unit system/scale, resolution/fps/frame range, active compute device, object counts,
world bounds, missing images, unresolved image sequences, missing linked libraries, non-uniform scale
warnings). Gate it into a receipt that `--merge-qa` picks up:

```
uv run python -m slate_stage.qa.probe_gates OUT/probe.json [--out OUT/qa_probe.json] [--allow-missing-assets] [--json]
```

Exit 0 pass, 1 gate failure, 2 unreadable or malformed input. Fails on a missing image or library,
an unresolved sequence (waived by `--allow-missing-assets`), unit scale != 1.0, a `view_transform`/
`look` other than `Standard`/`None`, or absent/non-finite/inverted bounds. Set
`SLATE_STRICT_DEVICE=1` when running the director to also require a GPU compute device; software
CI smoke runs leave it off. The receipt is `{passed, checks, reasons, probe_path}`. Run it after the
render so the receipt is newer than `render_metrics.json`. A bare `--fast` run never applies a
render profile, so it keeps Blender's default `AgX` and the gate fails it; pass `--profile` (for
example `--profile preview`) for a probe that can pass.

## Glass text layout and readability

Public card renderer (no private `cogitator`): `uv run python -m slate_stage.glass_layout --manifest M.json --scene-id S --out-dir glass [--font-dir D] [--asset-root R]`, or `tools/glass_export.py --engine public` for one spec. Fonts resolve `--font-dir` → `$SLATE_FONT_DIR` → `assets/fonts/`. Copy under the per-camera floor (`cog_feed` body 38 / quote 36 / attr 34, max 8 lines; `cog_wide` 58 / 54 / 52, max 4 lines) raises `GlassOversetError`; a missing font raises `FontNotFoundError`; bad `spec_sha256` or image path escapes exit 2.

```
uv run python -m slate_stage.qa.glass --frame F.png --camera cog_wide [--tone green|receipt|image] [--require-visible] [--json]
uv run python -m slate_stage.qa.text_readability --frame F.png --camera cog_wide --display copy --layout-kind ordinary_copy [--set-ref SET] [--json]
```

`--require-visible` turns the off-screen skip into a failure (exit 1). `text_readability` checks 1920x1080 and 390x219 renditions: WCAG contrast ≥ 4.5, occupancy 0.05–0.65, empty outer 2 px ring, line-band height ≥ 24 px (22 for quotes); `image` cards use luma mean/std/range; `display none` skips off-screen `cog_close` and requires `cog_gap` to stay blank. Exit 0 pass/skipped, 1 fail, 2 usage. These are fixture-level simulations, not Blender acceptance. `--set-ref` (on `glass` and `text_readability`) names the set that rendered the frame: a standalone `mechanicus_screen*_v1` is measured against its own projected CRT rim (`mechanicus_screen_math.crt_rect_in_camera`), every other set (or none) against the painted-plate glass rect. Callers must pass the window's `set_ref`; thresholds are the same for every set.

## Pair sheet (`target | render`, `prev | curr`)

```
uv run python -m slate_stage.qa.pair_sheet --left t1.png t2.png --right r1.png r2.png \
  [--labels "target|render" "prev|curr"] --out pair_sheet.png [--cell 480x270] [--score]
uv run python -m slate_stage.qa.pair_sheet --left-dir DIR_A --right-dir DIR_B --out pair_sheet.png
```

One row per pair, caption strip on top (`left | right`), aspect-preserving cells. `--score` adds
luma SSIM and the mean-luma ratio (right / left) to the right caption. Directories pair by sorted
filename. Exit 2 on mismatched counts, missing or unreadable images, a bad `--cell`, or a bad
`--out` suffix; the sheet is written atomically (temp file, then rename).

## Fresh-context visual critic

The critic scores a stage from its artifacts only. It must run in a **fresh context**: a separate
reviewer or `vision_analyze` turn, never the builder session that authored the geometry or
lighting. The builder's reasoning is not passed along; the critic gets files and the rubric.

Inputs: `probe.json`, `qa_clearance.json`, `blocking.png`, `off_axis_sheet.png`,
`contact_sheet.png`, and `pair_sheet.png` (reference against render, or previous against current
round). Numeric gates (`probe_gates`, clearance, `qa.gates`) must already pass; the critic is not
a substitute for them.

| Tier | Score | Judges |
|---|---|---|
| 1 | 0-3 | Shape and blocking: silhouettes, scale, stations, no floating or missing geometry |
| 2 | 3-5 | Light and colour: key/fill direction, exposure, palette, white balance |
| 3 | 5-7 | Materials: surface response, roughness, believable contrast between materials |
| 4 | 7-9 | Detail: secondary forms, wear, edge breakup, set dressing |
| 5 | 9-10 | Polish: no artifacts, consistent look across shots |

A score belongs to the lowest tier that still has a visible defect; do not credit tier-3 materials
while tier-1 blocking is wrong. The critic returns the score, the tier, and at most three concrete
defects.

- **Exit:** score `>= 8`, and 3-of-3 independent `vision_analyze` passes (each a separate call on
  the same sheets) all score `>= 8`. Any single read below 8 is a fail; take the lowest as the
  round score.
- **Stall detection:** track the round score. If it gains `< +1` across 2 consecutive rounds, stop
  tweaking. Make an architectural reset: change the approach, geometry or asset (for example
  re-block, swap the asset, or restart the lighting rig) before the next round. Do not spend a
  third round on the same approach.
