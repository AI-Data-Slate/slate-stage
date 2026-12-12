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

3. **Vision check**: run `vision_analyze` on both artifacts. Use the contact-sheet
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

Audio/loudness QA stays in youtube-pilot.
