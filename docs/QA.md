# QA: contact sheet, blocking view, gates

Workflow for agents iterating on a scene before any full render.

1. **Render preview + QA artifacts** (on a render host via `media-run`, never omarchy):

   ```
   blender -b --factory-startup -P blender/director.py -- scenes/sample.yaml out --fast --frames 24 --qa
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

3. **Vision check**: run `vision_analyze` on `contact_sheet.png` and `blocking.png` with:

   > You are QA-ing a 2.5D animated scene. Answer each question PASS or FAIL with one line of evidence.
   > 1. Is Nine on the left facing right and Ferrum on the right facing left in every cell?
   > 2. Is any actor clipped by or touching the frame edges?
   > 3. Do actors overlap each other unexpectedly?
   > 4. Is any cell black, empty or obviously broken?
   > 5. Do the labels (time, beat, setup) read legibly at phone size, and do they match the action?
   > 6. In blocking.png, do arrows and the camera frustum agree with the cell framing?
   > End with `VERDICT: PASS` only if all answers are PASS, else `VERDICT: FAIL`.

Audio/loudness QA stays in youtube-pilot.
