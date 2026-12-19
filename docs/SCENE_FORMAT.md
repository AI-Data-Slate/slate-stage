# Scene Format (`scene.yaml`)

Scene files are YAML documents validated against [`schema/scene.schema.json`](../schema/scene.schema.json)
and the Pydantic models in `slate_stage/schema.py`. Every field below is required unless noted
with a default.

## Top level

| Field | Type | Description |
|---|---|---|
| `meta` | object | Scene timing and output format (required) |
| `cast` | array | Actor entries (required, min 1) |
| `setups` | array | Camera stations / set locations (required, min 1) |
| `beats` | array | Timed acting beats (required) |
| `camera_moves` | array | Camera movements (default: empty) |
| `fx` | array | Visual effects (default: empty) |
| `audio` | object | Audio stems and cue reference (required) |

## `meta`

| Field | Type | Description |
|---|---|---|
| `fps` | integer 1..120 | Frames per second |
| `resolution` | [int, int] | Width, height in pixels |
| `aspect` | `"16:9"` or `"9:16"` | Landscape or portrait (Shorts) |

## `cast[]` — actor entries

| Field | Type | Description |
|---|---|---|
| `id` | string | Unique actor identifier (e.g., `nine`, `ferrum`) |
| `rig_ref` | string | Rig/asset reference (`skull_mk3`, `adept_v3`, …) |
| `setup_id` | string | Which setup/station the actor occupies |
| `facing` | `left` \| `right` \| `up` \| `down` | Facing direction |
| `mirror` | boolean (default `false`) | True only for symmetric rigs; **asymmetric rigs must never be mirrored** |

Blocking rules: Nine left facing right, Ferrum right facing left. See PLAN.md.

## `setups[]` — camera stations

| Field | Type | Description |
|---|---|---|
| `id` | string | Unique setup identifier |
| `set_ref` | string | Set geometry reference (`reliquary_table`, …) |
| `camera_pos` | [float, float, float] | Camera position (x, y, z); 1 unit = 1 m |
| `camera_rotation` | [float, float, float] (default `[0,0,0]`) | Euler rotation in degrees |
| `framing` | `wide` \| `medium` \| `closeup` (default `medium`) | Framing style |
| `camera_lens_mm` | float >= 1 (default `50.0`; Blender clamps below 1 mm) | Focal length in mm on a 36 mm sensor, horizontal fit |
| `camera_shift` | [float, float] (default `[0,0]`) | Lens shift in units of the frame width; +x moves the view window right, +y up |
| `camera_fstop` | float >= 0 (default `0.0`) | f-stop; `0` turns depth of field off |
| `camera_focus_m` | float >= 0 (default `0.0`) | Focus distance in metres; must be > 0 when `camera_fstop > 0` |
| `cast_marks` | map actor id → placement (default `{}`) | Where each actor stands while this setup is active (see below) |
| `glass_ref` | string \| null (default null) | Glass PNG for this setup, repo-relative or absolute; null uses the committed default still. A missing explicit path is reported, never replaced by the default |

`cast_marks` placements: `position` `[x, y, z]` in metres, `scale` float `> 0` (default `1.0`,
uniform) and `rig_variant` string \| null (wins over the cast entry's variant). The card is
anchored so the variant's `origin_pct` (rig manifest, percent of the cut-out width/height;
default `[50, 100]`) lands on `position`. `qa.geometry` projects marked actors from these;
actors without a mark keep the placeholder floor card.

During a `camera_moves` entry, lens and shift interpolate with the same alpha as the position;
`camera_fstop` and `camera_focus_m` never interpolate: they come from the start setup of the
move until it ends and from the target setup afterwards (`camera_program.active_setup`).

## `beats[]` — timed acting

| Field | Type | Description |
|---|---|---|
| `id` | string | Unique beat identifier |
| `t_start` | number ≥ 0 | Start time in seconds |
| `t_end` | number ≥ 0 | End time in seconds (must be > `t_start`) |
| `actor_id` | string | Actor performing this beat (must exist in `cast`) |
| `actions` | object | See below |
| `cue_ref` | string \| null (default null) | Audio cue reference |
| `setup_id` | string | null (default null) | Setup the camera cuts to for this beat; null uses the acting cast member's `setup_id`. Must exist in `setups` |
| `transition` | object | null (default null) | Optional shot-entry transition contract (see below); inferred from setup changes when omitted |

`transition` fields (all optional; when omitted, a setup change infers `hard_cut` with rig-history flush and `pose_ease_frames=0`, while staying on the same setup infers `hold` with `pose_ease_frames=6`):

| Field | Type | Description |
|---|---|---|
| `cut_type` | `hard_cut` \| `match_cut` \| `hold` \| `camera_move` | Boundary type on beat entry (default `hard_cut`) |
| `pose_ease_frames` | integer `0..30` (default `6`) | Frames to smoothstep non-speech pose offsets on intra-shot transitions; ignored on hard cuts unless `entry_pose` is set |
| `flush_rig_history` | boolean \| null (default `null`) | Override cut-time rig-easing history flush (`null` flushes on `hard_cut`/`match_cut`, keeps history on `hold`/`camera_move`) |
| `entry_pose` | string \| null (default `null`) | Explicit starting pose before easing into `actions.pose`; validated against the actor's pose library |
| `allow_axis_cross` | boolean (default `false`) | Explicit opt-in when a hard cut intentionally flips left/right screen order (180° rule) |
| `expect_lighting_shift` | boolean (default `false`) | Allow intentional luma/white-balance change across a hold boundary (auto-allowed when `glass_ref` changes) |

`actions` fields (all optional):

| Field | Type | Description |
|---|---|---|
| `pose` | string \| null | Explicit pose name from `assets/poses/<character>.yaml` (see below); wins over `emotion`; unknown names are a validation error |
| `emotion` | string \| null | Free-text emotion tag (`thrilled`, `dry`, `ominous`, …); looked up in the rig's `emotion_aliases`; unknown/missing maps to `rest`, never an error |
| `look_at` | string \| null | Actor id to look at (must exist) |
| `move_to` | [float, float, float] \| null | Target position (x, y, z) |
| `gesture` | string \| null | Gesture library reference |

### Pose + mood library

`assets/poses/ferrum.yaml` (`adept_v3`) and `assets/poses/nine.yaml` (`skull_mk3`) define
named poses as **absolute SS-PERF channel targets**, all inside the rig clamps
(`slate_stage.perform.channels`, STYLE_GUIDE §6). Ferrum has `rest`, `speak`, `alarm`,
`smug`, `droop`; Nine has `rest`, `speak`, `alarm`, `droop`, `hover`, `perch`,
`lean_forward` (the sample scene's blocking pose). Each file carries an
`emotion_aliases` table: free-text emotions such as `thrilled`, `ominous` and
`authoritative` map to a pose; anything unlisted falls back to `rest`.

Poses are a steady **base offset** only. `performance.json` remains byte-identical and
the SS-PERF curves are layered additively on top, then clamped; speech channels
(`jaw`, `optic`, `grille`, `head_lift`) are never shifted by a pose, so `qa.sync` still
reads the original lip-sync curves. Every library pose is also baked to a named
`POSE_<rig>_<name>` Action in `scene.glb` for Godot consumers.

## `camera_moves[]`

| Field | Type | Description |
|---|---|---|
| `id` | string | Unique identifier |
| `setup_id` | string | Starting setup |
| `target_setup_id` | string \| null | Ending setup (null = stationary) |
| `t_start`, `t_end` | number ≥ 0 | Move duration (`t_end > t_start`) |
| `move_kind` | `lerp` \| `orbit` \| `dolly_zoom` \| `path` \| `rack` \| `walk` \| null | Optional trajectory (default null = `lerp`: interpolate `setup_id` → `target_setup_id`, unchanged) |
| `params` | object | Per-kind parameters below (default `{}`); unknown or missing keys fail validation |

Named trajectories are pure Python (`slate_stage/camera_moves.py`) and are baked per frame by the
same layered-action keyframing as every other move. Every move is continuous with its neighbours:
the pose eases from the `setup_id` station at `t_start` into the trajectory, and, when
`target_setup_id` is set, from the trajectory into that station at `t_end` (lens and shift ease
start → end as well; no correction is applied when the params already agree with the stations).
Without `target_setup_id` the move ends on the trajectory's own end pose. `dolly_zoom` owns its
lens, so it requires `lens_start_mm` to equal the start setup's `camera_lens_mm` and rejects
`target_setup_id`. Points are `[x, y, z]` metres; `target` is a world point the camera aims at.
Camera move ids must be unique.

| `move_kind` | Required `params` | Optional `params` |
|---|---|---|
| `orbit` | `target`, `radius_m` > 0, `angle_deg_start`, `angle_deg_end` (must differ; 0° = +X, counter-clockwise) | `height_m` (camera height above `target`; default the start station's) |
| `dolly_zoom` | `target`, `lens_start_mm` > 0, `lens_end_mm` > 0 | — (distance follows `lens / lens_start_mm` from the start station on a 36 mm sensor, so subject width stays constant) |
| `path` | `waypoints` (≥ 2 points, non-zero length; Catmull-Rom through each) | `target` *or* `look_at` (one point per waypoint); neither = follow the path tangent |
| `rack` | `focus_start_m` > 0, `focus_end_m` > 0 (must differ) | — (camera held; start setup needs `camera_fstop > 0`; smoothstep pull) |
| `walk` | — | `amplitude_m` ≥ 0 (0.02), `rot_deg` ≥ 0 (0.4), `freq_hz` > 0 (1.5), `seed` int (default: stable hash of the move `id`) |

`walk` is a deterministic damped-spring handheld offset on the base station (zero at both ends of
the move). During a `rack` move `camera_focus_m` is replaced by the pulled distance and
`dof.focus_distance` keys ramp linearly; hard cuts and every other DOF key stay `CONSTANT`.
Colour grading stays in `ffmpeg`; none of these moves touch the compositor.

## `fx[]`

| Field | Type | Description |
|---|---|---|
| `id` | string | Unique identifier |
| `kind` | `candle_flicker` \| `smoke` \| `shake` | FX type |
| `t_start`, `t_end` | number ≥ 0 | Duration (`t_end > t_start`) |
| `intensity` | number 0..5 (default 1) | Intensity multiplier |

## `audio`

| Field | Type | Description |
|---|---|---|
| `stems` | array of strings | Audio stem paths (relative to scene file or absolute) |
| `cues_ref` | string | Path to `cues.json` (lip-sync timings) |

## Semantic validation

The CLI `python -m slate_stage.validate scenes/sample.yaml` performs these checks beyond the
JSON Schema:

- Every beat's `actor_id` exists in `cast`.
- Every actor's `setup_id` and every camera move's setups exist in `setups`.
- No overlapping beats for the same actor.
- No beat ends after the audio duration (derived from `cues.json`).
- No mirrored asymmetric rigs.
- `look_at` references an existing actor.
- Every `Beat.setup_id` exists in `setups`; every `cast_marks` key is a cast actor and its
  `rig_variant` exists in that rig's manifest `variants`.
- Unique `Beat.id` values and minimum 2-frame beat duration (prevents 1-frame flash slivers).
- `transition.cut_type: hard_cut` does not fall strictly inside an active `camera_moves` range,
  and `transition.entry_pose` exists in the actor's pose library.
- 180° screen-space L/R continuity across cuts for beats declaring `transition:` (or all cuts
  with `--strict-continuity`) unless `transition.allow_axis_cross: true`.

Exit code 0 on success, 1 with readable errors otherwise.

For the lip-sync data referenced by `audio.cues_ref`, see [CUES_FORMAT.md](CUES_FORMAT.md).

## Portrait (9:16) scenes

A Shorts scene sets `meta.aspect: "9:16"` and `meta.resolution: [1080, 1920]` and uses
`set_ref: reliquary_portrait_v1` on every setup. The portrait set reuses the `reliquary_v1` art
(the registry's `ART_REF_BY_SET` maps it) and differs only in camera crop and glass rect, both
derived in `slate_stage/sets/reliquary_math.py` (`portrait_camera`, `portrait_glass_rect_world`).

- `cast` is required (both actors) and `fx` is `[]`.
- Every setup carries `cast_marks` for every actor; marks sit below the glass.
- `glass_ref` points at the per-beat glass PNG exported with `tools/glass_export.py`.
- `python -m slate_stage.tools.short_scene --spec S.json --timeline T.json --out DIR` writes
  `scene.yaml`, `performance.json` and `safe_boxes.json` (`glass` + `actor_boxes`, 1080x1920 px).
  Each entry of a beat's `turns` becomes one scene beat whose `setup_id` is that beat's setup.

## Strict keys, frame-exact beats and long-manifest scenes

Every model rejects unknown keys (`extra="forbid"`): a typo fails `load_scene` instead of being
dropped silently.

- `setups[].glass_sha256` (optional): SHA-256 of the rendered Glass PNG bytes named by `glass_ref`.
  `stage_build` refuses a PNG whose bytes disagree.
- `beats[].frame_start` / `frame_end` (optional ints, `frame_end - frame_start >= 2`): scene-frame
  exact span. A scene is either fully framed or not framed at all; a mix is a `ValidationError`.
  In a framed scene `abs(t_start - frame_start / fps) <= 1e-6` (same for `t_end`) and beats are
  sorted and non-overlapping. Legacy scenes stay unframed.

`python -m slate_stage.tools.import_long_manifest --manifest M --scene-id S --out-scene … --out-cues …`
writes `scene.yaml`, `cues.json` and `performance.json` (beside the cues, or `--out-perf`) for one
scene of a `slate-stage/long-manifest/v1` (schema: `schema/long_manifest.schema.json`). One `Setup`
per `(camera, glass spec)`, one beat per `candidate_stage` window; retained windows become gaps.
`--cues-source` rebases raw-WAV cues (never applying `lead_s`). Exit code `2` on any violation.
`python -m slate_stage.routing --shots F` checks shots against the closed `routing-matrix/v1`
(`schema/routing_matrix.v1.json`), also exit `2`. `validate.py` keeps exit `1` for semantic errors.

### Per-shot invalidation (`stage_build`)

A framed scene plans only covered beats (retained gaps are never rendered); jobs carry
`start_frame`/`end_frame`/`beat_ids`. Each shot's `.receipt.json` stores `shot_digest` (its own
setup, beats, camera history, cues, performance, Glass bytes, rig/set manifests, 37 renderer
sources, profile, resolution, fps and `BLENDER_VERSION_PIN`) and per-frame SHA-256s, so `--resume`
re-renders only shots whose inputs or frames changed. `--strict-assets` turns a missing input into
exit `2`; without it a missing file is hashed as `<absent>`.
