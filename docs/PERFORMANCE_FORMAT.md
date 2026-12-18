# Performance Format (`performance.json` v1)

`performance.json` is the acting map: a deterministic, frame-quantised set of curves the
Blender director bakes into Actions. It is produced from `cues.json` v1:

```sh
uv run python -m slate_stage.perform scenes/ep09_s02/cues.json \
  --out scenes/ep09_s02/performance.json \
  [--scene scenes/ep09_s02.yaml]
```

`--scene` is optional. When supplied, beat `actions.emotion` values on Ferrum's beats
select mood presets (`alarm|smug|droop`; unknown values are neutral). Without it every
Ferrum channel is neutral.

## Top level

```json
{"version": 1, "fps": 24, "actors": {"nine": {...}, "ferrum": {...}}}
```

- `version` is always `1`.
- `fps` is copied from `cues.json`.
- `actors` keys are stage actor ids (`nine`, `ferrum`). An actor with no turns is omitted.
- Each channel is `[[frame, value], ...]`, sorted by integer frame, with a key at the
  first and last frame and no repeated consecutive values. Frames are in **video time**:
  `frame = round((scene_time_s + cues.lead_s) * fps)`.

## Channels

All clamp constants live in `slate_stage/perform/channels.py`. Speech channels return to
their rest value outside the actor's own turns; idle channels (`hover`, blinks, breath)
may move at any time.

### Nine (`nine`, DRONE)

| Channel | Unit | Rest | Range / rule |
|---|---|---|---|
| `jaw` | 0..1 open | 0.0 | Rhubarb shape table: X/A=0.0, B=0.25, C=0.5, D=1.0, E=0.6, F=0.3, G=0.2, H=0.45; 2-frame forward ease inside the actor's turn (onset carries the target, ramp lands on it, real onsets win) and the value is held until the next cue or turn boundary. The sync gate checks these onsets. |
| `optic` | 0..1 intensity | 0.0 | Sampled RMS envelope with 80 ms attack and 250 ms release applied per frame (a short pulse stays short); 0 outside own turns. |
| `hover` | units bob | 0.0 | Deterministic sine, period 2.4 s, phase from a stable hash of the actor id. |
| `tilt` | degrees | 0.0 | Accents at Whisper word onsets; clamped to ±5°. |
| `push` | scale factor | 1.0 | 1.0 → 1.05 during own turns. |

### Ferrum (`ferrum`, ADEPT — no mouth)

| Channel | Unit | Rest | Range / rule |
|---|---|---|---|
| `grille` | 0..1 fill | 0.0 | Sampled RMS envelope with 80 ms attack / 250 ms release per frame; bottom slat up; 0 outside own turns. |
| `head_lift` | 0..1 lift | 0.0 | Accent at Whisper word onsets with a short release so each word can retrigger; 0 outside own turns. |
| `staff_tip` | degrees | 0.0 | ±1.2° max; `alarm` pulls the staff in (offset applied within the clamp). |
| `staff_lift` | fraction | 0.0 | 0..0.018 (1.8%) max; `alarm` pulls the staff in. |
| `monocle_iris` | 0..1 openness | 0.7 neutral | Blink dips by 0.5; alarm widens, droop narrows. |
| `monocle_lid` | 0..1 closed | 0.0 | Blink raises by 0.5; smug/droop hold half-lid. |
| `servo_a` | degrees | 0.0 | ±8° max. |
| `servo_b` | degrees | 0.0 | ±12° max; alarm raises the lamp, droop lowers it. |
| `head_tilt` | degrees | 0.0 | ±5° max; smug cocks the head. |

Mood presets (additive offsets from neutral, clamped per channel) from
`youtube-pilot/STYLE_GUIDE.md` §6:

| Mood | Effect |
|---|---|
| `alarm` | iris wide, lamp up, staff pulled in |
| `smug` | half-lid, head cocked |
| `droop` | half-lid, lamp down and dim |
| unknown / missing | neutral |

## API

- `slate_stage.perform.build_performance(cues, emotions=None)` — pure dict → dict builder.
  `emotions` maps turn index (int) or scene start time (float/str seconds) to a mood name;
  times are matched within 0.1 s and YAML integer times are never read as indices.
- `slate_stage.perform.scene_emotions_from_scene(scene)` — map Ferrum beat start times (float seconds) to emotions.
- `slate_stage.perform.channels` — clamp constants, channel units/ranges, shape table, moods.
- `slate_stage.perform.curves` — frame conversion, envelope easing, key compression.
- `slate_stage.perform.actors` — the two actor rule sets.

Idle channels span the whole scene, not just the actor's own turns: from frame 0 to the
later of the last turn end (any actor) and `cues.duration`. Nine's `hover` and Ferrum's
blinks, `servo_a`/`servo_b` listening sway (slow sine, 1.0/1.5 degrees, 5 s period, active
only outside Ferrum's turns) and mood channels therefore never freeze before a host's first
turn, after their last, or in a listening window shorter than the 4 s blink period. Speech
channels still sit at rest outside the actor's own turns.

No RNG: idle motion uses sine waves with a phase derived from a stable hash of the actor
id, so two runs produce byte-identical output.

## Continuity across cuts

Performance curves are sampled on scene time, so a cut inside a scene never restarts
a channel: baking a window and slicing a longer bake agree to `1e-4` on every channel
(`blender/perform_continuity.py: compare_full_vs_sliced_curves`, synthetic 240-frame
two-host corpus in `tests/fixtures/perform_continuity/`).

- Rig easing history is carried across a cut when the entering beat sets
  `transition.flush_rig_history: false`, and flushed on `true` (true reset boundaries).
- Nine's fixed upper-teeth card is on by default for rigs with a `cut` block.
  `SLATE_NINE_JAW_CUT=0` turns it off, `=1` forces it on, and the rig key
  `"jaw_cut": false` opts a single rig out.
- Checks: jaw onset within 1 frame of the cue, silent jaw `<= 0.01` (`< 3 px`),
  upper-teeth offsets exactly 0, Ferrum monocle drift/step `<= 2.5 px` (steps at
  `{cut, cut+1}` excluded), Nine scale within `[0.85, 1.15]` of the calibrated mark.
  `blender/measure_monocle.py` is the QA-only Blender observer
  (`slate-stage/monocle-measure/v1`).
