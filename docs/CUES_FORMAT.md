# Cues Format (`cues.json` v1)

`cues.json` is the per-scene performance source consumed by the stage. One file per scene,
produced from youtube-pilot voice inputs (timings + Whisper words + Rhubarb visemes + the scene
WAV). The JSON Schema at [`schema/cues.schema.json`](../schema/cues.schema.json) is
**documentation** for editors and external tools; the runtime validator is
`slate_stage.cues.validate_cues` (no `jsonschema` dependency).

## Time bases

All times in `cues.json` are **absolute scene-audio seconds** (the WAV starts at 0). `lead_s`
maps them to video time when the scene WAV is laid into the rendered mix.

- Source `scene_NN.timings.json` stores `speech_start_s` / `speech_end_s` **relative to each
  turn's `start_s`**. The builder (`slate_stage.cues.absolute_turns`) converts them to absolute
  scene seconds: `speech_start_s = start_s + source_speech_start_s` (same for end). Both `turns`
  and `words` in cues.json use the absolute convention.
- Whisper `words.json` word times are already scene-absolute. Each word is assigned to the turn
  whose `[start_s, end_s]` contains the word's midpoint.
- Rhubarb `mouthCues` times are relative to the sliced turn audio. `merge_rhubarb` adds the
  slice offset (normally the turn's absolute `speech_start_s`) to produce scene-time visemes.

## Top level

| Field | Type | Description |
|---|---|---|
| `version` | integer | Must be `1` |
| `fps` | integer 1..120 | Video frame rate |
| `lead_s` | number ≥ 0 | Measured mix lead (positive = mix starts later than scene audio) |
| `duration` | number ≥ 0 | Scene audio duration; preserved so `validate._read_audio_end` works |
| `source` | object | Provenance of the input files (below) |
| `cast_map` | object | Speaker id → actor id |
| `turns` | array | One entry per spoken turn |
| `words` | array | Whisper words with absolute times and turn assignment |
| `visemes` | array | Rhubarb mouth shapes in scene time |
| `envelope` | object | Per-actor RMS envelope (below) |

## `source`

| Field | Description |
|---|---|
| `wav` | Scene WAV basename. **Audio files are never committed.** |
| `wav_sha256` | SHA-256 of that WAV (reuse `words.json.wav_sha256` only if it matches) |
| `timings` | Path/name of the source `timings.json` |
| `words` | Path/name of the source `words.json` |

## `cast_map`

`{"DRONE": "nine", "ADEPT": "ferrum", "SCUM": "scum", "INQUISITOR": "inquisitor"}` — speaker
ids from youtube-pilot mapped to stage actor ids. Nine = Os Capitis IX (`skull_mk3`); Ferrum =
Adept Ferrum Vox (`adept_v3`). `scum` and `inquisitor` are guest speakers: the cue pipeline
accepts them by default, but rigs for them ship separately. Pass an explicit `cast_map` to
override the whole default (a two-speaker map stays valid).

## `turns[]`

| Field | Description |
|---|---|
| `i` | Turn index (0-based) in scene order |
| `speaker` | Source speaker id (`DRONE` / `ADEPT` / …) |
| `actor` | Actor id via `cast_map` |
| `start_s`, `end_s` | Turn bounds, absolute scene-audio seconds |
| `speech_start_s`, `speech_end_s` | Audible edges, **absolute** scene-audio seconds |
| `text` | Locked spoken text |

## `words[]`

`{t0, t1, w, turn}` — absolute scene times, word string, and the index of the containing turn.

## `visemes[]`

`{actor, t0, t1, shape}` — scene times and a Rhubarb shape from `A`–`H` plus `X` (silence).
Rhubarb is the sync reference; Whisper words drive acting accents only.

## `envelope`

`{"rate": 100, "<actor>": [rms, ...]}` — RMS in 0..1, one sample every 10 ms, rounded to
three decimals. An actor's envelope is `0` outside that actor's own turns. The voice envelope
drives Nine's optic intensity and Ferrum's grille fill in the acting map (later ticket).

## Builder API (`slate_stage.cues`)

Pure Python: stdlib `wave` + `array` + `json` only; no Blender, no subprocess, no numpy.

- `load_timings(path)`, `load_words(path)` — parse source JSON.
- `absolute_turns(timings, cast_map)` — convert turn-relative speech edges to absolute seconds.
- `assign_words(words_data, turns)` — attach each Whisper word to its containing turn.
- `merge_rhubarb(turn, rhubarb_json, slice_offset_s)` — Rhubarb JSON → scene-time visemes.
- `envelope(wav_path, turns, cast_map, rate=100)` — per-actor RMS with silence outside turns.
- `measure_lead(scene_wav, mix_wav, max_lag_s=1.0, rate=100)` — envelope cross-correlation;
  scan ±`max_lag_s`. The mix-vs-scene delay must be cross-checked against the render timeline.
- `build_cues(...)` — assemble all of the above into a v1 dict.
- `validate_cues(dict)` — hand-checked required keys/types; returns a list of error strings.

See [`SCENE_FORMAT.md`](SCENE_FORMAT.md) for the scene file that references a `cues.json`.
