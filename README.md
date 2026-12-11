# Slate Stage

A scriptable Blender stage for the **AI Data Slate** cast. A scene file (cast, blocking, poses, emotion,
camera, effects, audio cues) renders headlessly into finished shots with jaw/lip sync, so episodes,
Shorts and skits are produced from data instead of hand-built compositing. Assets are authored to export
cleanly to Godot 4 for a later game.

**Status:** planning / kickoff. No runnable code yet — see [PLAN.md](PLAN.md) for the architecture,
quality floor, compute plan and epics.

## Pipeline (target)

```
locked script -> TTS stems + timings (youtube-pilot)
              -> Rhubarb + Whisper cues (cues.json)
scene.yaml  -> blender -b -P director.py -> contact sheet (QA) -> shot.mp4 -> youtube-pilot assemble
```

## Data formats

- [Scene format (`scene.yaml`)](docs/SCENE_FORMAT.md)
- [Cues format (`cues.json` v1)](docs/CUES_FORMAT.md) — turns, words, visemes and voice envelopes
  produced from youtube-pilot voice inputs by the pure-Python `slate_stage.cues` builders.

## License

MIT. See [LICENSE](LICENSE). Cast and world: AI Data Slate (original IP).
