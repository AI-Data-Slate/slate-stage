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

## License

MIT. See [LICENSE](LICENSE). Cast and world: AI Data Slate (original IP).
