# Set format

A *set* is the 2.5D painted backdrop a scene is shot against. `Setup.set_ref`
names it; the director builds it once, for the setup active at `--start`.

## Manifest: `assets/sets/<set_ref>/manifest.yaml`

```yaml
set_ref: reliquary_v1
plate:
  path: assets/stage/plates_v2/reliquary_cogitator.png   # relative to ~/lab/youtube-pilot
  sha256: 85db1797...            # the plate is never committed; only its hash
  width: 2752
  height: 1536
layers: [wall, housing, candles, foreground]             # back to front
```

`wall` must come first: it is the whole plate, opaque. Every other layer is
masked by `masks.json`.

## Masks: `assets/sets/<set_ref>/masks.json`

```json
{"layers": [{"name": "housing", "feather_px": 3, "points": [[0.10, 0.06], ...]}]}
```

Points are **plate fractions 0-1** (x from the left, y from the top), not
pixels. A layer may have several polygons (`candles` has one per bank); they are
unioned and each is feathered by its own `feather_px` (Gaussian, sigma =
`feather_px / 2`).

## Staging

```
uv run python -m slate_stage.tools.set_assets stage    # hash-verify, copy, cut
uv run python -m slate_stage.tools.set_assets verify   # plate hash + layer checks
uv run python -m slate_stage.tools.set_assets sheet    # out/set_layers_sheet.png
```

`stage` verifies the plate's sha256 against the manifest, copies it to
`cache/set_art/<set_ref>/plate.png` and cuts RGBA layers to
`cache/set_art/<set_ref>/layers/<name>.png` with Pillow, so Blender never needs
PIL. `cache/` is gitignored. `verify` checks alpha coverage bounds
(`COVERAGE_BOUNDS`) and alpha probe rectangles (`OPAQUE_PROBES`,
`EMPTY_PROBES`) in `slate_stage/sets/manifest.py`. `sheet` lays the three masked
layers side by side on magenta for a visual check.

## Registry and hooks: `blender/sets/registry.py`

`build_set(scene_model, setup, repo_root, profile, opts)` returns the set root
object or `None`. `None` (today's behaviour, world untouched) is returned for a
missing setup, an unknown `set_ref` (only `reliquary_v1` is registered) or staged
art that is not there; the last case prints one `[sets] no set built: ...` line.
CI has no staged art, so it always takes this path.

When the set is built, the builder (`blender/sets/reliquary.py: build(ctx)`)
creates the layer cards and sets the world background strength to 0 so the frame
equals the painting and lights only add. Then the hooks run in order, each only
if its module exists (`sets.<name>`, imported lazily):

| hook | runs for | module |
|---|---|---|
| `atmosphere` | every profile | `blender/sets/atmosphere.py` |
| `crt_glass` | every profile | `blender/sets/crt_glass.py` |
| `post` | `show` and `hero` | `blender/sets/post.py` |

Each hook exposes `build(ctx)`. `ctx` keys: `scene`, `setup`, `repo_root`,
`art_root`, `profile`, `opts` (`lights` defaults to 12), `frame_count`, `fps`,
`start_s`, `root`.

`SLATE_SET_HOOKS` is read each time `build_set` is called. Unset or empty: every hook
runs as above. `off`: the builder runs, no hook runs (`post` included) and one line
`[sets] hooks off (SLATE_SET_HOOKS=off)` is printed; this renders the bare diorama.
Any other value raises `ValueError` before the builder runs. A scene without a set is
not affected. `tools/render_scene.py --bare-set` sets `SLATE_SET_HOOKS=off` for the
Blender child; it is a usage error (exit 2) together with `--timing`, so a bare render
never writes a `bench/results` file. Without the flag the launcher leaves the variable alone.

## `--hide-cast`

`director.py --hide-cast` sets `hide_render` on every actor root, its
`children_recursive` and its `Actor_<id>_label` placeholder text, so a frame can
be compared with the bare plate (`slate_stage.qa.plate_parity`).

## Plate parity

```
uv run python -m slate_stage.qa.plate_parity --frame out/cog_wide/preview0001.png \
    --camera cog_wide --json
```

Compares a rendered frame with the plate cropped by the camera's aired box
(480x270, luma SSIM). Pass: SSIM >= 0.85 and mean luma ratio 0.90..1.10. Exit
0 pass, 1 fail, 2 usage or unreadable input. `--mask-glass` blanks the glass
rect on both sides.

## CRT glass and post (SS-SET1 ticket 5)

**Glass still.** `assets/sets/reliquary_v1/glass/pict-display.png` (770x584) with
`spec.json` (the glass spec and the PNG's sha256) is exported once by the dev
script `tools/glass_export.py`, run with youtube-pilot's own interpreter because
`cogitator.py` needs numpy:

```
~/lab/youtube-pilot/.venv/bin/python tools/glass_export.py \
    --source ~/lab/youtube-pilot --out assets/sets/reliquary_v1/glass
```

Nothing in `slate_stage/`, `blender/` or the tests imports it; the tests read
only the committed PNG. Hook `crt_glass` puts an emissive plane with that texture
on `glass_rect_world()` (a missing still logs one line and builds nothing).

**Post.** Hook `post` (`show` and `hero` only) builds a compositor node group
(Blender 5.x: `bpy.data.node_groups.new(.., "CompositorNodeTree")` assigned to
`scene.compositing_node_group`, one `Image` output socket): `Render Layers ->
Glare (Bloom, Threshold 0.8; 1.6 on reliquary_mechanicus_v1) -> Mix Multiply (vignette image) -> Mix Add (grain
image) -> Group Output`. Numbers come from `slate_stage/sets/look_math.py`:
`vignette_gain(r) = cos(pi/5 * min(r, 1)) ** 4`, `bloom_threshold(set_ref) = 0.8` (1.6 on `reliquary_mechanicus_v1`),
`grain_strength() = 13/255`. The compositor adds grain to scene-linear values and
the Standard view transform amplifies it on this dark set, so the amplitude
actually added is `grain_linear_amplitude() = grain_strength() * 0.25`.

**IX on the small cameras.** On `reliquary_mechanicus_v1`, `cog_wide` and `cog_feed` show IX only
20-30 px wide on a phone, so the chapel pass grades him there (`chapel_math.NINE_GRADES`,
`blender/sets/nine_grade.py`), by tone rather than hue: the warm ivory of `cog_close` / `cog_gap`
(warm key, mostly painted hue, a blue rim as the only cool edge), brighter, with dark sockets, a red
optic, dim parchment and claws, a faintly lit candle crown, no specular sheen, and a soft dark shade
card behind him that stops at the CRT glass.
The camera is recognised by its lens and shift; `cog_close`, `cog_gap` and all other sets keep the
plain host lights. Cast marks and framing are not involved.

**Gates.**

```
uv run python -m slate_stage.qa.glass --frame out/cog_feed/preview0001.png --camera cog_feed --json
uv run python -m slate_stage.qa.post_delta --on out/post_check/on.png --off out/post_check/off.png --json
```

`qa.glass`: inside the projected glass rect (inset 5 %), mean luma >= 40 and mean
G >= 1.2x mean R and mean B; `skipped` (exit 0) when under 10 % of the glass is in
frame. `qa.post_delta`: with post, the corner-to-centre luma ratio is lower by
>= 0.03 and the mean absolute luma difference is within [0.3, 20.0]. Both exit
0 pass, 1 fail, 2 usage. `blender/post_check.py` renders one `show` frame twice
(compositing on, then off) to `<out>/on.png` and `<out>/off.png` at 960x540.

## Atmosphere: `blender/sets/atmosphere.py`

The hook registry imports `sets.atmosphere` and calls `build(ctx)` after the
diorama exists. Numbers live in `slate_stage/sets/atmosphere_math.py` (stdlib +
Pillow, no numpy).

- `set_assets stage` also writes `flames.json` (`{"size": [1920, 1080], "flames":
  [[x, y], ...]}`, wide-frame px) with `find_flames`: pixels with R > 0.93,
  G > 0.74, R - B > 0.18, 6x6 blocks above 25 %, 8-connected groups of at most 40
  blocks. Without the file the hook finds the flames on the plate; without art it
  skips the candles and still adds the embers.
- One warm point light per `cluster` (at most 12), 0.15 m in front of the
  `candles` card, energy keyed on every rendered frame (no drivers):
  `flicker(i, t, depth) = 1 + depth * sum(a_k sin(2 pi f_k t + phi_k))`, three
  components per light at 0.7-1.7, 1.7-3.2 and 3.2-4.8 Hz (never above 5.2 Hz).
  The lights are linked to the `housing` and `wall` cards only: lighting the
  `candles` card, which sits in front of them, paints a hard seam against the
  unlit `foreground`. Each flame also gets a soft emissive card.
- Scene `fx[]`: `candle_flicker` sets depth `min(0.12, 0.06 * intensity)` inside
  its `[t_start, t_end)`; outside every span the candles are steady. `smoke`
  scales the incense density; with no `smoke` entry no volume is created. The
  `preview` profile has no volumetrics, so the haze shows under `show` and `hero`.
- Incense volume density is thinned inside the pyramid from the station through
  the glass rect (`glass_pyramid`, world-space slopes), and the noise rises at
  `smoke_speed_mps(37.5)` = 0.1350 m/s. 44 ember quads follow `ember_tracks`.

## Flicker gate

```
uv run python -m slate_stage.qa.flicker --frames-dir out/cog_wide --camera cog_wide --json
```

Mean luma of a 160 px box around the heaviest flame cluster per frame. Pass:
peak-to-peak / mean in 0.002..0.25 and the strongest non-DC bin of the detrended
series at most 5.2 Hz. `skipped` (exit 0) when the box is outside the frame or
there are no flames. Exit 0 pass or skipped, 1 fail, 2 usage or unreadable input.
