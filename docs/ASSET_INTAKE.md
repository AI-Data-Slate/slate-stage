# 3D asset intake

`python -m slate_stage.tools.asset_intake` brings a 3D asset into the stage with a provenance
sidecar, cheapest option first. Spend is gated by `slate_stage.budget` (`ART_CAP_USD`, 30 USD,
ledger `budget/ledger.jsonl`).

## Ladder

1. **local ($0, default).** Generate with local tooling (for example a local ComfyUI Hunyuan3D
   workflow), then register the GLB:

   ```sh
   python -m slate_stage.tools.asset_intake --asset path/to/prop_cutout.glb --license "own work"
   ```

   Refuses (exit 1) anything that is not a valid GLB. Otherwise writes `prop_cutout.glb.intake.json` with SHA-256, size, vertex count and `untextured: true`
   plus a warning when the GLB has no texture. Nothing is written to the ledger.
2. **fal** (metered): `--provider fal --image src.png --out assets/prop.glb`. Default model
   `tripo3d/h3.1/image-to-3d`; override with `--model` (for example `fal-ai/trellis`).
3. **meshy** (metered): `--provider meshy --image src.png` or `--prompt "..."` for text-to-3D.
   `--rig-target blender_rigify_basic_human --pose-mode t-pose` only records rigging intent in the
   sidecar; no rigging request is sent.

## Cost table (estimates)

| Provider | Default estimate per job | Notes |
| --- | --- | --- |
| local | 0.00 USD | no ledger row |
| fal | 0.50 USD | check current model pricing; pass `--est-usd` to override |
| meshy | 1.00 USD | check current plan pricing; pass `--est-usd` to override |

The estimate is what the cap check and the ledger row use (`category=3d_asset`). It is a
conservative planning number, not an invoice.

## Safety behavior

- `--dry-run` prints the request plan, estimated USD, remaining cap and whether the key variable
  is set (never its value). No network, no ledger write. Exit 1 if the job would exceed the cap.
- Paid providers: missing key -> exit 2; projected spend over the cap -> exit 1. Both happen
  before any request is sent.
- The ledger row is appended after the provider reports success and before the GLB is downloaded
  or written. A failed job records nothing. If the download then turns out not to be a valid GLB,
  nothing is written (no asset, no sidecar), the run exits 1, and the spend stays recorded.
- Provider-supplied URLs are untrusted: status/result URLs must be `https://` on the provider's own
  API hosts and download URLs on its CDN hosts (no credentials, no extra ports, no control
  characters); the API key is never sent elsewhere and is not forwarded on redirects. Downloads
  are size-capped.
- Every written asset (local or paid) must parse as a GLB; a non-GLB or a malformed JSON chunk
  exits 1 and no provenance is written.
- Exit codes: 0 ok, 1 refused or failed, 2 usage or missing key.

## Keys

Keys come only from the environment: `FAL_KEY`, `MESHY_API_KEY`. Provision them through your own
secret manager and inject them at run time; never commit them or a `.env` file, and never commit
generated `.glb`/`.png`/`.obj` binaries.
