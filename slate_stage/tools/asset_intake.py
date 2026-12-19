"""Budget-gated 3D asset intake (pure Python, no ``bpy``).

Ladder, cheapest first, chosen explicitly with ``--provider`` (default ``local``):

* ``local``: validate an already generated GLB (e.g. local ComfyUI Hunyuan3D output), cost 0 USD.
* ``fal``:   image-to-3D through the fal.ai queue REST API, key from ``FAL_KEY``.
* ``meshy``: image/text-to-3D through the Meshy REST API, key from ``MESHY_API_KEY``.

Paid providers fail CLOSED: missing key -> exit 2; projected spend over ``ART_CAP_USD`` -> exit 1,
both before any request is dispatched. The cost is appended to the art ledger *before* the
generated file is downloaded or written. Keys are read from the environment only and never
printed. Every intake writes ``<asset>.intake.json`` provenance next to the asset.

Exit codes: 0 ok, 1 refused/failed (cap, ledger, provider, bad asset), 2 usage or missing key.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import mimetypes
import os
import struct
import sys
import time
import urllib.parse
import urllib.request
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from slate_stage import budget
from slate_stage.tools.fsutil import atomic_write_text

PROVIDERS = ("local", "fal", "meshy")
KEY_ENV = {"fal": "FAL_KEY", "meshy": "MESHY_API_KEY"}
DEFAULT_MODEL = {"local": "local-glb", "fal": "tripo3d/h3.1/image-to-3d", "meshy": "meshy-6"}
# Conservative per-job estimates in USD; override with --est-usd after checking current pricing.
EST_USD = {"local": 0.0, "fal": 0.50, "meshy": 1.00}
FAL_QUEUE = "https://queue.fal.run"
MESHY_API = "https://api.meshy.ai/openapi"
CATEGORY = "3d_asset"
# Hosts a provider response may point us at (API calls carry the key; downloads do not).
API_HOSTS = {"fal": ("fal.run", "fal.ai"), "meshy": ("api.meshy.ai",)}
DOWNLOAD_HOSTS = {"fal": ("fal.media", "fal.run", "fal.ai"), "meshy": ("meshy.ai",)}
MAX_DOWNLOAD_BYTES = 256 * 1024 * 1024
POLL_SECONDS = 5.0
POLL_LIMIT = 120


class IntakeError(RuntimeError):
    """A refusal or provider failure; ``code`` is the process exit status."""

    def __init__(self, message: str, code: int = 1):
        super().__init__(message)
        self.code = code


@dataclass
class Transport:
    """Injectable network layer: ``request`` returns decoded JSON, ``download`` raw bytes."""

    request: Callable[[str, str, dict, dict | None], dict]
    download: Callable[[str], bytes]


def check_url(url: Any, hosts: tuple[str, ...]) -> str:
    """Accept only a clean ``https://`` URL on an allowlisted host (exact or subdomain).

    Provider responses are untrusted: a hijacked one must not steer the API key or a download
    to another host, a plaintext/``file:``/``data:`` URL, or a URL with control characters.
    """
    if not isinstance(url, str) or not url or any(c <= " " or c == "\x7f" for c in url):
        raise IntakeError("refusing malformed URL from provider")
    try:
        parts = urllib.parse.urlsplit(url)
        host, port = (parts.hostname or "").lower(), parts.port
    except ValueError as exc:
        raise IntakeError("refusing malformed URL from provider") from exc
    if parts.scheme != "https" or parts.username or parts.password or port not in (None, 443):
        raise IntakeError(f"refusing non-https or credentialed URL (host {host or '?'})")
    if not any(host == h or host.endswith("." + h) for h in hosts):
        raise IntakeError(f"refusing URL on non-allowlisted host {host!r}")
    return url


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):  # never forward the key to a redirect target
        return None


def _urllib_request(method: str, url: str, headers: dict, body: dict | None) -> dict:
    if urllib.parse.urlsplit(url).scheme != "https":
        raise IntakeError("refusing non-https API URL")
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method=method)
    for key, value in {**headers, "Content-Type": "application/json"}.items():
        req.add_header(key, value)
    opener = urllib.request.build_opener(_NoRedirect)
    with opener.open(req, timeout=60) as resp:  # noqa: S310 - https only, no redirects
        return json.loads(resp.read().decode("utf-8"))


def _urllib_download(url: str) -> bytes:
    if urllib.parse.urlsplit(url).scheme != "https":
        raise IntakeError("refusing non-https download URL")
    with urllib.request.urlopen(url, timeout=300) as resp:  # noqa: S310 - no auth header sent
        data = resp.read(MAX_DOWNLOAD_BYTES + 1)
    if len(data) > MAX_DOWNLOAD_BYTES:
        raise IntakeError("download exceeds the size limit")
    return data


def default_transport() -> Transport:
    return Transport(_urllib_request, _urllib_download)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def inspect_glb(data: bytes) -> dict:
    """Header-level GLB facts: vertex count and whether any texture is present."""
    if len(data) < 20 or data[:4] != b"glTF":
        raise IntakeError("asset is not a binary glTF (GLB) file")
    length, kind = struct.unpack_from("<II", data, 12)
    if kind != 0x4E4F534A:  # first chunk must be JSON
        raise IntakeError("GLB first chunk is not JSON")
    try:
        doc = json.loads(data[20 : 20 + length].decode("utf-8"))
        if not isinstance(doc, dict):
            raise ValueError("JSON chunk is not an object")
        accessors = doc.get("accessors", [])
        vertices = 0
        for mesh in doc.get("meshes", []):
            for prim in mesh.get("primitives", []):
                idx = prim.get("attributes", {}).get("POSITION")
                if isinstance(idx, int) and 0 <= idx < len(accessors):
                    vertices += int(accessors[idx].get("count", 0))
        textured = bool(doc.get("textures")) and bool(doc.get("images"))
    except (ValueError, TypeError, AttributeError) as exc:
        raise IntakeError(f"GLB JSON chunk is invalid: {exc}") from exc
    return {"vertex_count": vertices, "untextured": not textured}


def _key(provider: str, env: Mapping[str, str]) -> str:
    name = KEY_ENV[provider]
    value = env.get(name, "")
    if not value.strip():
        raise IntakeError(f"{name} is not set; export it (value is never printed) and retry", 2)
    return value.strip()


def _data_uri(path: Path) -> str:
    mime = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    return f"data:{mime};base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def _poll(fetch: Callable[[], dict], done: Callable[[dict], bool], bad: Callable[[dict], bool],
          sleep: Callable[[float], None]) -> dict:  # fmt: skip
    for _ in range(POLL_LIMIT):
        state = fetch()
        if bad(state):
            raise IntakeError("provider reported the job failed")
        if done(state):
            return state
        sleep(POLL_SECONDS)
    raise IntakeError("provider job timed out")


def _find_url(node: Any) -> str | None:
    """First https URL ending in .glb anywhere in a provider response."""
    if isinstance(node, str):
        return node if node.startswith("https://") and node.split("?")[0].endswith(".glb") else None
    items = node.values() if isinstance(node, dict) else node if isinstance(node, list) else ()
    for item in items:
        found = _find_url(item)
        if found:
            return found
    return None


def _run_fal(args, key: str, tp: Transport, sleep) -> tuple[str, dict]:
    headers = {"Authorization": f"Key {key}"}
    job = tp.request(
        "POST", f"{FAL_QUEUE}/{args.model}", headers, {"image_url": _data_uri(args.image)}
    )
    if not job.get("status_url") or not job.get("response_url"):
        raise IntakeError("fal response lacked status_url/response_url")
    # Response-derived URLs get the key attached: pin them to fal hosts over https.
    status_url = check_url(job["status_url"], API_HOSTS["fal"])
    result_url = check_url(job["response_url"], API_HOSTS["fal"])
    _poll(
        lambda: tp.request("GET", status_url, headers, None),
        lambda s: s.get("status") == "COMPLETED",
        lambda s: s.get("status") in ("FAILED", "ERROR"),
        sleep,
    )
    result = tp.request("GET", result_url, headers, None)
    url = _find_url(result)
    if not url:
        raise IntakeError("fal result contained no GLB URL")
    return url, {"request_id": job.get("request_id")}


def _run_meshy(args, key: str, tp: Transport, sleep) -> tuple[str, dict]:
    headers = {"Authorization": f"Bearer {key}"}
    if args.image:
        path, body = "v1/image-to-3d", {"image_url": _data_uri(args.image), "ai_model": args.model}
    else:
        path = "v2/text-to-3d"
        body = {"mode": "preview", "prompt": args.prompt, "ai_model": args.model}
    job = tp.request("POST", f"{MESHY_API}/{path}", headers, body)
    task_id = job.get("result")
    if not isinstance(task_id, str) or not task_id.replace("-", "").replace("_", "").isalnum():
        raise IntakeError("meshy response lacked a valid task id")  # also keeps it path-safe
    state = _poll(
        lambda: tp.request("GET", f"{MESHY_API}/{path}/{task_id}", headers, None),
        lambda s: s.get("status") == "SUCCEEDED",
        lambda s: s.get("status") in ("FAILED", "CANCELED"),
        sleep,
    )
    url = (state.get("model_urls") or {}).get("glb") or _find_url(state)
    if not url:
        raise IntakeError("meshy result contained no GLB URL")
    return url, {"task_id": task_id}


def plan(args, env: Mapping[str, str]) -> dict:
    """The exact request plan; contains key *presence* only."""
    est = 0.0 if args.provider == "local" else args.est_usd
    out: dict[str, Any] = {
        "provider": args.provider,
        "model": args.model,
        "estimated_usd": est,
        "ledger": str(args.ledger),
        "art_cap_usd": budget.ART_CAP_USD,
        "remaining_usd": budget.usd_remaining(args.ledger),
    }
    if args.provider == "local":
        out["action"] = f"validate {args.asset}"
    else:
        out["key_env"] = KEY_ENV[args.provider]
        out["key_present"] = bool(env.get(KEY_ENV[args.provider], "").strip())
        if args.provider == "fal":
            out["request"] = f"POST {FAL_QUEUE}/{args.model} (image_url=<data-uri>)"
        elif args.image:
            out["request"] = f"POST {MESHY_API}/v1/image-to-3d (ai_model={args.model})"
        else:
            out["request"] = f"POST {MESHY_API}/v2/text-to-3d (ai_model={args.model})"
        out["output"] = str(args.out)
    return out


def _sidecar(asset: Path, args, *, asset_bytes: bytes, usd: float, extra: dict, now) -> Path:
    facts = inspect_glb(asset_bytes)  # never write provenance for a non-GLB
    doc = {
        "provider": args.provider,
        "model": args.model,
        "estimated_usd": 0.0 if args.provider == "local" else args.est_usd,
        "actual_usd": usd,
        "asset": asset.name,
        "sha256": sha256_bytes(asset_bytes),
        "size_bytes": len(asset_bytes),
        "source_image_sha256": sha256_file(args.image) if args.image else None,
        "prompt": args.prompt or None,
        "timestamp": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "license": args.license,
        "notes": args.notes,
        **facts,
        **extra,
    }
    if doc.get("untextured"):
        doc["warning"] = "untextured: geometry only, needs materials before use"
    if args.rig_target:
        doc["rig"] = {"target": args.rig_target, "pose_mode": args.pose_mode}
    path = asset.with_name(asset.name + ".intake.json")
    atomic_write_text(path, json.dumps(doc, indent=2, sort_keys=True) + "\n")
    return path


def run(args, env: Mapping[str, str], tp: Transport, sleep, now: datetime) -> dict:
    if args.provider == "local":
        if not args.asset or not args.asset.is_file():
            raise IntakeError("--asset must point to an existing GLB for provider=local", 2)
        data = args.asset.read_bytes()
        inspect_glb(data)  # refuse a non-GLB before writing any provenance
        side = _sidecar(args.asset, args, asset_bytes=data, usd=0.0, extra={}, now=now)
        return {"asset": str(args.asset), "sidecar": str(side), "usd": 0.0}
    if not args.image and not (args.provider == "meshy" and args.prompt):
        raise IntakeError("--image is required (meshy alone may use --prompt)", 2)
    if args.image and not args.image.is_file():
        raise IntakeError(f"--image {args.image} does not exist", 2)
    key = _key(args.provider, env)  # 1. key present (exit 2)
    try:
        budget.check_art(args.est_usd, path=args.ledger)  # 2. cap, before any request (exit 1)
    except budget.BudgetError as exc:
        raise IntakeError(f"budget refused: {exc}") from exc
    runner = _run_fal if args.provider == "fal" else _run_meshy
    url, extra = runner(args, key, tp, sleep)
    url = check_url(url, DOWNLOAD_HOSTS[args.provider])  # reject before any spend is recorded
    try:  # 3. record spend BEFORE post-processing the output
        row = budget.append_art(
            category=CATEGORY, provider=args.provider, usd=args.est_usd, path=args.ledger,
            note=f"{args.model} {extra.get('request_id') or extra.get('task_id') or ''}".strip(),
            now=now,
        )  # fmt: skip
    except budget.BudgetError as exc:
        raise IntakeError(f"budget refused: {exc}") from exc
    try:
        data = tp.download(url)
        inspect_glb(data)  # refuse HTML/error pages before anything is written
    except IntakeError as exc:
        raise IntakeError(f"{exc}; spend of {args.est_usd} USD was already recorded") from exc
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(data)
    side = _sidecar(args.out, args, asset_bytes=data, usd=row["usd"], extra=extra, now=now)
    return {"asset": str(args.out), "sidecar": str(side), "usd": row["usd"]}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="slate_stage.tools.asset_intake", description=__doc__)
    p.add_argument("--provider", choices=PROVIDERS, default="local")
    p.add_argument("--asset", type=Path, help="existing GLB (provider=local)")
    p.add_argument("--image", type=Path, help="source image for fal/meshy")
    p.add_argument("--prompt", default="", help="text prompt (meshy text-to-3D)")
    p.add_argument("--out", type=Path, default=Path("asset.glb"), help="output GLB (paid)")
    p.add_argument("--model", default=None)
    p.add_argument("--est-usd", type=float, default=None, help="override the cost estimate")
    p.add_argument("--ledger", type=Path, default=budget.LEDGER)
    p.add_argument("--license", default="unspecified")
    p.add_argument("--notes", default="")
    p.add_argument("--rig-target", default="", help="e.g. blender_rigify_basic_human")
    p.add_argument("--pose-mode", default="", help="e.g. t-pose")
    p.add_argument("--dry-run", action="store_true", help="print the plan; no network or ledger")
    return p


def main(
    argv: list[str] | None = None,
    *,
    env: Mapping[str, str] | None = None,
    transport: Transport | None = None,
    sleep: Callable[[float], None] = time.sleep,
    now: datetime | None = None,
) -> int:
    try:
        args = build_parser().parse_args(argv)
    except SystemExit:
        return 2
    env = os.environ if env is None else env
    args.model = args.model or DEFAULT_MODEL[args.provider]
    args.est_usd = EST_USD[args.provider] if args.est_usd is None else args.est_usd
    try:
        if args.est_usd < 0 or args.est_usd != args.est_usd:
            raise IntakeError("--est-usd must be >= 0", 2)
        if args.dry_run:
            doc = plan(args, env)
            try:
                budget.check_art(doc["estimated_usd"], path=args.ledger)
            except budget.BudgetError as exc:
                print(json.dumps({**doc, "dry_run": True, "within_cap": False}, indent=2))
                raise IntakeError(f"budget would refuse: {exc}") from exc
            print(json.dumps({**doc, "dry_run": True, "within_cap": True}, indent=2))
            return 0
        result = run(args, env, transport or default_transport(), sleep, now or datetime.now(UTC))
        print(json.dumps(result, indent=2))
        return 0
    except IntakeError as exc:
        print(f"asset_intake: {exc}", file=sys.stderr)
        return exc.code
    except budget.BudgetError as exc:
        print(f"asset_intake: budget: {exc}", file=sys.stderr)
        return 1
    except OSError as exc:
        print(f"asset_intake: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
