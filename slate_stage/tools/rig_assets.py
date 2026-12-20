"""Stage hash-verified rig art into a gitignored directory for render hosts.

    python -m slate_stage.tools.rig_assets stage \\
        [--source ~/lab/youtube-pilot] [--watch-kit <scroll-v7>/kit7] [--dest cache/rig_art]
    python -m slate_stage.tools.rig_assets verify ...

With no ``--manifest``, every committed ``assets/rigs/*/manifest.yaml`` is
processed. ``stage`` copies each listed file into ``<dest>/<rig_ref>/`` only
after ALL hashes/sizes verify; ``verify`` only checks and never writes.
Exit status 1 on any mismatch or missing file.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from collections.abc import Sequence
from pathlib import Path

from slate_stage.rigs.manifest import (
    RigManifest,
    file_root,
    load_manifest,
    resolve_source_root,
    verify,
)
from slate_stage.rigs.paths import RIGS_ROOT, manifest_path, rig_refs

DEFAULT_SOURCE = Path.home() / "lab" / "youtube-pilot"
# The private scroll-v7 kit (``root: watch_kit`` files). A default for the dev box only: pass
# ``--watch-kit`` (or SLATE_WATCH_KIT) on any other host; a missing kit fails closed at verify.
DEFAULT_WATCH_KIT = Path(
    os.environ.get(
        "SLATE_WATCH_KIT",
        str(Path.home() / "lab/artifacts/slate-stage/ep16/chapel-link-r49/scroll-v7/kit7"),
    )
)
DEFAULT_DEST = RIGS_ROOT.parent.parent / "cache" / "rig_art"


def _manifests(explicit: Path | None) -> list[tuple[Path, RigManifest]]:
    if explicit is not None:
        manifest = load_manifest(explicit)
        return [(explicit, manifest)]
    found: list[tuple[Path, RigManifest]] = []
    for rig_ref in rig_refs():
        path = manifest_path(rig_ref)
        if path.is_file():
            found.append((path, load_manifest(path)))
    return found


def run(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage hash-verified rig art")
    parser.add_argument("command", choices=("stage", "verify"))
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--dest", type=Path, default=DEFAULT_DEST)
    parser.add_argument(
        "--watch-kit",
        type=Path,
        default=DEFAULT_WATCH_KIT,
        help="scroll-v7 kit7 directory holding station.json and watch/ (env SLATE_WATCH_KIT)",
    )
    args = parser.parse_args(argv)
    roots = {"watch_kit": args.watch_kit}

    manifests = _manifests(args.manifest)
    if not manifests:
        print(f"No rig manifests found under {RIGS_ROOT}", file=sys.stderr)
        return 1

    errors: list[str] = []
    for manifest_path_value, manifest in manifests:
        root = resolve_source_root(manifest, args.source, manifest_path_value.parent)
        for error in verify(manifest, root, roots):
            errors.append(f"{manifest.rig_ref}: {error}")

    if errors:
        for error in errors:
            print(error, file=sys.stderr)
        return 1

    for manifest_path_value, manifest in manifests:
        root = resolve_source_root(manifest, args.source, manifest_path_value.parent)
        print(f"OK {manifest.rig_ref}: {len(manifest.files)} source file(s) verified")
        if args.command == "stage":
            dest_dir = args.dest / manifest.rig_ref
            dest_dir.mkdir(parents=True, exist_ok=True)
            for source in manifest.files:
                target = dest_dir / Path(source.path).name
                shutil.copy2(file_root(source, root, roots) / source.path, target)
                print(f"  staged {target}")
    return 0


def main() -> None:
    sys.exit(run())


if __name__ == "__main__":
    main()
