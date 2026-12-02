"""Print the runtime facts a standalone probe needs, without touching the server.

The probe scripts used to hardcode a URL and a credential header. This script makes the runtime
contract explicit: point it at a config and it reports the target, auth style, and which data-plane
hooks the backend provides.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from vdbsmith.backends import resolve_backend


def main() -> int:
    parser = argparse.ArgumentParser(description="Backend runtime probe")
    parser.add_argument("--vdb", default=None)
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    document = json.loads(Path(args.config).read_text(encoding="utf-8-sig"))
    name = args.vdb or document.get("vdb")
    if not name:
        parser.error("--vdb or config.vdb is required")
    runtime = resolve_backend(str(name))
    if runtime is None:
        parser.error(f"unknown backend {name!r}")
    config = runtime.parse_config(document)
    context = runtime.probe_context(config)
    payload = {
        "vdb": runtime.name,
        "target": context.base_url,
        "auth_style": runtime.auth_style,
        "auth_header_names": sorted(context.headers),
        "config_type": runtime.config_type.__name__ if runtime.config_type else None,
        "preparer": bool(runtime.preparer),
        "profiler": bool(runtime.profiler),
        "scene": bool(runtime.scene_runner),
        "schema_matrix": bool(runtime.schema_matrix),
        "state_backend": bool(runtime.state_backend),
        "schema_variants": list(runtime.schema_variants),
    }
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
