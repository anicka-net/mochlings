#!/usr/bin/env python3
"""Generate Phase 2 development assets through OpenRouter image models (stdlib only).

Reads an asset spec (JSON list of {out, ref, prompt}), sends each prompt verbatim with its
reference image, saves the PNG, and appends a provenance record (same schema and prompt
guard as scripts/concept_gen.py). Skips outputs that already exist.

Key: $OPENROUTER_API_KEY or ~/.openrouter_api_key.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
from pathlib import Path
import sys
import urllib.error
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parent))
from concept_gen import build_record, check_prompt  # noqa: E402

URL = "https://openrouter.ai/api/v1/chat/completions"
STATUS = "development-placeholder; licensing unrecorded (see docs/licensing_third_party.md)"


def _key() -> str:
    k = os.environ.get("OPENROUTER_API_KEY") or Path("~/.openrouter_api_key").expanduser().read_text()
    return k.strip()


def _data_url(path: Path) -> str:
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode()


def generate(model: str, prompt: str, ref: Path | None) -> tuple[bytes, dict]:
    content: list[dict] = [{"type": "text", "text": prompt}]
    if ref is not None:
        content.append({"type": "image_url", "image_url": {"url": _data_url(ref)}})
    body = {"model": model, "modalities": ["image", "text"], "messages": [{"role": "user", "content": content}]}
    req = urllib.request.Request(
        URL,
        data=json.dumps(body).encode(),
        headers={"Authorization": f"Bearer {_key()}", "Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=300) as r:
        resp = json.load(r)
    images = resp["choices"][0]["message"].get("images") or []
    if not images:
        raise RuntimeError(f"no image in response: {json.dumps(resp)[:400]}")
    url = images[0]["image_url"]["url"]
    return base64.b64decode(url.split(",", 1)[1]), {"id": resp.get("id"), "model": resp.get("model"), "usage": resp.get("usage")}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--spec", required=True, type=Path)
    ap.add_argument("--refs-dir", required=True, type=Path, help="directory containing the spec's ref images")
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--model", default="google/gemini-3.1-flash-image")
    ap.add_argument("--only", nargs="*", help="limit to these output names")
    a = ap.parse_args(argv)

    spec = json.loads(a.spec.read_text())
    a.out_dir.mkdir(parents=True, exist_ok=True)
    prov = a.out_dir / "provenance.jsonl"
    failures = 0
    for item in spec:
        out = a.out_dir / item["out"]
        if (a.only and item["out"] not in a.only) or out.exists():
            continue
        bad = check_prompt(item["prompt"])
        if bad:
            print(f"REFUSED {item['out']}: forbidden term {bad!r}")
            failures += 1
            continue
        ref = a.refs_dir / item["ref"] if item.get("ref") else None
        try:
            png, meta = generate(a.model, item["prompt"], ref)
        except (urllib.error.HTTPError, urllib.error.URLError, RuntimeError, KeyError) as e:
            detail = e.read().decode()[:300] if isinstance(e, urllib.error.HTTPError) else str(e)
            print(f"FAIL {item['out']}: {detail}")
            failures += 1
            continue
        out.write_bytes(png)
        refs = [{"file": str(ref), "sha256": hashlib.sha256(ref.read_bytes()).hexdigest(), "role": "style reference"}] if ref else []
        rec = build_record(
            str(out), png, f"OpenRouter {meta.get('model') or a.model}", a.model, str(a.spec),
            hashlib.sha256(item["prompt"].encode()).hexdigest(), item["prompt"], refs,
            seed_note=f"openrouter generation id {meta.get('id')}; usage {meta.get('usage')}; status: {STATUS}",
        )
        with prov.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"OK {item['out']} ({len(png)} bytes)")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
