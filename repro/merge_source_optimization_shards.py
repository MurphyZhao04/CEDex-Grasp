"""Merge independently optimized Shadow source shards with strict provenance."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import torch

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from utils.ohra_initialization import CEDEX_SHADOW_DIM


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", action="append", required=True)
    parser.add_argument("--expected_key", action="append", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--metadata", required=True)
    args = parser.parse_args()
    if len(set(args.expected_key)) != len(args.expected_key):
        raise ValueError("expected keys must be unique")

    by_key: Dict[str, Dict[str, Any]] = {}
    inputs: List[Dict[str, str]] = []
    for value in args.input:
        path = Path(value).resolve()
        grasps = torch.load(path, map_location="cpu", weights_only=False)
        if not isinstance(grasps, list):
            raise ValueError(f"expected list in {path}")
        inputs.append({"path": str(path), "sha256": sha256_file(path)})
        for grasp in grasps:
            key = grasp.get("object_key")
            q = torch.as_tensor(grasp.get("q"))
            if not isinstance(key, str) or key in by_key:
                raise ValueError(f"invalid or duplicate optimized key: {key!r}")
            if q.shape != (CEDEX_SHADOW_DIM,) or not torch.isfinite(q).all():
                raise ValueError(f"invalid optimized Shadow q for {key}")
            if grasp.get("robot_name") != "shadowhand":
                raise ValueError(f"wrong robot for {key}: {grasp.get('robot_name')!r}")
            by_key[key] = grasp

    if set(by_key) != set(args.expected_key):
        raise ValueError(
            f"optimized keys {sorted(by_key)} != expected {sorted(args.expected_key)}"
        )
    ordered = [by_key[key] for key in args.expected_key]
    output = Path(args.output).resolve()
    metadata = Path(args.metadata).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ordered, output)
    report = {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "selection_rule": "one locked analytic-energy top1 from each explicit shard",
        "simulator_used": False,
        "expected_keys": args.expected_key,
        "inputs": inputs,
        "output": str(output),
        "output_sha256": sha256_file(output),
    }
    metadata.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(
        "SOURCE_OPTIMIZATION_SHARDS_MERGED",
        f"objects={len(ordered)}",
        f"output={output}",
        f"sha256={report['output_sha256']}",
    )


if __name__ == "__main__":
    main()
