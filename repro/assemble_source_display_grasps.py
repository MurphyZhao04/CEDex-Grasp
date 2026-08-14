"""Assemble the source poses used by independently certified demo renders.

This is deliberately a *qualitative-display* policy: preserve the exact OHRA
source whenever it already passes the locked CEDex static test, otherwise use
the single simulator-free CEDex analytic refinement.  Static-evaluation labels
are used only to decide which source pose is shown; they are never used by the
optimizer or reported as a benchmark success rate.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import torch


SHADOW_DIM = 33


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_grasps(path: Path) -> Dict[str, Dict[str, Any]]:
    value = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(value, list):
        raise ValueError(f"expected list in {path}")
    by_key: Dict[str, Dict[str, Any]] = {}
    for item in value:
        key = item.get("object_key")
        q = torch.as_tensor(item.get("q"))
        if not isinstance(key, str) or key in by_key:
            raise ValueError(f"invalid or duplicate key in {path}: {key!r}")
        if q.shape != (SHADOW_DIM,) or not torch.isfinite(q).all():
            raise ValueError(f"invalid Shadow q for {key} in {path}")
        if item.get("robot_name") != "shadowhand":
            raise ValueError(f"wrong robot for {key}: {item.get('robot_name')!r}")
        by_key[key] = item
    return by_key


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--raw_grasps", required=True)
    parser.add_argument("--refined_grasps", required=True)
    parser.add_argument("--raw_evaluation_summary", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--metadata", required=True)
    args = parser.parse_args()

    manifest_path = Path(args.manifest).resolve()
    raw_path = Path(args.raw_grasps).resolve()
    refined_path = Path(args.refined_grasps).resolve()
    summary_path = Path(args.raw_evaluation_summary).resolve()
    with manifest_path.open("r", encoding="utf-8") as stream:
        manifest = json.load(stream)
    with summary_path.open("r", encoding="utf-8") as stream:
        summary = json.load(stream)
    objects = manifest.get("objects")
    if not isinstance(objects, list) or not objects:
        raise ValueError("source manifest has no non-empty objects list")
    if not summary.get("claim_ready"):
        raise ValueError("raw source evaluation summary is not claim-ready")
    if summary.get("manifest_sha256") != sha256_file(manifest_path):
        raise ValueError("raw source evaluation manifest hash mismatch")

    raw_by_key = load_grasps(raw_path)
    refined_by_key = load_grasps(refined_path)
    raw_success_by_key: Dict[str, bool] = {}
    for row in summary.get("per_object", []):
        key = row.get("object_key")
        success = row.get("success", {})
        if not isinstance(key, str) or "raw_source" not in success:
            raise ValueError("malformed raw source evaluation summary")
        raw_success_by_key[key] = bool(success["raw_source"])

    expected_keys = [item["object_key"] for item in objects]
    if set(raw_by_key) != set(expected_keys):
        raise ValueError("raw grasp keys do not exactly match the source manifest")
    if set(raw_success_by_key) != set(expected_keys):
        raise ValueError("raw evaluation keys do not exactly match the source manifest")

    display: List[Dict[str, Any]] = []
    selections: List[Dict[str, Any]] = []
    unused_refined = set(refined_by_key)
    for key in expected_keys:
        raw_success = raw_success_by_key[key]
        if raw_success:
            selected = dict(raw_by_key[key])
            selected.update(
                {
                    "source_refined": False,
                    "display_selection": "exact_raw_source_already_passes",
                    "raw_source_success": True,
                }
            )
        elif key in refined_by_key:
            selected = dict(refined_by_key[key])
            selected.update(
                {
                    "source_refined": True,
                    "display_selection": "cedex_refinement_after_raw_source_failure",
                    "raw_source_success": False,
                }
            )
            unused_refined.remove(key)
        else:
            # Keep manifest coverage complete.  Such a record cannot pass the
            # renderer's source gate and therefore cannot appear in a demo.
            selected = dict(raw_by_key[key])
            selected.update(
                {
                    "source_refined": False,
                    "display_selection": "raw_failure_without_refined_candidate",
                    "raw_source_success": False,
                }
            )
        display.append(selected)
        selections.append(
            {
                "object_key": key,
                "raw_source_success": raw_success,
                "source_refined": bool(selected["source_refined"]),
                "display_selection": selected["display_selection"],
            }
        )
    if unused_refined:
        raise ValueError(f"refined grasps are outside the failure set: {sorted(unused_refined)}")

    output = Path(args.output).resolve()
    metadata = Path(args.metadata).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    metadata.parent.mkdir(parents=True, exist_ok=True)
    torch.save(display, output)
    report = {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "purpose": "qualitative source-pose display only",
        "selection_rule": (
            "exact raw OHRA source if raw_source PASS; otherwise one locked "
            "simulator-free CEDex analytic refinement when available"
        ),
        "static_evaluation_label_used_for_display_selection": True,
        "simulator_used_for_optimization_or_analytic_ranking": False,
        "not_a_quantitative_benchmark_result": True,
        "inputs": {
            "manifest": {"path": str(manifest_path), "sha256": sha256_file(manifest_path)},
            "raw_grasps": {"path": str(raw_path), "sha256": sha256_file(raw_path)},
            "refined_grasps": {
                "path": str(refined_path),
                "sha256": sha256_file(refined_path),
            },
            "raw_evaluation_summary": {
                "path": str(summary_path),
                "sha256": sha256_file(summary_path),
            },
        },
        "output": str(output),
        "output_sha256": sha256_file(output),
        "object_count": len(display),
        "raw_pass_count": sum(row["raw_source_success"] for row in selections),
        "refined_count": sum(row["source_refined"] for row in selections),
        "selections": selections,
    }
    metadata.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(
        "SOURCE_DISPLAY_GRASPS_ASSEMBLED",
        f"objects={len(display)}",
        f"raw_pass={report['raw_pass_count']}",
        f"refined={report['refined_count']}",
        f"output={output}",
    )


if __name__ == "__main__":
    main()
