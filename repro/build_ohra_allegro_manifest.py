"""Freeze the shared OHRA/CEDex Allegro evaluation cohort.

The selection rule is deliberately independent of all simulator outputs:
strict-valid ``cross/pose`` decoder records targeting Allegro are grouped by
object and the lexicographically smallest action id is retained per object.
"""

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

import torch


ROBOT_NAME = "allegro_hand_right"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def action_sha256(action: Any) -> str:
    value = torch.as_tensor(action, dtype=torch.float32).reshape(-1)
    if value.numel() != 31 or not torch.isfinite(value).all():
        raise ValueError(f"expected one finite 31D OHRA action, got {tuple(value.shape)}")
    return hashlib.sha256(value.contiguous().numpy().tobytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle", required=True)
    parser.add_argument("--asset_root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--max_objects",
        type=int,
        help="Optional deterministic prefix for smoke tests; omit for the frozen cohort.",
    )
    args = parser.parse_args()

    bundle_path = Path(args.bundle).resolve()
    asset_root = Path(args.asset_root).resolve()
    bundle = torch.load(bundle_path, map_location="cpu", weights_only=False)
    records = bundle.get("records")
    if not isinstance(records, list):
        raise ValueError("bundle has no list-valued records field")

    eligible = []
    for record in records:
        if record.get("mode") != "cross" or record.get("metric") != "pose":
            continue
        if record.get("target_robot_name") != ROBOT_NAME:
            continue
        if record.get("eval_robot_name") != ROBOT_NAME:
            continue
        if not record.get("validity", {}).get("strict_valid", False):
            continue
        eligible.append(record)

    grouped: Dict[str, list] = {}
    for record in eligible:
        object_name = record.get("object_name")
        action_id = record.get("action_id")
        if not isinstance(object_name, str) or not isinstance(action_id, str):
            raise ValueError("eligible record is missing string object_name/action_id")
        grouped.setdefault(object_name, []).append(record)

    selected = []
    for object_name in sorted(grouped):
        candidates = sorted(grouped[object_name], key=lambda item: item["action_id"])
        selected.append((object_name, candidates[0], len(candidates)))
    if args.max_objects is not None:
        if args.max_objects <= 0:
            raise ValueError("max_objects must be positive")
        selected = selected[: args.max_objects]

    objects = []
    for object_index, (object_name, record, candidate_count) in enumerate(selected):
        asset_name = object_name.split("+", 1)[-1]
        mesh_path = (asset_root / asset_name / "coacd" / "decomposed.obj").resolve()
        if not mesh_path.is_file():
            raise FileNotFoundError(f"missing exact OHRA mesh for {object_name}: {mesh_path}")
        object_key = f"obj_{object_index:04d}"
        objects.append(
            {
                "object_index": object_index,
                "object_key": object_key,
                "ohra_object_name": object_name,
                "ohra_action_id": record["action_id"],
                "eligible_action_count": candidate_count,
                "initial_action_sha256": action_sha256(record["action"]),
                "mesh_path": str(mesh_path),
                "mesh_sha256": sha256_file(mesh_path),
                "result_object_name": f"ohra+{object_key}",
            }
        )

    if not objects:
        raise ValueError("frozen selection produced no objects")

    manifest = {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "bundle_path": str(bundle_path),
        "bundle_sha256": sha256_file(bundle_path),
        "asset_root": str(asset_root),
        "selection_rule": {
            "mode": "cross",
            "metric": "pose",
            "target_robot_name": ROBOT_NAME,
            "eval_robot_name": ROBOT_NAME,
            "strict_valid": True,
            "duplicate_resolution": "lexicographically smallest action_id",
            "simulator_feedback_used": False,
        },
        "eligible_record_count": len(eligible),
        "distinct_eligible_object_count": len(grouped),
        "max_objects": args.max_objects,
        "object_count": len(objects),
        "objects": objects,
        "bundle_provenance": {
            key: bundle.get(key)
            for key in (
                "protocol",
                "manifest_sha256",
                "checkpoint_path",
                "checkpoint_sha256",
                "cache_context_sha256",
            )
        },
    }

    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as stream:
        json.dump(manifest, stream, indent=2, sort_keys=True)
    print(
        "OHRA_MANIFEST_OK",
        f"eligible_records={len(eligible)}",
        f"distinct_objects={len(grouped)}",
        f"frozen_objects={len(objects)}",
        f"sha256={sha256_file(output)}",
        f"output={output}",
    )


if __name__ == "__main__":
    main()
