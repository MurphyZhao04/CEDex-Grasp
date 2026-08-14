"""Export exact OHRA source grasps for same-embodiment CEDex certification.

The frozen target manifest points to decoder records, and those records retain
the global OHRA source-cache index.  This script follows that provenance back
to the exact source tensor, verifies object and robot identity, converts the
canonical Shadow Hand action to CEDex q, and writes a simulator-independent
source sub-cohort plus locked raw grasps.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from utils.ohra_initialization import (
    CEDEX_SHADOW_DIM,
    OHRA_ACTION_DIM,
    OHRA_SHADOW_NAME,
    canonical_shadow_to_cedex,
)


CEDEX_ROBOT_NAME = "shadowhand"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def tensor_sha256(value: torch.Tensor) -> str:
    tensor = torch.as_tensor(value, dtype=torch.float32).cpu().contiguous()
    return hashlib.sha256(tensor.numpy().tobytes()).hexdigest()


def load_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as stream:
        value = json.load(stream)
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object in {path}")
    return value


def load_fast_source(
    fast_dir: Path, source_index: int
) -> Tuple[torch.Tensor, str, str, Path]:
    fast_manifest = load_json(fast_dir / "manifest.json")
    objects = json.loads((fast_dir / "objects.json").read_text(encoding="utf-8"))
    robots = json.loads((fast_dir / "robots.json").read_text(encoding="utf-8"))
    matching = [
        shard
        for shard in fast_manifest.get("shards", [])
        if int(shard["start"]) <= source_index < int(shard["end"])
    ]
    if len(matching) != 1:
        raise ValueError(
            f"source index {source_index} maps to {len(matching)} cache shards"
        )
    shard = matching[0]
    shard_path = (fast_dir / shard["file"]).resolve()
    payload = torch.load(shard_path, map_location="cpu", weights_only=False)
    offset = source_index - int(shard["start"])
    action = torch.as_tensor(payload["q"][offset], dtype=torch.float32).clone()
    object_id = int(payload["object_id"][offset])
    robot_id = int(payload["robot_id"][offset])
    if action.shape != (OHRA_ACTION_DIM,) or not torch.isfinite(action).all():
        raise ValueError(f"invalid OHRA source action at global index {source_index}")
    return action, objects[object_id], robots[robot_id], shard_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--bundle", required=True)
    parser.add_argument("--fast_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    args = parser.parse_args()

    manifest_path = Path(args.manifest).resolve()
    bundle_path = Path(args.bundle).resolve()
    fast_dir = Path(args.fast_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    manifest = load_json(manifest_path)
    objects = manifest.get("objects")
    if not isinstance(objects, list) or not objects:
        raise ValueError("target manifest has no non-empty objects list")
    bundle = torch.load(bundle_path, map_location="cpu", weights_only=False)
    records = bundle.get("records")
    if not isinstance(records, list):
        raise ValueError("decoder bundle has no list-valued records")
    by_action_id = {record.get("action_id"): record for record in records}

    source_objects: List[Dict[str, Any]] = []
    raw_grasps: List[Dict[str, Any]] = []
    shard_hashes: Dict[str, str] = {}
    for item in objects:
        action_id = item["ohra_action_id"]
        decoder_record = by_action_id.get(action_id)
        if decoder_record is None:
            raise KeyError(f"decoder action is missing: {action_id}")
        if decoder_record.get("source_robot_name") != OHRA_SHADOW_NAME:
            continue

        source_index = int(decoder_record["source_index"])
        source_action, source_object, source_robot, shard_path = load_fast_source(
            fast_dir, source_index
        )
        if source_object != item["ohra_object_name"]:
            raise ValueError(f"source object mismatch for {item['object_key']}")
        if source_robot != OHRA_SHADOW_NAME:
            raise ValueError(f"source robot mismatch for {item['object_key']}")
        source_q = canonical_shadow_to_cedex(source_action)
        if source_q.shape != (CEDEX_SHADOW_DIM,) or not torch.isfinite(source_q).all():
            raise ValueError(f"invalid converted source q for {item['object_key']}")

        shard_key = str(shard_path)
        shard_hashes.setdefault(shard_key, sha256_file(shard_path))
        source_item = dict(item)
        source_item.update(
            {
                "cohort_object_index": int(item["object_index"]),
                "source_manifest_index": len(source_objects),
                "source_robot_name": OHRA_SHADOW_NAME,
                "cedex_robot_name": CEDEX_ROBOT_NAME,
                "source_index": source_index,
                "source_action_sha256": tensor_sha256(source_action),
                "source_cedex_q_sha256": tensor_sha256(source_q),
                "source_cache_shard": shard_key,
                "source_cache_shard_sha256": shard_hashes[shard_key],
            }
        )
        source_objects.append(source_item)
        raw_grasps.append(
            {
                "q": source_q,
                "object_name": item["result_object_name"],
                "object_key": item["object_key"],
                "ohra_object_name": item["ohra_object_name"],
                "robot_name": CEDEX_ROBOT_NAME,
                "initialization": "raw_ohra_source",
                "source_index": source_index,
                "source_robot_name": OHRA_SHADOW_NAME,
                "source_action_sha256": tensor_sha256(source_action),
                "source_cedex_q_sha256": tensor_sha256(source_q),
                "mesh_sha256": item["mesh_sha256"],
                "decoder_action_id": action_id,
            }
        )
        print(
            "SOURCE_GRASP_EXPORTED",
            f"key={item['object_key']}",
            f"source_index={source_index}",
            f"robot={source_robot}",
        )

    if len(source_objects) < 10:
        raise ValueError(
            f"only {len(source_objects)} supported Shadow source objects; need at least 10"
        )

    source_manifest = {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "description": "Exact OHRA Shadow source sub-cohort for CEDex certification",
        "parent_manifest": str(manifest_path),
        "parent_manifest_sha256": sha256_file(manifest_path),
        "bundle": str(bundle_path),
        "bundle_sha256": sha256_file(bundle_path),
        "fast_cache": str(fast_dir),
        "fast_cache_manifest_sha256": sha256_file(fast_dir / "manifest.json"),
        "source_robot_name": OHRA_SHADOW_NAME,
        "cedex_robot_name": CEDEX_ROBOT_NAME,
        "object_count": len(source_objects),
        "selection_rule": {
            "parent_cohort": "all frozen shared42 objects",
            "source_robot_name": OHRA_SHADOW_NAME,
            "simulator_feedback_used": False,
        },
        "objects": source_objects,
        "source_cache_shards": shard_hashes,
    }
    source_manifest_path = output_dir / "manifest.json"
    raw_path = output_dir / "shadowhand_raw_top1.pt"
    with source_manifest_path.open("w", encoding="utf-8") as stream:
        json.dump(source_manifest, stream, indent=2, sort_keys=True)
    torch.save(raw_grasps, raw_path)

    metadata = {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "command": sys.argv,
        "object_count": len(source_objects),
        "source_manifest": str(source_manifest_path),
        "source_manifest_sha256": sha256_file(source_manifest_path),
        "raw_grasps": str(raw_path),
        "raw_grasps_sha256": sha256_file(raw_path),
        "simulator_used": False,
    }
    metadata_path = output_dir / "export_metadata.json"
    with metadata_path.open("w", encoding="utf-8") as stream:
        json.dump(metadata, stream, indent=2, sort_keys=True)
    print(
        "SOURCE_GRASP_EXPORT_OK",
        f"objects={len(source_objects)}",
        f"manifest={source_manifest_path}",
        f"raw={raw_path}",
    )


if __name__ == "__main__":
    main()
