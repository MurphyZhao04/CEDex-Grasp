"""Export the frozen raw OHRA q_initial cohort in CEDex evaluator format."""

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from utils.ohra_initialization import canonical_allegro_to_cedex, load_ohra_actions


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--bundle", required=True)
    parser.add_argument("--output_dir", required=True)
    args = parser.parse_args()

    manifest_path = Path(args.manifest).resolve()
    bundle_path = Path(args.bundle).resolve()
    with manifest_path.open("r", encoding="utf-8") as stream:
        manifest = json.load(stream)
    objects = manifest.get("objects")
    if not isinstance(objects, list) or not objects:
        raise ValueError("manifest has no non-empty objects list")

    action_ids = [item["ohra_action_id"] for item in objects]
    actions, provenance, bundle_provenance = load_ohra_actions(bundle_path, action_ids)
    converted = canonical_allegro_to_cedex(actions)
    grasps = []
    for expected_index, (item, q, source) in enumerate(zip(objects, converted, provenance)):
        if item["object_index"] != expected_index:
            raise ValueError("manifest indices are not contiguous and ordered")
        if source["action_id"] != item["ohra_action_id"]:
            raise ValueError(f"action provenance mismatch for {item['object_key']}")
        if source["object_name"] != item["ohra_object_name"]:
            raise ValueError(f"object provenance mismatch for {item['object_key']}")
        grasps.append(
            {
                "q": q.cpu(),
                "object_name": item["result_object_name"],
                "object_key": item["object_key"],
                "ohra_object_name": item["ohra_object_name"],
                "robot_name": "allegro",
                "initialization": "raw_ohra_decoder",
                "initial_action": source,
                "mesh_sha256": item["mesh_sha256"],
            }
        )

    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / "allegro_top1.pt"
    torch.save(grasps, output)
    metadata = {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "manifest_path": str(manifest_path),
        "manifest_sha256": sha256_file(manifest_path),
        "bundle_path": str(bundle_path),
        "bundle_sha256": sha256_file(bundle_path),
        "bundle_provenance": bundle_provenance,
        "object_count": len(grasps),
        "output": str(output),
        "output_sha256": sha256_file(output),
        "selection_rule": "frozen manifest action id; no optimizer or simulator query",
    }
    with (output_dir / "run_metadata.json").open("w", encoding="utf-8") as stream:
        json.dump(metadata, stream, indent=2, sort_keys=True)
    print(
        "RAW_OHRA_MANIFEST_EXPORT_OK",
        f"objects={len(grasps)}",
        f"sha256={sha256_file(output)}",
        f"output={output}",
    )


if __name__ == "__main__":
    main()
