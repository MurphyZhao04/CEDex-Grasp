"""Independent evaluator-frame FK witness for converted CEDex Shadow q.

OHRA's canonical URDF is an embodiment-agnostic encoding geometry, so its link
centres are not expected to coincide with the original robot mesh.  The useful
independent FK check is instead that the converted q places the original OHRA
Shadow model and CEDex's actual extended evaluation model at identical world
poses.  Canonical conversion and signed-joint round trips are covered by unit
tests in ``tests/test_ohra_initialization.py``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Tuple

import pytorch_kinematics as pk
import torch

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from utils.ohra_initialization import (
    SHADOW_EVALUATOR_ROOT_Z_RAD,
    canonical_shadow_to_cedex,
)
from utils.rotation import q_rot6d_to_q_euler, rot6d_to_matrix


LINK_PAIRS = {
    "palm": "palm",
    "thtip": "thtip",
    "fftip": "fftip",
    "mftip": "mftip",
    "rftip": "rftip",
    "lftip": "lftip",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_fast_source(fast_dir: Path, source_index: int) -> Tuple[torch.Tensor, str, str]:
    manifest = json.loads((fast_dir / "manifest.json").read_text(encoding="utf-8"))
    objects = json.loads((fast_dir / "objects.json").read_text(encoding="utf-8"))
    robots = json.loads((fast_dir / "robots.json").read_text(encoding="utf-8"))
    matching = [
        shard
        for shard in manifest["shards"]
        if int(shard["start"]) <= source_index < int(shard["end"])
    ]
    if len(matching) != 1:
        raise ValueError(f"source index {source_index} maps to {len(matching)} shards")
    shard = matching[0]
    payload = torch.load(
        fast_dir / shard["file"], map_location="cpu", weights_only=False
    )
    offset = source_index - int(shard["start"])
    return (
        torch.as_tensor(payload["q"][offset], dtype=torch.float32),
        objects[int(payload["object_id"][offset])],
        robots[int(payload["robot_id"][offset])],
    )


def base_transform(q: torch.Tensor) -> torch.Tensor:
    transform = torch.eye(4, dtype=q.dtype)
    transform[:3, :3] = rot6d_to_matrix(q[None, 3:9])[0]
    transform[:3, 3] = q[:3]
    return transform


def original_base_from_evaluator_q(q: torch.Tensor) -> torch.Tensor:
    """Restore the base used with OHRA's original fixed-root Shadow URDF."""

    evaluator = base_transform(q)
    angle = q.new_tensor(SHADOW_EVALUATOR_ROOT_Z_RAD)
    cosine, sine = torch.cos(angle), torch.sin(angle)
    zero, one = torch.zeros_like(angle), torch.ones_like(angle)
    root_rotation = torch.stack(
        (
            torch.stack((cosine, -sine, zero)),
            torch.stack((sine, cosine, zero)),
            torch.stack((zero, zero, one)),
        )
    )
    evaluator[:3, :3] = evaluator[:3, :3] @ root_rotation.T
    return evaluator


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source_manifest", required=True)
    parser.add_argument("--fast_dir", required=True)
    parser.add_argument("--ohra_root", required=True)
    parser.add_argument("--cedex_root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--max_position_error", type=float, default=2e-5)
    args = parser.parse_args()

    source_manifest_path = Path(args.source_manifest).resolve()
    fast_dir = Path(args.fast_dir).resolve()
    ohra_root = Path(args.ohra_root).resolve()
    cedex_root = Path(args.cedex_root).resolve()
    output_path = Path(args.output).resolve()
    source_manifest = json.loads(source_manifest_path.read_text(encoding="utf-8"))

    original_urdf = (
        ohra_root / "assets/robot_urdf/shadow_hand/shadow_hand_right.urdf"
    )
    evaluation_urdf = (
        cedex_root / "data/urdf/shadowhand/shadow_hand_right_extended.urdf"
    )
    original_chain = pk.build_chain_from_urdf(original_urdf.read_bytes()).to(
        dtype=torch.float32
    )
    evaluation_chain = pk.build_chain_from_urdf(evaluation_urdf.read_bytes()).to(
        dtype=torch.float32
    )

    rows = []
    global_max = 0.0
    for item in source_manifest["objects"]:
        action, object_name, robot_name = load_fast_source(
            fast_dir, int(item["source_index"])
        )
        if object_name != item["ohra_object_name"] or robot_name != "shadow_hand_right":
            raise ValueError(f"source provenance mismatch for {item['object_key']}")
        cedex_q = canonical_shadow_to_cedex(action)
        original_status = original_chain.forward_kinematics(cedex_q[9:])
        original_base = original_base_from_evaluator_q(cedex_q)
        evaluation_q = q_rot6d_to_q_euler(cedex_q)
        evaluation_status = evaluation_chain.forward_kinematics(evaluation_q)

        link_errors: Dict[str, float] = {}
        for original_link, evaluation_link in LINK_PAIRS.items():
            original_world = (
                original_base @ original_status[original_link].get_matrix()[0].cpu()
            )
            evaluation_world = evaluation_status[evaluation_link].get_matrix()[0].cpu()
            error = float(
                torch.linalg.vector_norm(
                    original_world[:3, 3] - evaluation_world[:3, 3]
                )
            )
            link_errors[f"{original_link}->{evaluation_link}"] = error
            global_max = max(global_max, error)
        rows.append(
            {
                "object_key": item["object_key"],
                "source_index": int(item["source_index"]),
                "link_position_errors_m": link_errors,
                "max_position_error_m": max(link_errors.values()),
            }
        )

    report: Dict[str, Any] = {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "description": "Independent OHRA-original vs CEDex-evaluator Shadow FK witness",
        "source_manifest": str(source_manifest_path),
        "source_manifest_sha256": sha256_file(source_manifest_path),
        "original_urdf": str(original_urdf),
        "original_urdf_sha256": sha256_file(original_urdf),
        "evaluation_urdf": str(evaluation_urdf),
        "evaluation_urdf_sha256": sha256_file(evaluation_urdf),
        "link_pairs": LINK_PAIRS,
        "object_count": len(rows),
        "max_position_error_m": global_max,
        "threshold_m": args.max_position_error,
        "passed": global_max <= args.max_position_error,
        "objects": rows,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(
        "SHADOW_FK_WITNESS",
        f"objects={len(rows)}",
        f"max_error_m={global_max:.9g}",
        f"threshold_m={args.max_position_error:.9g}",
        f"passed={int(report['passed'])}",
        f"output={output_path}",
    )
    if not report["passed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
