"""Run simulator-free CEDex refinement from exact OHRA source grasps."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from utils.ohra_initialization import CEDEX_SHADOW_DIM, expand_initial_particles
from utils_model.AdamGrasp import AdamGrasp


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_pt_by_key(path: Path) -> Dict[str, Dict[str, Any]]:
    grasps = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(grasps, list):
        raise ValueError(f"expected list in {path}")
    by_key: Dict[str, Dict[str, Any]] = {}
    for grasp in grasps:
        key = grasp.get("object_key")
        q = torch.as_tensor(grasp.get("q"))
        if not isinstance(key, str) or key in by_key:
            raise ValueError(f"invalid or duplicate object key in {path}: {key!r}")
        if q.shape != (CEDEX_SHADOW_DIM,) or not torch.isfinite(q).all():
            raise ValueError(f"invalid Shadow q for {key} in {path}")
        by_key[key] = grasp
    return by_key


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--contact_map_file", required=True)
    parser.add_argument("--initial_grasps", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--num_particles", type=int, default=64)
    parser.add_argument("--save_top_k", type=int, default=16)
    parser.add_argument("--learning_rate", type=float, default=1e-2)
    parser.add_argument("--max_iter", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--object_key",
        action="append",
        help="Optional explicit source-manifest subset; may be repeated.",
    )
    args = parser.parse_args()
    if args.num_particles <= 0:
        raise ValueError("num_particles must be positive")
    if not 0 < args.save_top_k <= args.num_particles:
        raise ValueError("save_top_k must be in [1, num_particles]")
    if args.max_iter < 50:
        raise ValueError("max_iter must retain CEDex's final 50-iteration phase")

    set_seed(args.seed)
    device = torch.device("cuda")
    manifest_path = Path(args.manifest).resolve()
    contact_path = Path(args.contact_map_file).resolve()
    initial_path = Path(args.initial_grasps).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    with manifest_path.open("r", encoding="utf-8") as stream:
        manifest = json.load(stream)
    objects = manifest.get("objects")
    if not isinstance(objects, list) or not objects:
        raise ValueError("source manifest has no non-empty objects list")
    if manifest.get("cedex_robot_name") != "shadowhand":
        raise ValueError("source manifest is not a Shadow Hand cohort")
    requested_keys = args.object_key or []
    if len(set(requested_keys)) != len(requested_keys):
        raise ValueError("--object_key values must be unique")
    if requested_keys:
        available = {item["object_key"] for item in objects}
        missing = sorted(set(requested_keys) - available)
        if missing:
            raise KeyError(f"requested object keys are not in the manifest: {missing}")
        requested_set = set(requested_keys)
        objects = [item for item in objects if item["object_key"] in requested_set]
    contacts = torch.load(contact_path, map_location="cpu", weights_only=False)
    if not isinstance(contacts, list):
        raise ValueError("contact map file must contain a list")
    contact_by_key = {sample.get("obj_name"): sample for sample in contacts}
    if len(contact_by_key) != len(contacts):
        raise ValueError("contact map object keys are not unique")
    initial_by_key = load_pt_by_key(initial_path)
    expected_keys = {item["object_key"] for item in objects}
    if not expected_keys.issubset(initial_by_key):
        raise ValueError("initial grasps are missing requested source-manifest keys")

    model = AdamGrasp(
        robot_name="shadowhand",
        num_particles=args.num_particles,
        init_rand_scale=0.5,
        max_iter=args.max_iter,
        steps_per_iter=1,
        learning_rate=args.learning_rate,
        device=str(device),
    )
    lower = model.opt_model.q_joint_lower[0].detach().cpu()
    upper = model.opt_model.q_joint_upper[0].detach().cpu()
    if lower.numel() != CEDEX_SHADOW_DIM - 9:
        raise ValueError(f"unexpected Shadow joint count: {lower.numel()}")

    all_grasps: List[Dict[str, Any]] = []
    locked_top1: List[Dict[str, Any]] = []
    object_results: List[Dict[str, Any]] = []
    for item in objects:
        key = item["object_key"]
        try:
            sample = contact_by_key.get(key)
            if sample is None:
                raise KeyError(f"contact map is missing {key}")
            for field in (
                "ohra_object_name",
                "ohra_action_id",
                "result_object_name",
                "mesh_sha256",
            ):
                if sample.get(field) != item.get(field):
                    raise ValueError(f"contact/manifest {field} mismatch for {key}")

            initial_q = torch.as_tensor(
                initial_by_key[key]["q"], dtype=torch.float32
            )
            joints = initial_q[9:]
            violation = torch.relu(joints - upper) + torch.relu(lower - joints)
            initial_violation = float(violation.max())
            if initial_violation > 1e-5:
                print(
                    "SOURCE_INITIAL_LIMIT_VIOLATION",
                    f"key={key}",
                    f"max_rad={initial_violation:.8g}",
                    "handling=unchanged_initial_q_plus_CEDex_joint_limit_energy",
                )
            particles, particle_source_index = expand_initial_particles(
                initial_q,
                args.num_particles,
                expected_dim=CEDEX_SHADOW_DIM,
            )
            contact_map_goal = torch.cat(
                [sample["obj_verts"], sample["obj_vn"], sample["obj_cmap"]], dim=1
            ).to(device)
            contact_partition = sample["obj_partition"].to(device)
            final_q, final_energy = model.run_adam(
                contact_map_goal=contact_map_goal,
                contact_part=contact_partition,
                running_name=f"source_shadow_{key}",
                initial_q=particles.to(device),
            )
            if not torch.isfinite(final_q).all() or not torch.isfinite(final_energy).all():
                raise ValueError("optimizer produced non-finite q or energy")
            sorted_indices = torch.argsort(final_energy)[: args.save_top_k]
            object_grasps: List[Dict[str, Any]] = []
            for rank, particle_tensor in enumerate(sorted_indices):
                particle_index = int(particle_tensor)
                grasp = {
                    "q": final_q[particle_index].detach().cpu(),
                    "object_name": item["result_object_name"],
                    "object_key": key,
                    "ohra_object_name": item["ohra_object_name"],
                    "robot_name": "shadowhand",
                    "analytic_energy": float(final_energy[particle_index]),
                    "analytic_rank": rank,
                    "particle_index": particle_index,
                    "initialization": "ohra_source",
                    "initial_source_index": int(
                        particle_source_index[particle_index]
                    ),
                    "source_index": int(item["source_index"]),
                    "source_action_sha256": item["source_action_sha256"],
                    "source_cedex_q_sha256": item["source_cedex_q_sha256"],
                    "initial_joint_limit_violation_max_rad": initial_violation,
                    "mesh_sha256": item["mesh_sha256"],
                }
                object_grasps.append(grasp)
            all_grasps.extend(object_grasps)
            locked_top1.append(object_grasps[0])
            object_results.append(
                {
                    "object_key": key,
                    "status": "ok",
                    "top1_energy": object_grasps[0]["analytic_energy"],
                    "initial_joint_limit_violation_max_rad": initial_violation,
                    "saved_count": len(object_grasps),
                }
            )
            print(
                "SOURCE_CEDEX_OBJECT_OK",
                f"key={key}",
                f"top1_energy={object_grasps[0]['analytic_energy']:.8g}",
            )
        except Exception as error:
            object_results.append(
                {
                    "object_key": key,
                    "status": "error",
                    "error_type": type(error).__name__,
                    "error": str(error),
                    "traceback": traceback.format_exc(),
                }
            )
            print(
                "SOURCE_CEDEX_OBJECT_ERROR",
                f"key={key}",
                f"error={type(error).__name__}: {error}",
                file=sys.stderr,
            )

    all_path = output_dir / "shadowhand.pt"
    top1_path = output_dir / "shadowhand_top1.pt"
    torch.save(all_grasps, all_path)
    torch.save(locked_top1, top1_path)
    error_count = sum(row["status"] != "ok" for row in object_results)
    metadata = {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "command": sys.argv,
        "robot_name": "shadowhand",
        "seed": args.seed,
        "num_particles": args.num_particles,
        "save_top_k": args.save_top_k,
        "learning_rate": args.learning_rate,
        "max_iter": args.max_iter,
        "requested_object_keys": requested_keys or None,
        "manifest": str(manifest_path),
        "manifest_sha256": sha256_file(manifest_path),
        "contact_map_file": str(contact_path),
        "contact_map_sha256": sha256_file(contact_path),
        "initial_grasps": str(initial_path),
        "initial_grasps_sha256": sha256_file(initial_path),
        "selection_rule": "ascending final CEDex analytic energy",
        "particle_note": (
            "All particles are deterministic copies of one source q and CEDex has no "
            "cross-particle energy term; num_particles=1 is therefore the exact "
            "single-start source refinement used for these qualitative demos."
        ),
        "simulator_used_for_optimization_or_ranking": False,
        "expected_object_count": len(objects),
        "successful_optimization_count": len(objects) - error_count,
        "optimization_error_count": error_count,
        "object_results": object_results,
        "all_grasps": str(all_path),
        "all_grasps_sha256": sha256_file(all_path),
        "locked_top1": str(top1_path),
        "locked_top1_sha256": sha256_file(top1_path),
    }
    metadata_path = output_dir / "run_metadata.json"
    with metadata_path.open("w", encoding="utf-8") as stream:
        json.dump(metadata, stream, indent=2, sort_keys=True)
    print(
        "SOURCE_CEDEX_OPTIMIZATION_DONE",
        f"expected={len(objects)}",
        f"optimized={len(objects) - error_count}",
        f"errors={error_count}",
        f"top1={len(locked_top1)}",
        f"output={top1_path}",
    )
    if error_count:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
