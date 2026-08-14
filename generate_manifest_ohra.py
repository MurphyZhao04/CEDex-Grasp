"""Run unchanged CEDex optimization over a frozen multi-object manifest.

The only method difference is initialization: official CEDex random particles
or a deterministic tiling of the selected OHRA decoder q_initial.  Ranking is
by final analytic CEDex energy and this module never imports a simulator.
"""

import argparse
import hashlib
import json
import os
import random
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

from utils.ohra_initialization import (
    canonical_allegro_to_cedex,
    expand_initial_particles,
    inactive_joint_magnitude,
    load_ohra_actions,
)
from utils_model.AdamGrasp import AdamGrasp


def sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--contact_map_file", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--initialization", choices=["ohra", "random"], required=True)
    parser.add_argument("--ohra_bundle")
    parser.add_argument("--num_particles", default=64, type=int)
    parser.add_argument("--save_top_k", default=16, type=int)
    parser.add_argument("--learning_rate", default=1e-2, type=float)
    parser.add_argument("--max_iter", default=200, type=int)
    parser.add_argument("--seed", default=0, type=int)
    return parser


def validate_args(args: argparse.Namespace) -> None:
    if args.num_particles <= 0:
        raise ValueError("num_particles must be positive")
    if args.save_top_k <= 0 or args.save_top_k > args.num_particles:
        raise ValueError("save_top_k must be in [1, num_particles]")
    if args.max_iter < 50:
        raise ValueError("max_iter must be at least 50 for CEDex's final phase")
    if args.initialization == "ohra" and not args.ohra_bundle:
        raise ValueError("--ohra_bundle is required for OHRA initialization")


def main() -> None:
    args = get_parser().parse_args()
    validate_args(args)
    set_seed(args.seed)
    device = torch.device("cuda")

    manifest_path = os.path.abspath(args.manifest)
    contact_path = os.path.abspath(args.contact_map_file)
    with open(manifest_path, "r", encoding="utf-8") as stream:
        manifest = json.load(stream)
    objects = manifest.get("objects")
    contacts = torch.load(contact_path, map_location="cpu", weights_only=False)
    if not isinstance(objects, list) or not objects:
        raise ValueError("manifest has no non-empty objects list")
    if not isinstance(contacts, list) or len(contacts) != len(objects):
        raise ValueError("contact map must have exactly one entry per manifest object")

    contact_by_key = {sample.get("obj_name"): sample for sample in contacts}
    if len(contact_by_key) != len(contacts):
        raise ValueError("contact map object keys are not unique")

    action_by_key: Dict[str, torch.Tensor] = {}
    provenance_by_key: Dict[str, Dict[str, object]] = {}
    bundle_provenance: Dict[str, object] = {}
    inactive_joint_max_abs: Dict[str, float] = {}
    bundle_hash = None
    if args.initialization == "ohra":
        action_ids = [item["ohra_action_id"] for item in objects]
        actions, provenance, bundle_provenance = load_ohra_actions(
            args.ohra_bundle, action_ids
        )
        converted = canonical_allegro_to_cedex(actions)
        inactive = inactive_joint_magnitude(actions)
        for item, q, source, inactive_value in zip(
            objects, converted, provenance, inactive
        ):
            key = item["object_key"]
            if source["object_name"] != item["ohra_object_name"]:
                raise ValueError(f"OHRA provenance object mismatch for {key}")
            if source["action_id"] != item["ohra_action_id"]:
                raise ValueError(f"OHRA provenance action mismatch for {key}")
            action_by_key[key] = q
            provenance_by_key[key] = source
            inactive_joint_max_abs[key] = float(inactive_value)
        bundle_hash = sha256_file(args.ohra_bundle)

    model = AdamGrasp(
        robot_name="allegro",
        num_particles=args.num_particles,
        init_rand_scale=0.5,
        max_iter=args.max_iter,
        steps_per_iter=1,
        learning_rate=args.learning_rate,
        device=str(device),
    )

    if args.initialization == "ohra":
        lower = model.opt_model.q_joint_lower[0].cpu()
        upper = model.opt_model.q_joint_upper[0].cpu()
        for key, q in action_by_key.items():
            joints = q[9:].cpu()
            violation = torch.relu(joints - upper) + torch.relu(lower - joints)
            if float(violation.max()) > 1e-6:
                raise ValueError(f"converted OHRA q violates Allegro limits for {key}")

    all_grasps: List[Dict[str, object]] = []
    locked_top1: List[Dict[str, object]] = []
    object_results: List[Dict[str, object]] = []

    for expected_index, item in enumerate(objects):
        key = item["object_key"]
        try:
            if item.get("object_index") != expected_index:
                raise ValueError("manifest indices are not contiguous and ordered")
            sample = contact_by_key[key]
            for field in (
                "ohra_object_name",
                "ohra_action_id",
                "result_object_name",
                "mesh_sha256",
            ):
                if sample.get(field) != item.get(field):
                    raise ValueError(f"contact/manifest {field} mismatch for {key}")

            contact_map_goal = torch.cat(
                [sample["obj_verts"], sample["obj_vn"], sample["obj_cmap"]], dim=1
            ).to(device)
            contact_partition = sample["obj_partition"].to(device)
            if args.initialization == "ohra":
                initial_q, particle_source_index = expand_initial_particles(
                    action_by_key[key], args.num_particles
                )
                initial_q = initial_q.to(device)
            else:
                initial_q = None
                particle_source_index = None

            final_q, final_energy = model.run_adam(
                contact_map_goal=contact_map_goal,
                contact_part=contact_partition,
                running_name=f"manifest_{args.initialization}_{key}",
                initial_q=initial_q,
            )
            if final_q.shape[0] != args.num_particles:
                raise ValueError(f"unexpected final q shape {tuple(final_q.shape)}")
            if not torch.isfinite(final_q).all() or not torch.isfinite(final_energy).all():
                raise ValueError("optimizer produced non-finite q or energy")
            sorted_indices = torch.argsort(final_energy)[: args.save_top_k]

            object_grasps = []
            for rank, particle_tensor in enumerate(sorted_indices):
                particle_index = int(particle_tensor)
                source_index = (
                    None
                    if particle_source_index is None
                    else int(particle_source_index[particle_index])
                )
                grasp = {
                    "q": final_q[particle_index].detach().cpu(),
                    "object_name": item["result_object_name"],
                    "object_key": key,
                    "ohra_object_name": item["ohra_object_name"],
                    "robot_name": "allegro",
                    "analytic_energy": float(final_energy[particle_index]),
                    "analytic_rank": rank,
                    "particle_index": particle_index,
                    "initialization": args.initialization,
                    "initial_source_index": source_index,
                    "initial_action": provenance_by_key.get(key),
                    "mesh_sha256": item["mesh_sha256"],
                }
                object_grasps.append(grasp)
            all_grasps.extend(object_grasps)
            locked_top1.append(object_grasps[0])
            object_results.append(
                {
                    "object_index": expected_index,
                    "object_key": key,
                    "status": "ok",
                    "top1_energy": object_grasps[0]["analytic_energy"],
                    "saved_count": len(object_grasps),
                }
            )
            print(
                "CEDEX_OBJECT_OK",
                f"initialization={args.initialization}",
                f"index={expected_index}",
                f"key={key}",
                f"top1_energy={object_grasps[0]['analytic_energy']:.8g}",
            )
        except Exception as error:
            object_results.append(
                {
                    "object_index": expected_index,
                    "object_key": key,
                    "status": "error",
                    "error_type": type(error).__name__,
                    "error": str(error),
                    "traceback": traceback.format_exc(),
                }
            )
            print(
                "CEDEX_OBJECT_ERROR",
                f"initialization={args.initialization}",
                f"index={expected_index}",
                f"key={key}",
                f"error={type(error).__name__}: {error}",
                file=sys.stderr,
            )

    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    all_path = output_dir / "allegro.pt"
    top1_path = output_dir / "allegro_top1.pt"
    torch.save(all_grasps, all_path)
    torch.save(locked_top1, top1_path)
    error_count = sum(result["status"] != "ok" for result in object_results)
    metadata = {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "command": sys.argv,
        "initialization": args.initialization,
        "seed": args.seed,
        "num_particles": args.num_particles,
        "save_top_k": args.save_top_k,
        "learning_rate": args.learning_rate,
        "max_iter": args.max_iter,
        "manifest_path": manifest_path,
        "manifest_sha256": sha256_file(manifest_path),
        "contact_map_file": contact_path,
        "contact_map_sha256": sha256_file(contact_path),
        "ohra_bundle": os.path.abspath(args.ohra_bundle) if args.ohra_bundle else None,
        "ohra_bundle_sha256": bundle_hash,
        "bundle_provenance": bundle_provenance,
        "inactive_joint_max_abs": inactive_joint_max_abs,
        "selection_rule": "ascending final CEDex analytic energy; no simulator query",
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
        "CEDEX_MANIFEST_OPTIMIZATION_DONE",
        f"initialization={args.initialization}",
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
