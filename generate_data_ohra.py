"""Run the CEDex optimizer with explicit OHRA decoder warm starts.

The CEDex contact, SPF, ERF, SRF losses and 150+50 iteration schedule are
unchanged.  Candidate ranking uses only CEDex's final analytic energy; this
script never imports or queries a simulator.
"""

import argparse
import hashlib
import json
import os
import random
import sys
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


def get_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--contact_map_file", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument(
        "--initialization", choices=["ohra", "random"], default="ohra"
    )
    parser.add_argument("--ohra_bundle")
    parser.add_argument("--action_id", action="append", default=[])
    parser.add_argument("--expected_object_name")
    parser.add_argument(
        "--result_object_name",
        default="ohra+021_bleach_cleanser",
        help="Evaluator-facing name; must contain exactly one '+' separator.",
    )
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
        raise ValueError("max_iter must be at least 50 for the CEDex 50-step final phase")
    if args.result_object_name.count("+") != 1:
        raise ValueError("result_object_name must contain exactly one '+' separator")
    if args.initialization == "ohra":
        if not args.ohra_bundle or not args.action_id or not args.expected_object_name:
            raise ValueError(
                "OHRA initialization requires --ohra_bundle, --action_id, "
                "and --expected_object_name"
            )


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_initialization(args: argparse.Namespace, device: torch.device) -> Dict[str, object]:
    if args.initialization == "random":
        return {
            "particles": None,
            "particle_source_index": None,
            "action_provenance": [],
            "bundle_provenance": {},
            "inactive_joint_max_abs": [],
            "converted_q": None,
        }

    actions, action_provenance, bundle_provenance = load_ohra_actions(
        args.ohra_bundle,
        args.action_id,
        expected_object_name=args.expected_object_name,
    )
    converted = canonical_allegro_to_cedex(actions)
    particles, particle_source_index = expand_initial_particles(
        converted, args.num_particles
    )
    return {
        "particles": particles.to(device),
        "particle_source_index": particle_source_index.cpu(),
        "action_provenance": action_provenance,
        "bundle_provenance": bundle_provenance,
        "inactive_joint_max_abs": inactive_joint_magnitude(actions).tolist(),
        "converted_q": converted.cpu(),
    }


def main() -> None:
    args = get_parser().parse_args()
    validate_args(args)
    set_seed(args.seed)

    device = torch.device("cuda")
    contact_dataset = torch.load(
        args.contact_map_file, map_location="cpu", weights_only=False
    )
    if not isinstance(contact_dataset, list) or not contact_dataset:
        raise ValueError("contact_map_file must contain a non-empty list")

    initialization = build_initialization(args, device)
    model = AdamGrasp(
        robot_name="allegro",
        num_particles=args.num_particles,
        init_rand_scale=0.5,
        max_iter=args.max_iter,
        steps_per_iter=1,
        learning_rate=args.learning_rate,
        device=str(device),
    )

    if initialization["particles"] is not None:
        lower = model.opt_model.q_joint_lower[0].cpu()
        upper = model.opt_model.q_joint_upper[0].cpu()
        converted_joints = initialization["converted_q"][:, 9:]
        violation = torch.relu(converted_joints - upper) + torch.relu(
            lower - converted_joints
        )
        max_joint_violation = float(violation.max())
        if max_joint_violation > 1e-6:
            raise ValueError(
                f"converted OHRA q violates CEDex Allegro limits by {max_joint_violation} rad"
            )
    else:
        max_joint_violation = None

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    all_grasps: List[Dict[str, object]] = []
    locked_top1: List[Dict[str, object]] = []

    for sample_index, sample in enumerate(contact_dataset):
        contact_map_goal = torch.cat(
            [sample["obj_verts"], sample["obj_vn"], sample["obj_cmap"]], dim=1
        ).to(device)
        contact_partition = sample["obj_partition"].to(device)
        running_name = f"ohra_{sample['obj_name']}_{sample_index}"

        final_q, final_energy = model.run_adam(
            contact_map_goal=contact_map_goal,
            contact_part=contact_partition,
            running_name=running_name,
            initial_q=initialization["particles"],
        )
        sorted_indices = torch.argsort(final_energy)[: args.save_top_k]

        sample_grasps: List[Dict[str, object]] = []
        for rank, particle_index_tensor in enumerate(sorted_indices):
            particle_index = int(particle_index_tensor)
            if initialization["particle_source_index"] is None:
                source_index = None
                source_action = None
            else:
                source_index = int(
                    initialization["particle_source_index"][particle_index]
                )
                source_action = initialization["action_provenance"][source_index]

            grasp = {
                "q": final_q[particle_index].detach().cpu(),
                "object_name": args.result_object_name,
                "robot_name": "allegro",
                "analytic_energy": float(final_energy[particle_index]),
                "analytic_rank": rank,
                "particle_index": particle_index,
                "initialization": args.initialization,
                "initial_source_index": source_index,
                "initial_action": source_action,
                "contact_sample_index": sample_index,
                "contact_obj_name": sample["obj_name"],
            }
            sample_grasps.append(grasp)

        all_grasps.extend(sample_grasps)
        locked_top1.append(sample_grasps[0])

    all_path = output_dir / "allegro.pt"
    top1_path = output_dir / "allegro_top1.pt"
    torch.save(all_grasps, all_path)
    torch.save(locked_top1, top1_path)

    run_metadata = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "command": sys.argv,
        "initialization": args.initialization,
        "seed": args.seed,
        "num_particles": args.num_particles,
        "save_top_k": args.save_top_k,
        "learning_rate": args.learning_rate,
        "max_iter": args.max_iter,
        "contact_map_file": os.path.abspath(args.contact_map_file),
        "contact_map_sha256": sha256_file(args.contact_map_file),
        "ohra_bundle": os.path.abspath(args.ohra_bundle)
        if args.ohra_bundle
        else None,
        "ohra_bundle_sha256": sha256_file(args.ohra_bundle)
        if args.ohra_bundle
        else None,
        "action_ids": args.action_id,
        "action_provenance": initialization["action_provenance"],
        "bundle_provenance": initialization["bundle_provenance"],
        "inactive_joint_max_abs": initialization["inactive_joint_max_abs"],
        "max_joint_limit_violation": max_joint_violation,
        "selection_rule": "ascending final CEDex analytic energy; no simulator query",
        "all_grasps": str(all_path),
        "locked_top1": str(top1_path),
    }
    with open(output_dir / "run_metadata.json", "w", encoding="utf-8") as stream:
        json.dump(run_metadata, stream, indent=2)

    print(
        "CEDEX_OPTIMIZATION_OK",
        f"initialization={args.initialization}",
        f"contact_samples={len(contact_dataset)}",
        f"saved={len(all_grasps)}",
        f"top1={len(locked_top1)}",
        f"output={all_path}",
    )


if __name__ == "__main__":
    main()
