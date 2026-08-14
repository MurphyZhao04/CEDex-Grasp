"""Audit CEDex experiment tensors before any simulator invocation."""

import argparse
import collections
import json
from pathlib import Path

import torch


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("experiment_dir", nargs="+")
    parser.add_argument("--contact_samples", type=int, required=True)
    args = parser.parse_args()

    for directory_string in args.experiment_dir:
        directory = Path(directory_string)
        grasps = torch.load(
            directory / "allegro.pt", map_location="cpu", weights_only=False
        )
        top1 = torch.load(
            directory / "allegro_top1.pt", map_location="cpu", weights_only=False
        )
        metadata = json.loads((directory / "run_metadata.json").read_text())

        q = torch.stack([grasp["q"] for grasp in grasps])
        energy = torch.tensor([grasp["analytic_energy"] for grasp in grasps])
        top_energy = torch.tensor([grasp["analytic_energy"] for grasp in top1])
        unique_per_sample = []
        for sample_index in range(args.contact_samples):
            sample_q = torch.stack(
                [
                    grasp["q"]
                    for grasp in grasps
                    if grasp["contact_sample_index"] == sample_index
                ]
            )
            unique_per_sample.append(int(torch.unique(sample_q, dim=0).shape[0]))

        top_source = collections.Counter(
            (grasp.get("initial_action") or {}).get("action_id") for grasp in top1
        )
        print(
            "OUTPUT_AUDIT",
            directory.name,
            f"all={len(grasps)}",
            f"top1={len(top1)}",
            f"q_shape={tuple(q.shape)}",
            f"finite={bool(torch.isfinite(q).all() and torch.isfinite(energy).all())}",
            "energy_min_median_max="
            f"{float(energy.min()):.9g},{float(energy.median()):.9g},{float(energy.max()):.9g}",
            "top1_energy_min_median_max="
            f"{float(top_energy.min()):.9g},{float(top_energy.median()):.9g},{float(top_energy.max()):.9g}",
            f"unique_topk_per_sample={unique_per_sample}",
            f"top1_source_counts={dict(top_source)}",
            f"max_joint_limit_violation={metadata['max_joint_limit_violation']}",
            f"selection_rule={metadata['selection_rule']!r}",
        )


if __name__ == "__main__":
    main()
