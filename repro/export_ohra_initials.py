"""Export explicit OHRA decoder actions in CEDex evaluator format."""

import argparse
import sys
from pathlib import Path

import torch

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from utils.ohra_initialization import canonical_allegro_to_cedex, load_ohra_actions


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle", required=True)
    parser.add_argument("--action_id", action="append", required=True)
    parser.add_argument("--expected_object_name", required=True)
    parser.add_argument("--result_object_name", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    if args.result_object_name.count("+") != 1:
        raise ValueError("result_object_name must contain exactly one '+' separator")

    actions, provenance, bundle_provenance = load_ohra_actions(
        args.bundle, args.action_id, args.expected_object_name
    )
    converted = canonical_allegro_to_cedex(actions)
    grasps = []
    for q, source in zip(converted, provenance):
        grasps.append(
            {
                "q": q,
                "object_name": args.result_object_name,
                "robot_name": "allegro",
                "initialization": "raw_ohra_decoder",
                "initial_action": source,
                "bundle_provenance": bundle_provenance,
            }
        )

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(grasps, output)
    print("OHRA_INITIAL_EXPORT_OK", f"count={len(grasps)}", f"output={output}")


if __name__ == "__main__":
    main()
