"""Evaluate locked per-object grasps in paired official CEDex Isaac batches.

Each object is one batch containing all available methods, so both methods see
the exact same asset and simulator invocation.  Optimizer outputs are already
locked; no simulator result is used for ranking or candidate replacement.
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Tuple

import torch


ROOT_DIR = Path(__file__).resolve().parents[1]
ROBOT_Q_DIMS = {"allegro": 25, "shadowhand": 33}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_method(value: str) -> Tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("method must be NAME=TOP1_PT")
    name, path = value.split("=", 1)
    if not name or not path or any(char.isspace() for char in name):
        raise argparse.ArgumentTypeError("method must be NAME=TOP1_PT")
    return name, Path(path).resolve()


def load_locked(path: Path, robot_name: str) -> Dict[str, dict]:
    grasps = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(grasps, list):
        raise ValueError(f"{path} is not a list")
    by_key = {}
    for grasp in grasps:
        key = grasp.get("object_key")
        if not isinstance(key, str):
            raise ValueError(f"grasp in {path} has no object_key")
        if key in by_key:
            raise ValueError(f"duplicate locked grasp for {key} in {path}")
        q = torch.as_tensor(grasp.get("q"))
        expected_dim = ROBOT_Q_DIMS[robot_name]
        if q.shape != (expected_dim,) or not torch.isfinite(q).all():
            raise ValueError(
                f"invalid {expected_dim}D {robot_name} q for {key} in {path}"
            )
        grasp_robot = grasp.get("robot_name")
        if grasp_robot is not None and grasp_robot != robot_name:
            raise ValueError(
                f"grasp robot {grasp_robot!r} != evaluator robot {robot_name!r} "
                f"for {key} in {path}"
            )
        by_key[key] = grasp
    return by_key


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--asset_root", required=True)
    parser.add_argument("--method", action="append", type=parse_method, required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument(
        "--robot_name", choices=sorted(ROBOT_Q_DIMS), default="allegro"
    )
    parser.add_argument("--shard_index", default=0, type=int)
    parser.add_argument("--num_shards", default=1, type=int)
    parser.add_argument("--gpu", default=0, type=int)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.num_shards <= 0 or not 0 <= args.shard_index < args.num_shards:
        raise ValueError("require 0 <= shard_index < num_shards")

    manifest_path = Path(args.manifest).resolve()
    asset_root = Path(args.asset_root).resolve()
    output_dir = Path(args.output_dir).resolve()
    results_dir = output_dir / "objects"
    inputs_dir = output_dir / "inputs"
    logs_dir = output_dir / "logs"
    for directory in (results_dir, inputs_dir, logs_dir):
        directory.mkdir(parents=True, exist_ok=True)

    with manifest_path.open("r", encoding="utf-8") as stream:
        manifest = json.load(stream)
    objects = manifest.get("objects")
    if not isinstance(objects, list) or not objects:
        raise ValueError("manifest has no non-empty objects list")

    method_names = [name for name, _ in args.method]
    if len(set(method_names)) != len(method_names):
        raise ValueError("method names must be unique")
    locked_by_method = {}
    method_files = {}
    for name, path in args.method:
        if not path.is_file():
            raise FileNotFoundError(path)
        locked_by_method[name] = load_locked(path, args.robot_name)
        method_files[name] = {"path": str(path), "sha256": sha256_file(path)}

    processed = 0
    errors = 0
    for item in objects:
        object_index = int(item["object_index"])
        if object_index % args.num_shards != args.shard_index:
            continue
        key = item["object_key"]
        result_path = results_dir / f"{key}.json"
        if args.resume and result_path.is_file():
            with result_path.open("r", encoding="utf-8") as stream:
                prior = json.load(stream)
            if (
                prior.get("manifest_sha256") == sha256_file(manifest_path)
                and prior.get("method_files") == method_files
            ):
                print("EVAL_OBJECT_SKIPPED", f"key={key}", "reason=valid_resume")
                continue

        paired_grasps = []
        input_order = []
        method_results = {}
        for method_name in method_names:
            grasp = locked_by_method[method_name].get(key)
            present = grasp is not None
            method_results[method_name] = {
                "candidate_present": present,
                "success": False,
            }
            if not present:
                continue
            if grasp.get("object_name") != item["result_object_name"]:
                raise ValueError(f"result object mismatch for {method_name}/{key}")
            if grasp.get("mesh_sha256") != item["mesh_sha256"]:
                raise ValueError(f"mesh hash mismatch for {method_name}/{key}")
            evaluation_grasp = dict(grasp)
            evaluation_grasp["evaluation_method"] = method_name
            paired_grasps.append(evaluation_grasp)
            input_order.append(method_name)

        input_path = inputs_dir / f"{key}.pt"
        evaluator_result_path = results_dir / f"{key}.evaluator.json"
        log_path = logs_dir / f"{key}.log"
        urdf_path = asset_root / key / f"{key}.urdf"
        if not urdf_path.is_file():
            raise FileNotFoundError(urdf_path)

        status = "no_candidates"
        returncode = None
        evaluator_summary = None
        error = None
        if paired_grasps:
            torch.save(paired_grasps, input_path)
            command = [
                sys.executable,
                str(ROOT_DIR / "eval_grasp.py"),
                "--input_file",
                str(input_path),
                "--object_name",
                item["result_object_name"],
                "--robot_name",
                args.robot_name,
                "--object_urdf",
                str(urdf_path),
                "--gpu",
                str(args.gpu),
                "--result_file",
                str(evaluator_result_path),
            ]
            with log_path.open("w", encoding="utf-8") as log_stream:
                completed = subprocess.run(
                    command,
                    stdout=log_stream,
                    stderr=subprocess.STDOUT,
                    text=True,
                    check=False,
                    cwd=ROOT_DIR,
                )
            returncode = completed.returncode
            if returncode == 0 and evaluator_result_path.is_file():
                with evaluator_result_path.open("r", encoding="utf-8") as stream:
                    evaluator_summary = json.load(stream)
                success_mask = evaluator_summary.get("success_mask")
                if not isinstance(success_mask, list) or len(success_mask) != len(input_order):
                    status = "invalid_evaluator_result"
                    error = "success_mask length does not match paired input"
                else:
                    status = "ok"
                    for method_name, success in zip(input_order, success_mask):
                        method_results[method_name]["success"] = bool(success)
            else:
                status = "evaluator_error"
                error = f"eval_grasp.py returned {returncode}"

        record = {
            "schema_version": 1,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "object_index": object_index,
            "object_key": key,
            "ohra_object_name": item["ohra_object_name"],
            "result_object_name": item["result_object_name"],
            "manifest_path": str(manifest_path),
            "manifest_sha256": sha256_file(manifest_path),
            "method_files": method_files,
            "input_order": input_order,
            "input_file": str(input_path) if paired_grasps else None,
            "input_sha256": sha256_file(input_path) if paired_grasps else None,
            "object_urdf": str(urdf_path),
            "object_urdf_sha256": sha256_file(urdf_path),
            "robot_name": args.robot_name,
            "status": status,
            "returncode": returncode,
            "error": error,
            "method_results": method_results,
            "evaluator_summary": evaluator_summary,
            "success_semantics": "official CEDex six sequential forces; total displacement <= 0.02 m",
            "simulator_used_for_selection": False,
            "shard_index": args.shard_index,
            "num_shards": args.num_shards,
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        }
        with result_path.open("w", encoding="utf-8") as stream:
            json.dump(record, stream, indent=2, sort_keys=True)
        processed += 1
        if status != "ok":
            errors += 1
        print(
            "EVAL_OBJECT_DONE",
            f"key={key}",
            f"status={status}",
            " ".join(
                f"{name}={int(method_results[name]['success'])}" for name in method_names
            ),
        )

    shard_summary = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "manifest_path": str(manifest_path),
        "manifest_sha256": sha256_file(manifest_path),
        "method_files": method_files,
        "robot_name": args.robot_name,
        "shard_index": args.shard_index,
        "num_shards": args.num_shards,
        "processed": processed,
        "errors": errors,
    }
    shard_path = output_dir / f"shard_{args.shard_index:02d}_summary.json"
    with shard_path.open("w", encoding="utf-8") as stream:
        json.dump(shard_summary, stream, indent=2, sort_keys=True)
    print(
        "EVAL_SHARD_DONE",
        f"shard={args.shard_index}/{args.num_shards}",
        f"processed={processed}",
        f"errors={errors}",
        f"summary={shard_path}",
    )


if __name__ == "__main__":
    main()
