"""Aggregate frozen-manifest CEDex evaluation with strict coverage checks."""

import argparse
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def wilson(successes: int, total: int, z: float = 1.959963984540054) -> list:
    if total == 0:
        return [0.0, 0.0]
    p = successes / total
    denominator = 1.0 + z * z / total
    center = (p + z * z / (2.0 * total)) / denominator
    half = z * math.sqrt(p * (1.0 - p) / total + z * z / (4.0 * total * total)) / denominator
    return [max(0.0, center - half), min(1.0, center + half)]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--results_dir", required=True)
    parser.add_argument("--method", action="append", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if len(set(args.method)) != len(args.method):
        raise ValueError("method names must be unique")

    manifest_path = Path(args.manifest).resolve()
    results_dir = Path(args.results_dir).resolve()
    with manifest_path.open("r", encoding="utf-8") as stream:
        manifest = json.load(stream)
    objects = manifest.get("objects")
    if not isinstance(objects, list) or not objects:
        raise ValueError("manifest has no non-empty objects list")
    manifest_hash = sha256_file(manifest_path)

    counts = {name: 0 for name in args.method}
    candidate_counts = {name: 0 for name in args.method}
    per_object = []
    missing_result_files = []
    invalid_results = []
    method_files = None
    for item in objects:
        key = item["object_key"]
        result_path = results_dir / f"{key}.json"
        entry = {
            "object_index": item["object_index"],
            "object_key": key,
            "result_file": str(result_path),
            "status": "missing_result",
            "success": {name: False for name in args.method},
            "candidate_present": {name: False for name in args.method},
        }
        if not result_path.is_file():
            missing_result_files.append(key)
            per_object.append(entry)
            continue
        with result_path.open("r", encoding="utf-8") as stream:
            result = json.load(stream)
        entry["status"] = result.get("status")
        if result.get("manifest_sha256") != manifest_hash:
            invalid_results.append({"object_key": key, "reason": "manifest hash mismatch"})
            per_object.append(entry)
            continue
        if result.get("object_key") != key:
            invalid_results.append({"object_key": key, "reason": "object key mismatch"})
            per_object.append(entry)
            continue
        if method_files is None:
            method_files = result.get("method_files")
        elif result.get("method_files") != method_files:
            invalid_results.append({"object_key": key, "reason": "method file mismatch"})
            per_object.append(entry)
            continue
        result_methods = result.get("method_results", {})
        for name in args.method:
            method_result = result_methods.get(name, {})
            present = bool(method_result.get("candidate_present", False))
            success = bool(method_result.get("success", False)) if present else False
            entry["candidate_present"][name] = present
            entry["success"][name] = success
            candidate_counts[name] += int(present)
            counts[name] += int(success)
        per_object.append(entry)

    total = len(objects)
    methods = {}
    for name in args.method:
        methods[name] = {
            "successes": counts[name],
            "denominator": total,
            "success_rate": counts[name] / total,
            "wilson_95": wilson(counts[name], total),
            "candidate_count": candidate_counts[name],
        }

    paired = None
    if len(args.method) == 2:
        first, second = args.method
        paired = {
            "method_order": [first, second],
            "both_success": sum(
                row["success"][first] and row["success"][second] for row in per_object
            ),
            "only_first": sum(
                row["success"][first] and not row["success"][second] for row in per_object
            ),
            "only_second": sum(
                not row["success"][first] and row["success"][second] for row in per_object
            ),
            "neither": sum(
                not row["success"][first] and not row["success"][second] for row in per_object
            ),
        }

    non_ok = [row["object_key"] for row in per_object if row["status"] != "ok"]
    claim_ready = (
        not missing_result_files
        and not invalid_results
        and not non_ok
        and all(candidate_counts[name] == total for name in args.method)
    )
    summary = {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "manifest_path": str(manifest_path),
        "manifest_sha256": manifest_hash,
        "expected_object_count": total,
        "method_files": method_files,
        "methods": methods,
        "paired": paired,
        "missing_result_files": missing_result_files,
        "invalid_results": invalid_results,
        "non_ok_objects": non_ok,
        "claim_ready": claim_ready,
        "simulator_used_for_selection": False,
        "per_object": per_object,
    }
    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2, sort_keys=True)

    print(
        "MANIFEST_EVAL_SUMMARY",
        f"objects={total}",
        " ".join(
            f"{name}={counts[name]}/{total}({100.0 * counts[name] / total:.2f}%)"
            for name in args.method
        ),
        f"claim_ready={claim_ready}",
        f"output={output}",
    )
    if not claim_ready:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
