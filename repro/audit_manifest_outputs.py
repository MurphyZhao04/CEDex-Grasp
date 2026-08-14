"""Audit locked CEDex manifest outputs before any broad simulator evaluation."""

import argparse
import hashlib
import json
from pathlib import Path

import torch


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_method(directory: Path, manifest: dict, manifest_hash: str) -> dict:
    all_path = directory / "allegro.pt"
    top1_path = directory / "allegro_top1.pt"
    metadata_path = directory / "run_metadata.json"
    grasps = torch.load(all_path, map_location="cpu", weights_only=False)
    top1 = torch.load(top1_path, map_location="cpu", weights_only=False)
    with metadata_path.open("r", encoding="utf-8") as stream:
        metadata = json.load(stream)

    expected_keys = [item["object_key"] for item in manifest["objects"]]
    manifest_by_key = {item["object_key"]: item for item in manifest["objects"]}
    if metadata["manifest_sha256"] != manifest_hash:
        raise ValueError(f"input manifest hash mismatch in {directory}")
    if metadata["manifest_sha256"] != sha256_file(Path(metadata["manifest_path"])):
        raise ValueError(f"metadata manifest hash mismatch in {directory}")
    if metadata["optimization_error_count"] != 0:
        raise ValueError(f"optimizer errors recorded in {directory}")
    if len(top1) != len(expected_keys):
        raise ValueError(f"top1 coverage mismatch in {directory}")

    all_by_key = {}
    for grasp in grasps:
        all_by_key.setdefault(grasp["object_key"], []).append(grasp)
    top_by_key = {grasp["object_key"]: grasp for grasp in top1}
    if sorted(all_by_key) != sorted(expected_keys) or sorted(top_by_key) != sorted(expected_keys):
        raise ValueError(f"object key coverage mismatch in {directory}")

    unique_exact = []
    unique_1e4 = []
    unique_1e3 = []
    energies = []
    top_energies = []
    for key in expected_keys:
        item = manifest_by_key[key]
        candidates = all_by_key[key]
        if len(candidates) != metadata["save_top_k"]:
            raise ValueError(f"saved top-k mismatch for {key} in {directory}")
        q = torch.stack([torch.as_tensor(grasp["q"]) for grasp in candidates])
        energy = torch.tensor([grasp["analytic_energy"] for grasp in candidates])
        if q.shape[1:] != (25,) or not torch.isfinite(q).all() or not torch.isfinite(energy).all():
            raise ValueError(f"invalid tensor output for {key} in {directory}")
        ranks = [grasp["analytic_rank"] for grasp in candidates]
        if ranks != list(range(metadata["save_top_k"])):
            raise ValueError(f"analytic ranks are not contiguous for {key}")
        if not bool(torch.all(energy[:-1] <= energy[1:])):
            raise ValueError(f"analytic energies are not sorted for {key}")
        locked = top_by_key[key]
        if locked["analytic_rank"] != 0 or locked["analytic_energy"] != candidates[0]["analytic_energy"]:
            raise ValueError(f"locked top1 is not analytic rank zero for {key}")
        for grasp in candidates:
            if grasp["object_name"] != item["result_object_name"]:
                raise ValueError(f"result object mismatch for {key}")
            if grasp["mesh_sha256"] != item["mesh_sha256"]:
                raise ValueError(f"mesh mismatch for {key}")
            if metadata["initialization"] == "ohra":
                source = grasp.get("initial_action") or {}
                if source.get("action_id") != item["ohra_action_id"]:
                    raise ValueError(f"OHRA source action mismatch for {key}")
                if source.get("object_name") != item["ohra_object_name"]:
                    raise ValueError(f"OHRA source object mismatch for {key}")
            elif grasp.get("initial_action") is not None:
                raise ValueError(f"random initialization unexpectedly has OHRA provenance for {key}")

        unique_exact.append(int(torch.unique(q, dim=0).shape[0]))
        unique_1e4.append(int(torch.unique(torch.round(q * 1e4), dim=0).shape[0]))
        unique_1e3.append(int(torch.unique(torch.round(q * 1e3), dim=0).shape[0]))
        energies.extend(energy.tolist())
        top_energies.append(float(locked["analytic_energy"]))

    return {
        "directory": str(directory.resolve()),
        "initialization": metadata["initialization"],
        "all_count": len(grasps),
        "top1_count": len(top1),
        "all_sha256": sha256_file(all_path),
        "top1_sha256": sha256_file(top1_path),
        "metadata_sha256": sha256_file(metadata_path),
        "energy_min_median_max": [
            min(energies),
            float(torch.tensor(energies).median()),
            max(energies),
        ],
        "top1_energy_min_median_max": [
            min(top_energies),
            float(torch.tensor(top_energies).median()),
            max(top_energies),
        ],
        "unique_topk_exact_min_median_max": [
            min(unique_exact),
            float(torch.tensor(unique_exact, dtype=torch.float32).median()),
            max(unique_exact),
        ],
        "unique_topk_1e4_min_median_max": [
            min(unique_1e4),
            float(torch.tensor(unique_1e4, dtype=torch.float32).median()),
            max(unique_1e4),
        ],
        "unique_topk_1e3_min_median_max": [
            min(unique_1e3),
            float(torch.tensor(unique_1e3, dtype=torch.float32).median()),
            max(unique_1e3),
        ],
        "selection_rule": metadata["selection_rule"],
        "locked": top_by_key,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--method", action="append", required=True, help="NAME=DIRECTORY")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    manifest_path = Path(args.manifest).resolve()
    with manifest_path.open("r", encoding="utf-8") as stream:
        manifest = json.load(stream)
    manifest_hash = sha256_file(manifest_path)
    methods = {}
    locked = {}
    for value in args.method:
        if "=" not in value:
            raise ValueError("method must be NAME=DIRECTORY")
        name, directory = value.split("=", 1)
        if not name or name in methods:
            raise ValueError("method names must be non-empty and unique")
        audit = load_method(Path(directory), manifest, manifest_hash)
        locked[name] = audit.pop("locked")
        methods[name] = audit

    paired = None
    if len(methods) == 2:
        first, second = methods
        distances = []
        for item in manifest["objects"]:
            key = item["object_key"]
            q_first = torch.as_tensor(locked[first][key]["q"])
            q_second = torch.as_tensor(locked[second][key]["q"])
            distances.append(float(torch.linalg.vector_norm(q_first - q_second)))
        paired = {
            "method_order": [first, second],
            "locked_q_l2_min_median_max": [
                min(distances),
                float(torch.tensor(distances).median()),
                max(distances),
            ],
        }

    output_payload = {
        "schema_version": 1,
        "manifest_path": str(manifest_path),
        "manifest_sha256": manifest_hash,
        "object_count": len(manifest["objects"]),
        "methods": methods,
        "paired": paired,
        "audit_passed": True,
        "simulator_queried": False,
    }
    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as stream:
        json.dump(output_payload, stream, indent=2, sort_keys=True)
    print(
        "MANIFEST_OUTPUT_AUDIT_OK",
        f"objects={len(manifest['objects'])}",
        " ".join(
            f"{name}=top1:{audit['top1_count']},sha256:{audit['top1_sha256']}"
            for name, audit in methods.items()
        ),
        f"output={output}",
    )


if __name__ == "__main__":
    main()
