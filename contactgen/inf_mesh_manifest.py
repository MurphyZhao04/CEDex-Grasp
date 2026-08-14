"""Generate one official CEDex ContactGen sample per frozen OHRA mesh."""

import argparse
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch
import trimesh

from contactgen.model import ContactGenModel
from contactgen.utils.cfg_parser import Config


SCRIPT_DIR = Path(__file__).resolve().parent


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_mesh(path: Path) -> trimesh.Trimesh:
    mesh = trimesh.load(path, force="scene", process=False)
    if isinstance(mesh, trimesh.Scene):
        geometries = [
            geometry
            for geometry in mesh.geometry.values()
            if isinstance(geometry, trimesh.Trimesh)
        ]
        if not geometries:
            raise ValueError(f"no triangle geometry found in {path}")
        mesh = trimesh.util.concatenate(geometries)
    if not isinstance(mesh, trimesh.Trimesh) or mesh.faces.size == 0:
        raise ValueError(f"{path} is not a non-empty triangle mesh")
    return mesh


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--checkpoint", default=str(SCRIPT_DIR / "checkpoint" / "checkpoint.pt")
    )
    parser.add_argument(
        "--config", default=str(SCRIPT_DIR / "contactgen" / "configs" / "default.yaml")
    )
    parser.add_argument("--surface_points", default=2048, type=int)
    parser.add_argument("--seed", default=0, type=int)
    args = parser.parse_args()
    if args.surface_points <= 0:
        raise ValueError("surface_points must be positive")

    manifest_path = Path(args.manifest).resolve()
    checkpoint_path = Path(args.checkpoint).resolve()
    config_path = Path(args.config).resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)
    if not config_path.is_file():
        raise FileNotFoundError(config_path)
    with manifest_path.open("r", encoding="utf-8") as stream:
        manifest = json.load(stream)
    objects = manifest.get("objects")
    if not isinstance(objects, list) or not objects:
        raise ValueError("manifest has no non-empty objects list")

    config = Config(default_cfg_path=str(config_path))
    model = ContactGenModel(config).cuda()
    checkpoint = torch.load(checkpoint_path, map_location="cuda", weights_only=False)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.eval()

    entries = []
    for expected_index, item in enumerate(objects):
        if item.get("object_index") != expected_index:
            raise ValueError("manifest objects must have contiguous ordered indices")
        object_seed = args.seed + expected_index
        set_seed(object_seed)
        mesh_path = Path(item["mesh_path"]).resolve()
        actual_mesh_hash = sha256_file(mesh_path)
        if actual_mesh_hash != item["mesh_sha256"]:
            raise ValueError(f"mesh hash mismatch for {item['object_key']}")
        mesh = load_mesh(mesh_path)
        points, face_indices = trimesh.sample.sample_surface(
            mesh, args.surface_points, seed=object_seed
        )
        normals = mesh.face_normals[face_indices]
        obj_verts = torch.from_numpy(points.astype(np.float32)).unsqueeze(0).cuda()
        obj_vn = torch.from_numpy(normals.astype(np.float32)).unsqueeze(0).cuda()
        with torch.no_grad():
            contacts, partitions, uv = model.sample(obj_verts, obj_vn)

        entries.append(
            {
                "grasp_id": expected_index,
                "obj_name": item["object_key"],
                "ohra_object_name": item["ohra_object_name"],
                "ohra_action_id": item["ohra_action_id"],
                "result_object_name": item["result_object_name"],
                "obj_verts": obj_verts[0].cpu(),
                "obj_vn": obj_vn[0].cpu(),
                "robot_name": "mano",
                "obj_cmap": contacts[0].cpu(),
                "obj_partition": partitions[0].cpu(),
                "obj_uv": uv[0].cpu(),
                "mesh_path": str(mesh_path),
                "mesh_sha256": actual_mesh_hash,
                "checkpoint_sha256": sha256_file(checkpoint_path),
                "manifest_path": str(manifest_path),
                "manifest_sha256": sha256_file(manifest_path),
                "seed": object_seed,
            }
        )
        print(
            "CONTACT_MAP_OBJECT_OK",
            f"index={expected_index}",
            f"key={item['object_key']}",
            f"seed={object_seed}",
        )

    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(entries, output)
    print(
        "CONTACT_MAP_MANIFEST_OK",
        f"objects={len(entries)}",
        f"surface_points={args.surface_points}",
        f"manifest_sha256={sha256_file(manifest_path)}",
        f"output_sha256={sha256_file(output)}",
        f"output={output}",
    )


if __name__ == "__main__":
    main()
