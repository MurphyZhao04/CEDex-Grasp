"""Run the official CEDex ContactGen checkpoint on one explicit mesh.

This keeps the mesh in its input coordinate frame.  That is required for an
OHRA decoder pose: its q and the CEDex contact points must describe the same
centered/scaled object, rather than mixing the OHRA pose with the differently
scaled raw YCB asset.
"""

import argparse
import hashlib
import os
import random

import numpy as np
import torch
import trimesh

from contactgen.model import ContactGenModel
from contactgen.utils.cfg_parser import Config


def sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_mesh(path: str) -> trimesh.Trimesh:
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


def get_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mesh", required=True)
    parser.add_argument("--obj_name", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--checkpoint", default="checkpoint/checkpoint.pt")
    parser.add_argument("--config", default="contactgen/configs/default.yaml")
    parser.add_argument("--n_samples", default=1, type=int)
    parser.add_argument("--surface_points", default=2048, type=int)
    parser.add_argument("--seed", default=0, type=int)
    return parser


def main() -> None:
    args = get_parser().parse_args()
    if args.n_samples <= 0 or args.surface_points <= 0:
        raise ValueError("n_samples and surface_points must be positive")

    torch.cuda.manual_seed_all(args.seed)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    mesh = load_mesh(args.mesh)
    points, face_indices = trimesh.sample.sample_surface(
        mesh, args.surface_points, seed=args.seed
    )
    normals = mesh.face_normals[face_indices]
    obj_verts = torch.from_numpy(points.astype(np.float32)).unsqueeze(0).cuda()
    obj_vn = torch.from_numpy(normals.astype(np.float32)).unsqueeze(0).cuda()
    obj_verts = obj_verts.repeat(args.n_samples, 1, 1)
    obj_vn = obj_vn.repeat(args.n_samples, 1, 1)

    config = Config(default_cfg_path=args.config)
    model = ContactGenModel(config).cuda()
    checkpoint = torch.load(args.checkpoint, map_location="cuda", weights_only=False)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.eval()

    with torch.no_grad():
        contacts, partitions, uv = model.sample(obj_verts, obj_vn)

    mesh_path = os.path.abspath(args.mesh)
    entries = []
    for sample_index in range(args.n_samples):
        entries.append(
            {
                "grasp_id": sample_index,
                "obj_name": args.obj_name,
                "obj_verts": obj_verts[sample_index].cpu(),
                "obj_vn": obj_vn[sample_index].cpu(),
                "robot_name": "mano",
                "obj_cmap": contacts[sample_index].cpu(),
                "obj_partition": partitions[sample_index].cpu(),
                "obj_uv": uv[sample_index].cpu(),
                "mesh_path": mesh_path,
                "mesh_sha256": sha256_file(mesh_path),
                "checkpoint_sha256": sha256_file(args.checkpoint),
                "seed": args.seed,
            }
        )

    output_path = os.path.abspath(args.output)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    torch.save(entries, output_path)
    bounds = mesh.bounds
    print(
        "CONTACT_MAP_OK",
        output_path,
        f"samples={len(entries)}",
        f"points={args.surface_points}",
        f"mesh_sha256={entries[0]['mesh_sha256']}",
        f"bounds_min={bounds[0].tolist()}",
        f"bounds_max={bounds[1].tolist()}",
    )


if __name__ == "__main__":
    main()
