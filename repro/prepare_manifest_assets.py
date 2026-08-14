"""Prepare explicit, hash-checked URDF assets for a frozen OHRA manifest."""

import argparse
import hashlib
import json
import os
from pathlib import Path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def urdf_text(object_key: str) -> str:
    return f'''<?xml version="1.0"?>
<robot name="ohra_{object_key}">
  <link name="object">
    <visual>
      <origin xyz="0 0 0" rpy="0 0 0"/>
      <geometry><mesh filename="decomposed.obj" scale="1 1 1"/></geometry>
    </visual>
    <collision>
      <origin xyz="0 0 0" rpy="0 0 0"/>
      <geometry><mesh filename="decomposed.obj" scale="1 1 1"/></geometry>
    </collision>
  </link>
</robot>
'''


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output_root", required=True)
    args = parser.parse_args()

    manifest_path = Path(args.manifest).resolve()
    output_root = Path(args.output_root).resolve()
    with manifest_path.open("r", encoding="utf-8") as stream:
        manifest = json.load(stream)
    objects = manifest.get("objects")
    if not isinstance(objects, list) or not objects:
        raise ValueError("manifest has no non-empty objects list")
    output_root.mkdir(parents=True, exist_ok=True)

    prepared = []
    for item in objects:
        key = item["object_key"]
        source = Path(item["mesh_path"]).resolve()
        if sha256_file(source) != item["mesh_sha256"]:
            raise ValueError(f"source mesh hash mismatch for {key}")
        object_dir = output_root / key
        object_dir.mkdir(parents=True, exist_ok=True)
        mesh_link = object_dir / "decomposed.obj"
        if mesh_link.exists() or mesh_link.is_symlink():
            if not mesh_link.samefile(source):
                raise FileExistsError(f"refusing to replace mismatched {mesh_link}")
        else:
            os.symlink(source, mesh_link)

        urdf = object_dir / f"{key}.urdf"
        expected_urdf = urdf_text(key)
        if urdf.exists():
            if urdf.read_text(encoding="utf-8") != expected_urdf:
                raise FileExistsError(f"refusing to replace mismatched {urdf}")
        else:
            urdf.write_text(expected_urdf, encoding="utf-8")
        prepared.append(
            {
                "object_key": key,
                "mesh_link": str(mesh_link),
                "mesh_sha256": sha256_file(mesh_link),
                "urdf": str(urdf),
                "urdf_sha256": sha256_file(urdf),
            }
        )
        print("ASSET_OK", f"key={key}", f"urdf={urdf}")

    asset_manifest = {
        "source_manifest": str(manifest_path),
        "source_manifest_sha256": sha256_file(manifest_path),
        "object_count": len(prepared),
        "assets": prepared,
    }
    output_manifest = output_root / "asset_manifest.json"
    with output_manifest.open("w", encoding="utf-8") as stream:
        json.dump(asset_manifest, stream, indent=2, sort_keys=True)
    print(
        "MANIFEST_ASSETS_OK",
        f"objects={len(prepared)}",
        f"output={output_manifest}",
    )


if __name__ == "__main__":
    main()
