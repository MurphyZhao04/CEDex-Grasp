"""Render independently certified OHRA source/decoder/optimized triptychs.

This script consumes the frozen shared-cohort artifacts.  It recovers the
source action directly from OHRA's fast-cache global index and verifies it in
the same CEDex static protocol as the target.  A raw source PASS is rendered as
is; otherwise the locked, simulator-free CEDex-refined source is rendered only
if that source also passes.  The other panels remain the exact decoder output
and locked CEDex Allegro result on the exact frozen object mesh.

Demo selection is qualitative only and never feeds back into optimization or
the quantitative success-rate denominator.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

import numpy as np
import torch
import trimesh
from PIL import Image, ImageDraw, ImageFont


ALLEGRO_CANONICAL_ORDER = (
    13,
    14,
    0,
    15,
    16,
    1,
    2,
    3,
    4,
    5,
    6,
    7,
    8,
    0,
    0,
    0,
    0,
    0,
    9,
    10,
    11,
    12,
)
SHADOW_CANONICAL_ORDER = (
    20,
    21,
    -22,
    23,
    24,
    3,
    4,
    5,
    6,
    7,
    8,
    9,
    10,
    -11,
    12,
    13,
    14,
    15,
    -16,
    17,
    18,
    19,
)
SHADOW_PALM_ORIGIN = (0.01, 0.0, 0.247)
SHADOW_EVALUATOR_ROOT_Z_RAD = 1.57079


def shadow_evaluator_root_rotation(reference: torch.Tensor) -> torch.Tensor:
    angle = reference.new_tensor(SHADOW_EVALUATOR_ROOT_Z_RAD)
    cosine, sine = torch.cos(angle), torch.sin(angle)
    zero, one = torch.zeros_like(angle), torch.ones_like(angle)
    return torch.stack(
        (
            torch.stack((cosine, -sine, zero)),
            torch.stack((sine, cosine, zero)),
            torch.stack((zero, zero, one)),
        )
    )
PANEL_COLORS = {
    "source": (0.03, 0.29, 0.95, 1.0),
    "decoder": (0.95, 0.39, 0.06, 1.0),
    "optimized": (0.00, 0.58, 0.29, 1.0),
}
ACCENT_COLORS = {
    "source": (8, 74, 242),
    "decoder": (242, 100, 15),
    "optimized": (0, 148, 74),
}
ROBOT_SHORT = {
    "allegro_hand_right": "Allegro",
    "leap_hand_right": "LEAP",
    "shadow_hand_right": "Shadow Hand",
    "sharpa_wave_right": "Sharpa Wave",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def tensor_sha256(value: torch.Tensor) -> str:
    tensor = torch.as_tensor(value, dtype=torch.float32).detach().cpu().contiguous()
    return hashlib.sha256(tensor.numpy().tobytes()).hexdigest()


def load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = []
    if bold:
        candidates.extend(
            [
                "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
                "/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf",
            ]
        )
    candidates.extend(
        [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
        ]
    )
    for candidate in candidates:
        if Path(candidate).is_file():
            return ImageFont.truetype(candidate, size=size)
    return ImageFont.load_default()


def import_ohra_renderer(ohra_root: Path):
    module_path = ohra_root / "scripts" / "eval_action_decoder_ohra.py"
    if not module_path.is_file():
        raise FileNotFoundError(module_path)
    sys.path.insert(0, str(ohra_root))
    spec = importlib.util.spec_from_file_location("ohra_true_mesh_renderer", module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot import OHRA renderer from {module_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as stream:
        value = json.load(stream)
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object in {path}")
    return value


def load_pt_list(path: Path) -> list[dict[str, Any]]:
    value = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(value, list):
        raise ValueError(f"expected list in {path}")
    return value


def load_fast_source(
    fast_dir: Path,
    source_index: int,
) -> tuple[torch.Tensor, str, str, str]:
    manifest_path = fast_dir / "manifest.json"
    manifest = load_json(manifest_path)
    objects = json.loads((fast_dir / "objects.json").read_text(encoding="utf-8"))
    robots = json.loads((fast_dir / "robots.json").read_text(encoding="utf-8"))
    matching = [
        shard
        for shard in manifest["shards"]
        if int(shard["start"]) <= source_index < int(shard["end"])
    ]
    if len(matching) != 1:
        raise ValueError(f"source index {source_index} maps to {len(matching)} shards")
    shard = matching[0]
    shard_path = fast_dir / shard["file"]
    payload = torch.load(shard_path, map_location="cpu", weights_only=False)
    offset = source_index - int(shard["start"])
    q = torch.as_tensor(payload["q"][offset], dtype=torch.float32).clone()
    object_id = int(payload["object_id"][offset])
    robot_id = int(payload["robot_id"][offset])
    if q.shape != (31,) or not torch.isfinite(q).all():
        raise ValueError(f"invalid source q at global index {source_index}")
    return q, objects[object_id], robots[robot_id], sha256_file(shard_path)


def matrix_to_rot6d(matrix: torch.Tensor) -> torch.Tensor:
    return matrix[..., :, :2].transpose(-1, -2).reshape(matrix.shape[:-2] + (6,))


def rot6d_to_matrix(value: torch.Tensor) -> torch.Tensor:
    value = torch.as_tensor(value)
    # Match OHRA's exact symmetric orthonormalization rather than substituting
    # the more common one-sided Gram-Schmidt implementation.
    first = torch.nn.functional.normalize(value[..., :3], dim=-1)
    second = torch.nn.functional.normalize(value[..., 3:6], dim=-1)
    plus = torch.nn.functional.normalize(first + second, dim=-1)
    minus = torch.nn.functional.normalize(first - second, dim=-1)
    first = torch.nn.functional.normalize(plus + minus, dim=-1)
    second = torch.nn.functional.normalize(plus - minus, dim=-1)
    third = torch.nn.functional.normalize(torch.cross(first, second, dim=-1), dim=-1)
    return torch.stack((first, second, third), dim=-2).transpose(-2, -1)


def canonical_allegro_to_cedex(action: torch.Tensor) -> torch.Tensor:
    action = torch.as_tensor(action, dtype=torch.float32)
    if action.shape != (31,):
        raise ValueError(f"expected canonical action [31], got {tuple(action.shape)}")
    rotation = rot6d_to_matrix(action[3:9])
    result = torch.zeros(25, dtype=action.dtype)
    result[:3] = action[:3] + rotation @ action.new_tensor([0.0, 0.0, 0.095])
    result[3:9] = matrix_to_rot6d(rotation)
    for canonical_index, original_one_based in enumerate(ALLEGRO_CANONICAL_ORDER):
        if original_one_based:
            result[9 + original_one_based - 1] = action[9 + canonical_index]
    return result


def cedex_allegro_to_canonical(q: torch.Tensor) -> torch.Tensor:
    q = torch.as_tensor(q, dtype=torch.float32)
    if q.shape != (25,):
        raise ValueError(f"expected CEDex Allegro q [25], got {tuple(q.shape)}")
    rotation = rot6d_to_matrix(q[3:9])
    result = torch.zeros(31, dtype=q.dtype)
    result[:3] = q[:3] + rotation @ q.new_tensor([0.0, 0.0, -0.095])
    result[3:9] = matrix_to_rot6d(rotation)
    for canonical_index, original_one_based in enumerate(ALLEGRO_CANONICAL_ORDER):
        if original_one_based:
            result[9 + canonical_index] = q[9 + original_one_based - 1]
    return result


def canonical_shadow_to_cedex(action: torch.Tensor) -> torch.Tensor:
    action = torch.as_tensor(action, dtype=torch.float32)
    if action.shape != (31,):
        raise ValueError(f"expected canonical Shadow action [31], got {tuple(action.shape)}")
    canonical_rotation = rot6d_to_matrix(action[3:9])
    result = torch.zeros(33, dtype=action.dtype)
    result[:3] = action[:3] + canonical_rotation @ action.new_tensor(
        [-value for value in SHADOW_PALM_ORIGIN]
    )
    root_rotation = shadow_evaluator_root_rotation(action)
    result[3:9] = matrix_to_rot6d(canonical_rotation @ root_rotation)
    for canonical_index, signed_original_index in enumerate(SHADOW_CANONICAL_ORDER):
        original_index = abs(signed_original_index) - 1
        sign = 1.0 if signed_original_index > 0 else -1.0
        result[9 + original_index] = sign * action[9 + canonical_index]
    return result


def cedex_shadow_to_canonical(q: torch.Tensor) -> torch.Tensor:
    q = torch.as_tensor(q, dtype=torch.float32)
    if q.shape != (33,):
        raise ValueError(f"expected CEDex Shadow q [33], got {tuple(q.shape)}")
    evaluator_rotation = rot6d_to_matrix(q[3:9])
    root_rotation = shadow_evaluator_root_rotation(q)
    canonical_rotation = evaluator_rotation @ root_rotation.T
    result = torch.zeros(31, dtype=q.dtype)
    result[:3] = q[:3] + canonical_rotation @ q.new_tensor(SHADOW_PALM_ORIGIN)
    result[3:9] = matrix_to_rot6d(canonical_rotation)
    for canonical_index, signed_original_index in enumerate(SHADOW_CANONICAL_ORDER):
        original_index = abs(signed_original_index) - 1
        sign = 1.0 if signed_original_index > 0 else -1.0
        result[9 + canonical_index] = sign * q[9 + original_index]
    return result


def rotation_delta_deg(left: torch.Tensor, right: torch.Tensor) -> float:
    left_matrix = rot6d_to_matrix(left[3:9])
    right_matrix = rot6d_to_matrix(right[3:9])
    relative = left_matrix.transpose(-1, -2) @ right_matrix
    cosine = ((torch.trace(relative) - 1.0) * 0.5).clamp(-1.0, 1.0)
    return float(torch.rad2deg(torch.acos(cosine)))


def active_joint_mae(left: torch.Tensor, right: torch.Tensor) -> float:
    active = torch.tensor([value != 0 for value in ALLEGRO_CANONICAL_ORDER])
    return float((left[9:][active] - right[9:][active]).abs().mean())


def pretty_object_name(object_name: str) -> str:
    tail = object_name.split("+", 1)[-1]
    lower = tail.lower()
    rules = (
        ("bleach_cleanser", "Bleach cleanser"),
        ("bathdetergent", "Bath detergent"),
        ("detergent_bottle", "Detergent bottle"),
        ("zucchini", "Zucchini"),
        ("magnifying", "Magnifying glass"),
        ("cellphone", "Cell phone"),
        ("battery", "Battery"),
        ("pillow", "Pillow"),
        ("remote", "Remote control"),
        ("candle", "Candle"),
        ("ship", "Ship"),
        ("bottle", "Bottle"),
    )
    for token, label in rules:
        if token in lower:
            return label
    return tail[:42]


def success_text(success: bool) -> str:
    return "PASS" if success else "FAIL"


def annotate_panel(
    image: Image.Image,
    title: str,
    subtitle: str,
    accent: tuple[int, int, int],
    success: bool | None = None,
) -> Image.Image:
    header_height = 78
    output = Image.new("RGB", (image.width, image.height + header_height), "white")
    output.paste(image, (0, header_height))
    draw = ImageDraw.Draw(output)
    draw.rectangle((0, 0, 9, header_height), fill=accent)
    draw.text((20, 9), title, fill=(20, 27, 36), font=load_font(23, bold=True))
    draw.text((20, 43), subtitle, fill=(71, 81, 97), font=load_font(15))
    if success is not None:
        badge = success_text(success)
        badge_color = (12, 150, 83) if success else (208, 48, 48)
        badge_font = load_font(16, bold=True)
        bbox = draw.textbbox((0, 0), badge, font=badge_font)
        badge_width = bbox[2] - bbox[0] + 20
        draw.rounded_rectangle(
            (image.width - badge_width - 14, 19, image.width - 14, 53),
            radius=8,
            fill=badge_color,
        )
        draw.text(
            (image.width - badge_width - 4, 25),
            badge,
            fill="white",
            font=badge_font,
        )
    return output


def make_triptych(
    renderer,
    object_mesh: trimesh.Trimesh,
    source_mesh: trimesh.Trimesh,
    decoder_mesh: trimesh.Trimesh,
    optimized_mesh: trimesh.Trimesh,
    record: dict[str, Any],
    panel_width: int,
    panel_height: int,
) -> Image.Image:
    center, radius = renderer.scene_bounds(
        [object_mesh, source_mesh, decoder_mesh, optimized_mesh]
    )
    panels = [
        annotate_panel(
            renderer.render_panel(
                object_mesh.copy(),
                source_mesh,
                PANEL_COLORS["source"],
                center,
                radius,
                panel_width,
                panel_height,
            ),
            "1. Source grasp",
            (
                f"{record['source_robot_short']} | "
                + (
                    "CEDex-refined, independently certified"
                    if record["source_refined"]
                    else "raw OHRA, independently certified"
                )
            ),
            ACCENT_COLORS["source"],
            success=record["displayed_source_success"],
        ),
        annotate_panel(
            renderer.render_panel(
                object_mesh.copy(),
                decoder_mesh,
                PANEL_COLORS["decoder"],
                center,
                radius,
                panel_width,
                panel_height,
            ),
            "2. OHRA decoder output",
            "Target: Allegro | locked before refinement",
            ACCENT_COLORS["decoder"],
            success=record["raw_ohra_success"],
        ),
        annotate_panel(
            renderer.render_panel(
                object_mesh.copy(),
                optimized_mesh,
                PANEL_COLORS["optimized"],
                center,
                radius,
                panel_width,
                panel_height,
            ),
            "3. CEDex optimization",
            f"Target: Allegro | analytic E={record['analytic_energy']:.2f}",
            ACCENT_COLORS["optimized"],
            success=record["optimized_success"],
        ),
    ]
    gap = 14
    margin = 18
    title_height = 96
    footer_height = 38
    width = margin * 2 + len(panels) * panel_width + (len(panels) - 1) * gap
    height = title_height + panels[0].height + footer_height
    output = Image.new("RGB", (width, height), (247, 249, 252))
    draw = ImageDraw.Draw(output)
    title = f"Demo {record['demo_index']:02d} · {record['pretty_object_name']} · {record['object_key']}"
    subtitle = (
        f"{record['source_robot_short']} → Allegro   |   "
        f"source={'CEDex-refined' if record['source_refined'] else 'raw'} PASS   |   "
        f"decoder→optimized: Δt={1000.0 * record['translation_delta_m']:.1f} mm, "
        f"ΔR={record['rotation_delta_deg']:.1f}°, joint MAE={record['active_joint_mae_rad']:.3f} rad"
    )
    draw.text((margin, 13), title, fill=(18, 26, 38), font=load_font(29, bold=True))
    draw.text((margin, 55), subtitle, fill=(73, 84, 102), font=load_font(17))
    for column, panel in enumerate(panels):
        x = margin + column * (panel_width + gap)
        output.paste(panel, (x, title_height))
    footer = (
        f"action: {record['ohra_action_id']}  |  exact frozen mesh  |  "
        "source and target independently pass the locked CEDex static test"
    )
    draw.text((margin, height - 28), footer, fill=(87, 97, 113), font=load_font(14))
    return output


def build_overview(images: list[Image.Image], records: list[dict[str, Any]]) -> Image.Image:
    columns = 2
    thumb_width = 880
    thumbnail_images = []
    for image in images:
        ratio = thumb_width / image.width
        thumbnail_images.append(
            image.resize(
                (thumb_width, int(round(image.height * ratio))),
                resample=Image.Resampling.LANCZOS,
            )
        )
    gap = 18
    margin = 22
    header_height = 108
    cell_height = max(image.height for image in thumbnail_images)
    rows = math.ceil(len(thumbnail_images) / columns)
    width = margin * 2 + columns * thumb_width + (columns - 1) * gap
    height = header_height + margin + rows * cell_height + (rows - 1) * gap + margin
    output = Image.new("RGB", (width, height), (241, 245, 249))
    draw = ImageDraw.Draw(output)
    draw.text(
        (margin, 16),
        f"OHRA → Allegro → CEDex · {len(images)} qualitative static-grasp demos",
        fill=(18, 26, 38),
        font=load_font(31, bold=True),
    )
    rescued = sum(not row["raw_ohra_success"] and row["optimized_success"] for row in records)
    source_refined = sum(row["source_refined"] for row in records)
    draw.text(
        (margin, 62),
        (
            "Blue: certified source · Orange: decoder · Green: target optimization · "
            f"{rescued} target failures rescued · {source_refined} sources required refinement"
        ),
        fill=(68, 80, 98),
        font=load_font(18),
    )
    for index, image in enumerate(thumbnail_images):
        row, column = divmod(index, columns)
        x = margin + column * (thumb_width + gap)
        y = header_height + margin + row * (cell_height + gap)
        output.paste(image, (x, y))
    return output


def get_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ohra_root", required=True)
    parser.add_argument("--fast_dir", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--bundle", required=True)
    parser.add_argument("--raw_grasps", required=True)
    parser.add_argument("--optimized_grasps", required=True)
    parser.add_argument("--evaluation_summary", required=True)
    parser.add_argument("--source_raw_grasps", required=True)
    parser.add_argument("--source_display_grasps", required=True)
    parser.add_argument("--source_evaluation_summary", required=True)
    parser.add_argument("--object_key", action="append", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--panel_width", type=int, default=500)
    parser.add_argument("--panel_height", type=int, default=410)
    return parser


def main() -> None:
    args = get_parser().parse_args()
    if len(args.object_key) < 10:
        raise ValueError("at least 10 explicit object keys are required")
    if len(set(args.object_key)) != len(args.object_key):
        raise ValueError("object keys must be unique")

    ohra_root = Path(args.ohra_root).resolve()
    fast_dir = Path(args.fast_dir).resolve()
    manifest_path = Path(args.manifest).resolve()
    bundle_path = Path(args.bundle).resolve()
    raw_path = Path(args.raw_grasps).resolve()
    optimized_path = Path(args.optimized_grasps).resolve()
    summary_path = Path(args.evaluation_summary).resolve()
    source_raw_path = Path(args.source_raw_grasps).resolve()
    source_display_path = Path(args.source_display_grasps).resolve()
    source_summary_path = Path(args.source_evaluation_summary).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    renderer = import_ohra_renderer(ohra_root)
    # OHRA's evaluation sheet uses a deliberately subtle object.  The demos
    # need the object/contact relationship to remain legible after overview
    # downsampling, so retain transparency but increase gray contrast.
    renderer.HAND_COLORS["object"] = (0.32, 0.35, 0.40, 0.45)

    manifest = load_json(manifest_path)
    manifest_by_key = {item["object_key"]: item for item in manifest["objects"]}
    bundle = torch.load(bundle_path, map_location="cpu", weights_only=False)
    bundle_records = {item["action_id"]: item for item in bundle["records"]}
    raw_by_key = {item["object_key"]: item for item in load_pt_list(raw_path)}
    optimized_by_key = {
        item["object_key"]: item for item in load_pt_list(optimized_path)
    }
    summary = load_json(summary_path)
    if not summary.get("claim_ready"):
        raise ValueError("target evaluation summary is not claim-ready")
    success_by_key = {
        item["object_key"]: item["success"] for item in summary["per_object"]
    }
    source_raw_by_key = {
        item["object_key"]: item for item in load_pt_list(source_raw_path)
    }
    source_display_by_key = {
        item["object_key"]: item for item in load_pt_list(source_display_path)
    }
    source_summary = load_json(source_summary_path)
    if not source_summary.get("claim_ready"):
        raise ValueError("source evaluation summary is not claim-ready")
    source_method_order = source_summary.get("paired", {}).get("method_order")
    if source_method_order != ["display_source", "raw_source"]:
        raise ValueError(
            "source evaluation must lock display_source to evaluator slot zero"
        )
    source_success_by_key = {
        item["object_key"]: item["success"]
        for item in source_summary["per_object"]
    }

    hand_cache = {}
    object_cache = {}
    images = []
    demo_records = []
    for demo_index, object_key in enumerate(args.object_key, start=1):
        if object_key not in manifest_by_key:
            raise KeyError(f"object key is not in manifest: {object_key}")
        item = manifest_by_key[object_key]
        decoder_record = bundle_records[item["ohra_action_id"]]
        source_q, source_object, source_robot, source_shard_hash = load_fast_source(
            fast_dir, int(decoder_record["source_index"])
        )
        if source_object != item["ohra_object_name"]:
            raise ValueError(f"source object mismatch for {object_key}")
        if source_robot != decoder_record["source_robot_name"]:
            raise ValueError(f"source robot mismatch for {object_key}")
        if source_robot != "shadow_hand_right":
            raise ValueError(
                f"source robot lacks the required CEDex certification path: {source_robot}"
            )
        if decoder_record["target_robot_name"] != "allegro_hand_right":
            raise ValueError(f"target robot is not Allegro for {object_key}")

        decoder_q = torch.as_tensor(decoder_record["action"], dtype=torch.float32)
        raw_cedex_q = torch.as_tensor(raw_by_key[object_key]["q"], dtype=torch.float32)
        mapped_decoder_q = canonical_allegro_to_cedex(decoder_q)
        mapping_error = float((mapped_decoder_q - raw_cedex_q).abs().max())
        if mapping_error > 2e-6:
            raise ValueError(
                f"raw decoder mapping mismatch for {object_key}: {mapping_error}"
            )
        optimized_cedex_q = torch.as_tensor(
            optimized_by_key[object_key]["q"], dtype=torch.float32
        )
        optimized_q = cedex_allegro_to_canonical(optimized_cedex_q)
        success = success_by_key[object_key]
        if not bool(success["ohra"]):
            raise ValueError(f"target optimized grasp is not PASS for {object_key}")

        source_raw_cedex_q = torch.as_tensor(
            source_raw_by_key[object_key]["q"], dtype=torch.float32
        )
        mapped_source_q = canonical_shadow_to_cedex(source_q)
        source_mapping_error = float(
            (mapped_source_q - source_raw_cedex_q).abs().max()
        )
        if source_mapping_error > 2e-6:
            raise ValueError(
                f"raw source mapping mismatch for {object_key}: {source_mapping_error}"
            )
        source_success = source_success_by_key[object_key]
        source_raw_success = bool(source_success["raw_source"])
        source_display_success = bool(source_success["display_source"])
        if object_key not in source_display_by_key:
            raise ValueError(f"display source q is missing for {object_key}")
        source_display_record = source_display_by_key[object_key]
        source_display_cedex_q = torch.as_tensor(
            source_display_record["q"], dtype=torch.float32
        )
        if not source_display_success:
            raise ValueError(f"displayed source is not PASS for {object_key}")
        source_refined = bool(source_display_record.get("source_refined"))
        if not source_refined:
            if not torch.equal(source_display_cedex_q, source_raw_cedex_q):
                raise ValueError(
                    f"unrefined source was altered in display file for {object_key}"
                )
            displayed_source_q = cedex_shadow_to_canonical(source_display_cedex_q)
            displayed_source_energy = None
        else:
            displayed_source_q = cedex_shadow_to_canonical(source_display_cedex_q)
            displayed_source_energy = float(
                source_display_record["analytic_energy"]
            )

        mesh_path = Path(item["mesh_path"]).resolve()
        if sha256_file(mesh_path) != item["mesh_sha256"]:
            raise ValueError(f"mesh hash mismatch for {object_key}")
        if object_key not in object_cache:
            loaded = trimesh.load(mesh_path, force="scene", process=False)
            object_cache[object_key] = renderer.clean_mesh(loaded, max_faces=80000)
        object_mesh = object_cache[object_key].copy()
        source_mesh = renderer.hand_mesh(
            source_robot, displayed_source_q, hand_cache, max_faces=50000
        )
        decoder_mesh = renderer.hand_mesh(
            "allegro_hand_right", decoder_q, hand_cache, max_faces=50000
        )
        optimized_mesh = renderer.hand_mesh(
            "allegro_hand_right", optimized_q, hand_cache, max_faces=50000
        )

        record = {
            "demo_index": demo_index,
            "object_key": object_key,
            "object_name": item["ohra_object_name"],
            "pretty_object_name": pretty_object_name(item["ohra_object_name"]),
            "mesh_path": str(mesh_path),
            "mesh_sha256": item["mesh_sha256"],
            "ohra_action_id": item["ohra_action_id"],
            "source_index": int(decoder_record["source_index"]),
            "source_robot_name": source_robot,
            "source_robot_short": ROBOT_SHORT.get(source_robot, source_robot),
            "target_robot_name": "allegro_hand_right",
            "source_q_sha256": tensor_sha256(source_q),
            "source_raw_cedex_q_sha256": tensor_sha256(source_raw_cedex_q),
            "source_display_cedex_q_sha256": tensor_sha256(source_display_cedex_q),
            "displayed_source_q_sha256": tensor_sha256(displayed_source_q),
            "source_raw_success": source_raw_success,
            "source_display_success": source_display_success,
            "displayed_source_success": source_display_success,
            "source_refined": source_refined,
            "displayed_source_analytic_energy": displayed_source_energy,
            "raw_source_mapping_max_abs_error": source_mapping_error,
            "decoder_q_sha256": tensor_sha256(decoder_q),
            "optimized_cedex_q_sha256": tensor_sha256(optimized_cedex_q),
            "optimized_canonical_q_sha256": tensor_sha256(optimized_q),
            "source_cache_shard_sha256": source_shard_hash,
            "raw_decoder_mapping_max_abs_error": mapping_error,
            "raw_ohra_success": bool(success["raw_ohra"]),
            "optimized_success": bool(success["ohra"]),
            "analytic_energy": float(optimized_by_key[object_key]["analytic_energy"]),
            "translation_delta_m": float(
                torch.linalg.vector_norm(decoder_q[:3] - optimized_q[:3])
            ),
            "rotation_delta_deg": rotation_delta_deg(decoder_q, optimized_q),
            "active_joint_mae_rad": active_joint_mae(decoder_q, optimized_q),
            "qualitative_selection_only": True,
            "simulator_used_for_optimizer_or_energy_ranking": False,
            "source_display_rule": (
                "display raw source if it passes; otherwise display the locked "
                "CEDex-refined source if it passes"
            ),
            "source_display_rule_uses_static_eval_label": True,
            "source_evaluation_method_order": source_method_order,
            "display_source_evaluator_slot": 0,
        }
        image = make_triptych(
            renderer,
            object_mesh,
            source_mesh,
            decoder_mesh,
            optimized_mesh,
            record,
            args.panel_width,
            args.panel_height,
        )
        image_name = f"demo_{demo_index:02d}_{object_key}.png"
        image_path = output_dir / image_name
        image.save(image_path, optimize=True)
        record["image"] = image_name
        record["image_sha256"] = sha256_file(image_path)
        demo_records.append(record)
        images.append(image)
        print(
            "DEMO_RENDERED",
            f"index={demo_index}",
            f"key={object_key}",
            f"source={source_robot}",
            f"source_refined={int(record['source_refined'])}",
            f"source_pass={int(record['displayed_source_success'])}",
            f"raw={int(record['raw_ohra_success'])}",
            f"optimized={int(record['optimized_success'])}",
            f"output={image_path}",
        )

    overview = build_overview(images, demo_records)
    overview_path = output_dir / f"overview_{len(images)}_demos.png"
    overview.save(overview_path, optimize=True)
    metadata = {
        "schema_version": 2,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "description": (
            "True-mesh, independently certified OHRA source / decoder / "
            "CEDex target-optimization demos"
        ),
        "selection_note": (
            "Explicit qualitative examples. The source display follows the requested "
            "raw-PASS-else-refined-PASS rule, but this display-only rule never changes "
            "the quantitative 42-object metrics or any optimizer candidate ranking."
        ),
        "object_keys": args.object_key,
        "demo_count": len(demo_records),
        "rescued_count": sum(
            not row["raw_ohra_success"] and row["optimized_success"]
            for row in demo_records
        ),
        "source_pass_count": sum(row["displayed_source_success"] for row in demo_records),
        "source_refined_count": sum(row["source_refined"] for row in demo_records),
        "source_display_rule_uses_static_eval_label": True,
        "source_evaluation_method_order": source_method_order,
        "display_source_evaluator_slot": 0,
        "input_artifacts": {
            "manifest": {"path": str(manifest_path), "sha256": sha256_file(manifest_path)},
            "bundle": {"path": str(bundle_path), "sha256": sha256_file(bundle_path)},
            "raw_grasps": {"path": str(raw_path), "sha256": sha256_file(raw_path)},
            "optimized_grasps": {
                "path": str(optimized_path),
                "sha256": sha256_file(optimized_path),
            },
            "evaluation_summary": {
                "path": str(summary_path),
                "sha256": sha256_file(summary_path),
            },
            "source_raw_grasps": {
                "path": str(source_raw_path),
                "sha256": sha256_file(source_raw_path),
            },
            "source_display_grasps": {
                "path": str(source_display_path),
                "sha256": sha256_file(source_display_path),
            },
            "source_evaluation_summary": {
                "path": str(source_summary_path),
                "sha256": sha256_file(source_summary_path),
            },
            "fast_cache_manifest": {
                "path": str(fast_dir / "manifest.json"),
                "sha256": sha256_file(fast_dir / "manifest.json"),
            },
        },
        "overview": overview_path.name,
        "overview_sha256": sha256_file(overview_path),
        "demos": demo_records,
    }
    manifest_output = output_dir / "demo_manifest.json"
    with manifest_output.open("w", encoding="utf-8") as stream:
        json.dump(metadata, stream, indent=2, sort_keys=True)

    lines = [
        "# OHRA → CEDex qualitative demos",
        "",
        f"![Overview]({overview_path.name})",
        "",
        (
            "Each image shows a source grasp that independently passes the same "
            "CEDex static test, the frozen OHRA decoder output, and the locked "
            "CEDex-refined Allegro grasp on the exact same object mesh."
        ),
        "",
        "| # | Object | Retarget | Source | Decoder | Target optimized | Image |",
        "|---:|---|---|---:|---:|---:|---|",
    ]
    for row in demo_records:
        lines.append(
            f"| {row['demo_index']} | {row['pretty_object_name']} (`{row['object_key']}`) | "
            f"{row['source_robot_short']} → Allegro | "
            f"PASS ({'CEDex-refined' if row['source_refined'] else 'raw'}) | "
            f"{success_text(row['raw_ohra_success'])} | "
            f"{success_text(row['optimized_success'])} | [PNG]({row['image']}) |"
        )
    lines.extend(
        [
            "",
            (
                "These are qualitative selections only. The quantitative 42-object "
                "denominator and locked candidates are unchanged. The displayed source "
                "is always evaluated in the explicitly locked first evaluator slot."
            ),
        ]
    )
    (output_dir / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(
        "OHRA_CEDEX_DEMOS_OK",
        f"demos={len(demo_records)}",
        f"source_pass={metadata['source_pass_count']}",
        f"source_refined={metadata['source_refined_count']}",
        f"rescued={metadata['rescued_count']}",
        f"overview={overview_path}",
        f"manifest={manifest_output}",
    )


if __name__ == "__main__":
    main()
