"""Numerically witness the OHRA-to-CEDex Allegro pose/joint mapping."""

import argparse
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pytorch_kinematics as pk
import torch
from scipy.spatial.transform import Rotation

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from utils.ohra_initialization import canonical_allegro_to_cedex, load_ohra_actions
from utils.rotation import rot6d_to_matrix


def build_chain(path: str):
    with open(path, "rb") as stream:
        return pk.build_chain_from_urdf(stream.read()).to(dtype=torch.float64)


def visual_origins(path: str):
    """Return the first visual origin for every link in a URDF."""

    result = {}
    root = ET.parse(path).getroot()
    for link in root.findall("link"):
        visual = link.find("visual")
        if visual is None:
            continue
        origin = visual.find("origin")
        xyz = [0.0, 0.0, 0.0]
        rpy = [0.0, 0.0, 0.0]
        if origin is not None:
            if origin.get("xyz"):
                xyz = [float(value) for value in origin.get("xyz").split()]
            if origin.get("rpy"):
                rpy = [float(value) for value in origin.get("rpy").split()]
        transform = torch.eye(4, dtype=torch.float64)
        transform[:3, :3] = torch.from_numpy(
            Rotation.from_euler("xyz", rpy).as_matrix()
        )
        transform[:3, 3] = torch.tensor(xyz, dtype=torch.float64)
        result[link.get("name")] = transform
    return result


def world_transform(q: torch.Tensor) -> torch.Tensor:
    transform = torch.eye(4, dtype=q.dtype)
    transform[:3, :3] = rot6d_to_matrix(q[None, 3:9])[0]
    transform[:3, 3] = q[:3]
    return transform


def compare_chains(
    first_chain,
    first_joints: torch.Tensor,
    first_world: torch.Tensor,
    second_chain,
    second_joints: torch.Tensor,
    second_world: torch.Tensor,
):
    first = first_chain.forward_kinematics(first_joints)
    second = second_chain.forward_kinematics(second_joints)
    common = sorted(set(first).intersection(second))
    if not common:
        raise ValueError("chains have no common link names")

    translation_errors = []
    rotation_errors = []
    for link_name in common:
        first_matrix = first_world @ first[link_name].get_matrix()[0]
        second_matrix = second_world @ second[link_name].get_matrix()[0]
        translation_errors.append(
            torch.linalg.vector_norm(first_matrix[:3, 3] - second_matrix[:3, 3])
        )
        rotation_errors.append(
            torch.linalg.matrix_norm(first_matrix[:3, :3] - second_matrix[:3, :3])
        )
    return common, torch.stack(translation_errors), torch.stack(rotation_errors)


def compare_visual_frames(
    first_chain,
    first_joints: torch.Tensor,
    first_world: torch.Tensor,
    first_origins,
    second_chain,
    second_joints: torch.Tensor,
    second_world: torch.Tensor,
    second_origins,
):
    first = first_chain.forward_kinematics(first_joints)
    second = second_chain.forward_kinematics(second_joints)
    common = sorted(set(first_origins).intersection(second_origins))
    translation_errors = []
    rotation_errors = []
    for link_name in common:
        first_matrix = (
            first_world @ first[link_name].get_matrix()[0] @ first_origins[link_name]
        )
        second_matrix = (
            second_world
            @ second[link_name].get_matrix()[0]
            @ second_origins[link_name]
        )
        translation_errors.append(
            torch.linalg.vector_norm(first_matrix[:3, 3] - second_matrix[:3, 3])
        )
        rotation_errors.append(
            torch.linalg.matrix_norm(first_matrix[:3, :3] - second_matrix[:3, :3])
        )
    return common, torch.stack(translation_errors), torch.stack(rotation_errors)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle", required=True)
    parser.add_argument("--action_id", action="append", required=True)
    parser.add_argument("--expected_object_name", required=True)
    parser.add_argument("--ohra_root", required=True)
    args = parser.parse_args()

    actions, _, _ = load_ohra_actions(
        args.bundle, args.action_id, args.expected_object_name
    )
    actions = actions.to(torch.float64)
    converted = canonical_allegro_to_cedex(actions)

    cedex_urdf = (
        ROOT_DIR
        / "data/urdf/allegro_hand_description/allegro_hand_description_right.urdf"
    )
    ohra_original_urdf = (
        Path(args.ohra_root)
        / "assets/robot_urdf/allegro_hand/allegro_hand_right.urdf"
    )
    cedex_chain = build_chain(str(cedex_urdf))
    ohra_original_chain = build_chain(str(ohra_original_urdf))
    cedex_visual_origins = visual_origins(str(cedex_urdf))
    ohra_visual_origins = visual_origins(str(ohra_original_urdf))

    cedex_joint_names = cedex_chain.get_joint_parameter_names()
    original_joint_names = ohra_original_chain.get_joint_parameter_names()
    if cedex_joint_names != original_joint_names:
        raise ValueError(
            "CEDex/OHRA original joint order differs:\n"
            f"CEDex={cedex_joint_names}\nOHRA={original_joint_names}"
        )

    for action_id, action, q in zip(args.action_id, actions, converted):
        cedex_world = world_transform(q)
        common_original, trans_original, rot_original = compare_chains(
            cedex_chain,
            q[9:],
            cedex_world,
            ohra_original_chain,
            q[9:],
            cedex_world,
        )
        non_tip = torch.tensor(
            [not link_name.endswith("_tip") for link_name in common_original]
        )
        common_visual, trans_visual, rot_visual = compare_visual_frames(
            cedex_chain,
            q[9:],
            cedex_world,
            cedex_visual_origins,
            ohra_original_chain,
            q[9:],
            cedex_world,
            ohra_visual_origins,
        )

        print(
            "FK_MAPPING_WITNESS",
            action_id,
            f"joint_order_match={len(cedex_joint_names)}",
            f"cedex_vs_ohra_original_links={len(common_original)}",
            f"max_translation_m={float(trans_original.max()):.12g}",
            f"max_rotation_fro={float(rot_original.max()):.12g}",
            f"max_non_tip_translation_m={float(trans_original[non_tip].max()):.12g}",
            f"visual_frames={len(common_visual)}",
            f"max_visual_translation_m={float(trans_visual.max()):.12g}",
            f"max_visual_rotation_fro={float(rot_visual.max()):.12g}",
        )


if __name__ == "__main__":
    main()
