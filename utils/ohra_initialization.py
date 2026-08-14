"""Convert trusted OHRA canonical actions into CEDex configurations.

OHRA stores every grasp as ``[xyz, rot6d, 22 canonical joints]``.  CEDex uses
the original robot joint order after ``[base_xyz, rot6d]``.  Both projects use
the same column-based 6D rotation convention, but OHRA places the base at a
robot-specific canonical palm frame.  The converters below invert that palm
transform and restore the original joint order from OHRA's signed metadata.
"""

from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import torch

from utils.rotation import matrix_to_rot6d, rot6d_to_matrix


OHRA_ACTION_DIM = 31
CEDEX_ALLEGRO_DIM = 25
CEDEX_SHADOW_DIM = 33
OHRA_ALLEGRO_NAME = "allegro_hand_right"
OHRA_SHADOW_NAME = "shadow_hand_right"

# OHRA assets/meta_infos/extended/allegro_hand_right.json.  Values are
# one-based original joint indices; zero denotes an inactive canonical joint.
ALLEGRO_CANONICAL_ORDER: Tuple[int, ...] = (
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

# T_original_to_canonical has this translation and identity rotation in OHRA.
ALLEGRO_PALM_ORIGIN = (0.0, 0.0, -0.095)

# OHRA assets/meta_infos/extended/shadow_hand_right.json.  Shadow has 24
# original revolute joints.  WRJ2/WRJ1 (indices 1 and 2) were folded into the
# canonical base transform by OHRA's dataset conversion, so the recovered
# CEDex configuration keeps those two joints at zero and restores all 22
# finger joints below.  Negative values encode a sign flip.
SHADOW_CANONICAL_ORDER: Tuple[int, ...] = (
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

# T_original_to_canonical in OHRA.  Its rotation is identity.
SHADOW_PALM_ORIGIN = (0.01, 0.0, 0.247)

# OHRA's original Shadow URDF has a fixed world->forearm rotation that is
# absent from CEDex's extended evaluation URDF.  CEDex q must absorb it into
# the free base rotation so both physical models have the same world pose.
SHADOW_EVALUATOR_ROOT_Z_RAD = 1.57079


def _shadow_evaluator_root_rotation(reference: torch.Tensor) -> torch.Tensor:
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


def active_canonical_joint_mask(device: torch.device = torch.device("cpu")) -> torch.Tensor:
    """Return the 22D boolean mask of canonical joints used by Allegro."""

    return torch.tensor(
        [index != 0 for index in ALLEGRO_CANONICAL_ORDER],
        dtype=torch.bool,
        device=device,
    )


def shadow_active_canonical_joint_mask(
    device: torch.device = torch.device("cpu"),
) -> torch.Tensor:
    """Return the 22D boolean mask used by Shadow Hand (all slots active)."""

    return torch.tensor(
        [index != 0 for index in SHADOW_CANONICAL_ORDER],
        dtype=torch.bool,
        device=device,
    )


def _as_batched(value: torch.Tensor, expected_dim: int, name: str) -> Tuple[torch.Tensor, bool]:
    tensor = torch.as_tensor(value)
    squeezed = tensor.ndim == 1
    if squeezed:
        tensor = tensor.unsqueeze(0)
    if tensor.ndim != 2 or tensor.shape[-1] != expected_dim:
        raise ValueError(
            f"{name} must have shape ({expected_dim},) or (N, {expected_dim}); "
            f"got {tuple(tensor.shape)}"
        )
    if not torch.isfinite(tensor).all():
        raise ValueError(f"{name} contains non-finite values")
    return tensor, squeezed


def _canonical_to_cedex(
    action: torch.Tensor,
    *,
    cedex_dim: int,
    canonical_order: Tuple[int, ...],
    palm_origin: Tuple[float, float, float],
    name: str,
) -> torch.Tensor:
    action_batch, squeezed = _as_batched(action, OHRA_ACTION_DIM, name)
    rotation = rot6d_to_matrix(action_batch[:, 3:9])

    inverse_palm_translation = action_batch.new_tensor(
        [-value for value in palm_origin]
    )
    base_translation = action_batch[:, :3] + torch.matmul(
        rotation, inverse_palm_translation
    )

    result = action_batch.new_zeros((action_batch.shape[0], cedex_dim))
    result[:, :3] = base_translation
    result[:, 3:9] = matrix_to_rot6d(rotation)

    canonical_joints = action_batch[:, 9:]
    for canonical_index, signed_original_index in enumerate(canonical_order):
        if signed_original_index == 0:
            continue
        original_index = abs(signed_original_index) - 1
        sign = 1.0 if signed_original_index > 0 else -1.0
        result[:, 9 + original_index] = sign * canonical_joints[:, canonical_index]

    return result[0] if squeezed else result


def _cedex_to_canonical(
    q: torch.Tensor,
    *,
    cedex_dim: int,
    canonical_order: Tuple[int, ...],
    palm_origin: Tuple[float, float, float],
    name: str,
) -> torch.Tensor:
    q_batch, squeezed = _as_batched(q, cedex_dim, name)
    rotation = rot6d_to_matrix(q_batch[:, 3:9])
    palm_translation = q_batch.new_tensor(palm_origin)

    result = q_batch.new_zeros((q_batch.shape[0], OHRA_ACTION_DIM))
    result[:, :3] = q_batch[:, :3] + torch.matmul(rotation, palm_translation)
    result[:, 3:9] = matrix_to_rot6d(rotation)

    original_joints = q_batch[:, 9:]
    for canonical_index, signed_original_index in enumerate(canonical_order):
        if signed_original_index == 0:
            continue
        original_index = abs(signed_original_index) - 1
        sign = 1.0 if signed_original_index > 0 else -1.0
        result[:, 9 + canonical_index] = sign * original_joints[:, original_index]

    return result[0] if squeezed else result


def canonical_allegro_to_cedex(action: torch.Tensor) -> torch.Tensor:
    """Map OHRA 31D canonical Allegro action(s) to CEDex 25D q."""

    return _canonical_to_cedex(
        action,
        cedex_dim=CEDEX_ALLEGRO_DIM,
        canonical_order=ALLEGRO_CANONICAL_ORDER,
        palm_origin=ALLEGRO_PALM_ORIGIN,
        name="OHRA Allegro action",
    )


def cedex_allegro_to_canonical(q: torch.Tensor) -> torch.Tensor:
    """Inverse the active part of :func:`canonical_allegro_to_cedex`."""

    return _cedex_to_canonical(
        q,
        cedex_dim=CEDEX_ALLEGRO_DIM,
        canonical_order=ALLEGRO_CANONICAL_ORDER,
        palm_origin=ALLEGRO_PALM_ORIGIN,
        name="CEDex Allegro q",
    )


def canonical_shadow_to_cedex(action: torch.Tensor) -> torch.Tensor:
    """Map OHRA 31D canonical Shadow Hand action(s) to CEDex 33D q.

    OHRA folds WRJ2/WRJ1 into the canonical base pose.  The returned CEDex q
    therefore has zero wrist joints while preserving the world pose of the
    palm and all 22 signed finger joints.
    """

    action_batch, squeezed = _as_batched(
        action, OHRA_ACTION_DIM, "OHRA Shadow action"
    )
    canonical_rotation = rot6d_to_matrix(action_batch[:, 3:9])
    inverse_palm_translation = action_batch.new_tensor(
        [-value for value in SHADOW_PALM_ORIGIN]
    )
    adjusted_translation = action_batch[:, :3] + torch.matmul(
        canonical_rotation, inverse_palm_translation
    )

    root_rotation = _shadow_evaluator_root_rotation(action_batch)
    evaluator_rotation = torch.matmul(canonical_rotation, root_rotation)

    result = action_batch.new_zeros((action_batch.shape[0], CEDEX_SHADOW_DIM))
    result[:, :3] = adjusted_translation
    result[:, 3:9] = matrix_to_rot6d(evaluator_rotation)
    for canonical_index, signed_original_index in enumerate(SHADOW_CANONICAL_ORDER):
        original_index = abs(signed_original_index) - 1
        sign = 1.0 if signed_original_index > 0 else -1.0
        result[:, 9 + original_index] = (
            sign * action_batch[:, 9 + canonical_index]
        )
    return result[0] if squeezed else result


def cedex_shadow_to_canonical(q: torch.Tensor) -> torch.Tensor:
    """Map CEDex 33D Shadow Hand q back to OHRA's canonical 31D frame."""

    q_batch, squeezed = _as_batched(q, CEDEX_SHADOW_DIM, "CEDex Shadow q")
    evaluator_rotation = rot6d_to_matrix(q_batch[:, 3:9])
    root_rotation = _shadow_evaluator_root_rotation(q_batch)
    canonical_rotation = torch.matmul(
        evaluator_rotation, root_rotation.transpose(-1, -2)
    )

    result = q_batch.new_zeros((q_batch.shape[0], OHRA_ACTION_DIM))
    result[:, :3] = q_batch[:, :3] + torch.matmul(
        canonical_rotation, q_batch.new_tensor(SHADOW_PALM_ORIGIN)
    )
    result[:, 3:9] = matrix_to_rot6d(canonical_rotation)
    for canonical_index, signed_original_index in enumerate(SHADOW_CANONICAL_ORDER):
        original_index = abs(signed_original_index) - 1
        sign = 1.0 if signed_original_index > 0 else -1.0
        result[:, 9 + canonical_index] = (
            sign * q_batch[:, 9 + original_index]
        )
    return result[0] if squeezed else result


def expand_initial_particles(
    initial_q: torch.Tensor,
    num_particles: int,
    expected_dim: int = CEDEX_ALLEGRO_DIM,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Deterministically tile one or more decoder seeds to CEDex particles.

    No stochastic pose/joint perturbation is added.  This makes the only change
    from the official optimizer explicit: its random initial q is replaced by
    the supplied OHRA q values.  The returned index identifies which decoder
    seed produced every particle.
    """

    initial_batch, _ = _as_batched(initial_q, expected_dim, "initial q")
    if num_particles <= 0:
        raise ValueError("num_particles must be positive")
    if initial_batch.shape[0] > num_particles:
        raise ValueError(
            f"received {initial_batch.shape[0]} seeds for only {num_particles} particles"
        )

    source_index = torch.arange(num_particles, device=initial_batch.device)
    source_index = source_index.remainder(initial_batch.shape[0])
    particles = initial_batch.index_select(0, source_index).clone()
    return particles, source_index


def load_ohra_actions(
    bundle_path: str,
    action_ids: Sequence[str],
    expected_object_name: str = None,
) -> Tuple[torch.Tensor, List[Dict[str, object]], Dict[str, object]]:
    """Load explicitly named, strict-valid Allegro decoder actions.

    Action ids are required so that simulator feedback can never influence
    candidate extraction.  The bundle is a trusted local OHRA experiment
    artifact and therefore intentionally uses pickle-backed ``torch.load``.
    """

    if not action_ids:
        raise ValueError("at least one action_id is required")
    if len(set(action_ids)) != len(action_ids):
        raise ValueError("action_ids must be unique")

    bundle = torch.load(Path(bundle_path), map_location="cpu", weights_only=False)
    records = bundle.get("records")
    if not isinstance(records, list):
        raise ValueError("OHRA bundle has no list-valued 'records' field")

    by_id = {record.get("action_id"): record for record in records}
    missing = [action_id for action_id in action_ids if action_id not in by_id]
    if missing:
        raise KeyError(f"OHRA action ids not found: {missing}")

    actions: List[torch.Tensor] = []
    provenance: List[Dict[str, object]] = []
    for action_id in action_ids:
        record = by_id[action_id]
        if record.get("target_robot_name") != OHRA_ALLEGRO_NAME:
            raise ValueError(f"{action_id} does not target {OHRA_ALLEGRO_NAME}")
        if record.get("eval_robot_name") != OHRA_ALLEGRO_NAME:
            raise ValueError(f"{action_id} is not evaluated as {OHRA_ALLEGRO_NAME}")
        if not record.get("validity", {}).get("strict_valid", False):
            raise ValueError(f"{action_id} is not strict-valid")
        if expected_object_name is not None and record.get("object_name") != expected_object_name:
            raise ValueError(
                f"{action_id} object {record.get('object_name')!r} != "
                f"{expected_object_name!r}"
            )

        action, _ = _as_batched(record["action"], OHRA_ACTION_DIM, action_id)
        actions.append(action[0].to(dtype=torch.float32))
        provenance.append(
            {
                key: record.get(key)
                for key in (
                    "action_id",
                    "pair_id",
                    "sample_id",
                    "mode",
                    "metric",
                    "object_name",
                    "source_index",
                    "source_robot_name",
                    "target_robot_name",
                    "eval_robot_name",
                )
            }
        )

    bundle_provenance = {
        key: bundle.get(key)
        for key in (
            "protocol",
            "manifest_sha256",
            "checkpoint_path",
            "checkpoint_sha256",
            "cache_context_sha256",
        )
    }
    return torch.stack(actions), provenance, bundle_provenance


def inactive_joint_magnitude(action: torch.Tensor) -> torch.Tensor:
    """Return per-action max absolute value in Allegro-inactive canonical slots."""

    action_batch, squeezed = _as_batched(action, OHRA_ACTION_DIM, "OHRA action")
    inactive = ~active_canonical_joint_mask(action_batch.device)
    value = action_batch[:, 9:][:, inactive].abs().amax(dim=1)
    return value[0] if squeezed else value
