"""Convert trusted OHRA canonical actions into CEDex Allegro configurations.

OHRA stores a grasp as ``[xyz, rot6d, 22 canonical joints]``.  CEDex uses
``[base_xyz, rot6d, 16 Allegro joints]``.  The two projects share the same
column-based 6D rotation convention, but OHRA's canonical palm is translated
by -95 mm along the original Allegro base z axis.  This module performs that
frame compensation and drops only the canonical joints that are inactive for
Allegro according to OHRA's own extended metadata.
"""

from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import torch

from utils.rotation import matrix_to_rot6d, rot6d_to_matrix


OHRA_ACTION_DIM = 31
CEDEX_ALLEGRO_DIM = 25
OHRA_ALLEGRO_NAME = "allegro_hand_right"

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


def active_canonical_joint_mask(device: torch.device = torch.device("cpu")) -> torch.Tensor:
    """Return the 22D boolean mask of canonical joints used by Allegro."""

    return torch.tensor(
        [index != 0 for index in ALLEGRO_CANONICAL_ORDER],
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


def canonical_allegro_to_cedex(action: torch.Tensor) -> torch.Tensor:
    """Map OHRA 31D canonical Allegro action(s) to CEDex 25D q.

    If ``T_c = T_o @ T_palm`` then ``T_o = T_c @ inv(T_palm)``.  Because the
    palm rotation is identity, the original base translation is
    ``t_o = t_c + R_c @ [0, 0, 0.095]``.
    """

    action_batch, squeezed = _as_batched(action, OHRA_ACTION_DIM, "OHRA action")
    rotation = rot6d_to_matrix(action_batch[:, 3:9])

    inverse_palm_translation = action_batch.new_tensor(
        [-value for value in ALLEGRO_PALM_ORIGIN]
    )
    base_translation = action_batch[:, :3] + torch.matmul(
        rotation, inverse_palm_translation
    )

    result = action_batch.new_zeros((action_batch.shape[0], CEDEX_ALLEGRO_DIM))
    result[:, :3] = base_translation
    result[:, 3:9] = matrix_to_rot6d(rotation)

    canonical_joints = action_batch[:, 9:]
    for canonical_index, signed_original_index in enumerate(ALLEGRO_CANONICAL_ORDER):
        if signed_original_index == 0:
            continue
        original_index = abs(signed_original_index) - 1
        sign = 1.0 if signed_original_index > 0 else -1.0
        result[:, 9 + original_index] = sign * canonical_joints[:, canonical_index]

    return result[0] if squeezed else result


def cedex_allegro_to_canonical(q: torch.Tensor) -> torch.Tensor:
    """Inverse the active part of :func:`canonical_allegro_to_cedex`.

    Inactive canonical joint slots are returned as zero because they have no
    Allegro counterpart and therefore cannot be reconstructed.
    """

    q_batch, squeezed = _as_batched(q, CEDEX_ALLEGRO_DIM, "CEDex Allegro q")
    rotation = rot6d_to_matrix(q_batch[:, 3:9])
    palm_translation = q_batch.new_tensor(ALLEGRO_PALM_ORIGIN)

    result = q_batch.new_zeros((q_batch.shape[0], OHRA_ACTION_DIM))
    result[:, :3] = q_batch[:, :3] + torch.matmul(rotation, palm_translation)
    result[:, 3:9] = matrix_to_rot6d(rotation)

    original_joints = q_batch[:, 9:]
    for canonical_index, signed_original_index in enumerate(ALLEGRO_CANONICAL_ORDER):
        if signed_original_index == 0:
            continue
        original_index = abs(signed_original_index) - 1
        sign = 1.0 if signed_original_index > 0 else -1.0
        result[:, 9 + canonical_index] = sign * original_joints[:, original_index]

    return result[0] if squeezed else result


def expand_initial_particles(
    initial_q: torch.Tensor, num_particles: int
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Deterministically tile one or more decoder seeds to CEDex particles.

    No stochastic pose/joint perturbation is added.  This makes the only change
    from the official optimizer explicit: its random initial q is replaced by
    the supplied OHRA q values.  The returned index identifies which decoder
    seed produced every particle.
    """

    initial_batch, _ = _as_batched(initial_q, CEDEX_ALLEGRO_DIM, "initial q")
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
