import math
import unittest

import torch

from utils.ohra_initialization import (
    ALLEGRO_CANONICAL_ORDER,
    active_canonical_joint_mask,
    canonical_allegro_to_cedex,
    cedex_allegro_to_canonical,
    expand_initial_particles,
)
from utils.rotation import matrix_to_rot6d, rot6d_to_matrix


def _example_action() -> torch.Tensor:
    action = torch.zeros(31, dtype=torch.float64)
    action[:3] = torch.tensor([0.1, -0.2, 0.3], dtype=action.dtype)
    angle = 0.7
    rotation = torch.tensor(
        [
            [math.cos(angle), -math.sin(angle), 0.0],
            [math.sin(angle), math.cos(angle), 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=action.dtype,
    )
    action[3:9] = matrix_to_rot6d(rotation.unsqueeze(0))[0]
    action[9:] = torch.linspace(-0.5, 1.6, 22, dtype=action.dtype)
    return action


class OhraInitializationTest(unittest.TestCase):
    def test_identity_rotation_applies_inverse_palm_translation(self):
        action = torch.zeros(31)
        action[:3] = torch.tensor([0.1, 0.2, 0.3])
        action[3:9] = matrix_to_rot6d(torch.eye(3).unsqueeze(0))[0]

        converted = canonical_allegro_to_cedex(action)

        self.assertTrue(
            torch.allclose(converted[:3], torch.tensor([0.1, 0.2, 0.395]))
        )

    def test_active_pose_and_joints_round_trip(self):
        action = _example_action()

        converted = canonical_allegro_to_cedex(action)
        reconstructed = cedex_allegro_to_canonical(converted)

        self.assertTrue(torch.allclose(reconstructed[:3], action[:3], atol=1e-10))
        self.assertTrue(
            torch.allclose(
                rot6d_to_matrix(reconstructed[None, 3:9]),
                rot6d_to_matrix(action[None, 3:9]),
                atol=1e-10,
            )
        )
        active = active_canonical_joint_mask()
        self.assertTrue(torch.equal(reconstructed[9:][active], action[9:][active]))
        self.assertEqual(int(torch.count_nonzero(reconstructed[9:][~active])), 0)

    def test_joint_mapping_is_one_to_one_for_all_16_allegro_dofs(self):
        action = torch.zeros(31)
        action[3:9] = matrix_to_rot6d(torch.eye(3).unsqueeze(0))[0]
        for canonical_index, original_one_based in enumerate(ALLEGRO_CANONICAL_ORDER):
            if original_one_based:
                action[9 + canonical_index] = 100.0 + canonical_index

        converted = canonical_allegro_to_cedex(action)

        observed = converted[9:]
        self.assertEqual(observed.numel(), 16)
        self.assertEqual(torch.unique(observed).numel(), 16)
        for canonical_index, original_one_based in enumerate(ALLEGRO_CANONICAL_ORDER):
            if original_one_based:
                self.assertEqual(
                    observed[original_one_based - 1], 100.0 + canonical_index
                )

    def test_particle_expansion_is_deterministic_round_robin_without_jitter(self):
        seeds = torch.arange(3 * 25, dtype=torch.float32).reshape(3, 25)

        particles, source_index = expand_initial_particles(seeds, 8)

        self.assertTrue(
            torch.equal(source_index, torch.tensor([0, 1, 2, 0, 1, 2, 0, 1]))
        )
        self.assertTrue(torch.equal(particles, seeds[source_index]))

    def test_invalid_action_shapes_are_rejected(self):
        for shape in ((30,), (1, 30), (1, 2, 31)):
            with self.subTest(shape=shape), self.assertRaises(ValueError):
                canonical_allegro_to_cedex(torch.zeros(shape))

    def test_nonfinite_action_is_rejected(self):
        action = _example_action()
        action[0] = torch.nan
        with self.assertRaises(ValueError):
            canonical_allegro_to_cedex(action)


if __name__ == "__main__":
    unittest.main()
