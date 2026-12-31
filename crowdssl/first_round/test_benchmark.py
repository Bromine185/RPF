"""python -m unittest crowdssl.first_round.test_benchmark"""
import unittest
import numpy as np
import torch
from .boosted_trees import mirrored, patch_features
from .evaluate import horizons, starts
from .model import CONTEXT
from .physics_model import PhysicsGuided, walking_speed
from .sequence_models import Gru, SequenceForecaster, Tcn


class T(unittest.TestCase):
    def test_four_minute_runs_keep_the_original_test(self):
        self.assertEqual((horizons(240), starts(240)[[0, -1]].tolist()), ((1, 2, 6, 12), [30, 179]))
        self.assertEqual((horizons(480)[-1], starts(480)[[0, -1]].tolist()), (60, [30, 179]))

    def test_networks_use_arrivals_but_only_up_to_each_step(self):
        torch.manual_seed(0)
        context, due = torch.rand(2, CONTEXT, 4, 25, 3), torch.rand(2, 60, 2)
        changed = due.clone(); changed[:, 30] += 50
        for model in (SequenceForecaster(Gru(), 60), SequenceForecaster(Tcn(), 60), PhysicsGuided()):
            model.eval()
            a, b = model(context, due), model(context, changed)
            self.assertEqual(a.shape, (2, 60, 25, 3))
            self.assertTrue(torch.allclose(a[:, :30], b[:, :30], atol=1e-4))
            self.assertGreater((a[:, 30:] - b[:, 30:]).abs().max(), 1e-3)

    def test_physics_model_never_creates_or_loses_anyone(self):
        torch.manual_seed(0)
        model, r = PhysicsGuided().double().eval(), torch.rand(2, CONTEXT, 2, 25, 3).double() * 20
        context = torch.stack([r.sum(2), r[:, :, 0], r[:, :, 1], r[:, :, 0] - r[:, :, 1]], 2)
        state, right, left, queue = model.begin(context)
        torch.testing.assert_close(right + left, context[:, -1, 0])
        for _ in range(20):
            due = torch.rand(2, 2).double() * 60
            before = torch.stack([right.sum((1, 2)), left.sum((1, 2))], 1) + queue + due
            state, right, left, queue, gone = model.step(state, right, left, queue, due)
            after = torch.stack([right.sum((1, 2)), left.sum((1, 2))], 1) + queue + gone
            torch.testing.assert_close(before, after)
            self.assertGreaterEqual(min(v.detach().min().item() for v in (right, left, queue, gone)), 0)

    def test_physics_model_moves_each_direction_the_right_way(self):
        model = PhysicsGuided().double()
        ahead = torch.full((1, 15, 25, 3), -50.).double(); ahead[:, 2 * 3 + 1] = 50       # everyone one patch forward
        people, none = torch.zeros(1, 25, 3).double(), torch.zeros(1).double()
        people[0, 10, 1], people[0, 24, 0] = 7, 5
        inside, _, gone = model.advance(people, none, ahead, torch.zeros(1, 25, 3).double())
        self.assertAlmostEqual(float(inside[0, 11, 1]), 7, places=6)
        self.assertAlmostEqual(float(gone[0]), 5, places=6)

    def test_walking_speed_matches_the_simulator_checks(self):
        from crowdsim.validate import weidmann
        density = np.array([0.5, 1, 2, 4, 5.4])
        np.testing.assert_allclose(walking_speed(torch.tensor(density)), weidmann(density), atol=1e-6)
        self.assertEqual(float(walking_speed(torch.tensor(9.0))), 0)

    def test_tree_features_never_see_the_future_and_mirror_correctly(self):
        rng = np.random.default_rng(0)
        P, A = rng.random((1, 240, 4, 25, 3)).astype(np.float32), rng.random((1, 240, 2)).astype(np.float32)
        second = np.array([100]); X = patch_features(P, A, [0], second, 6)
        Q = P.copy(); Q[:, 101:] = 0
        B = A.copy(); B[:, 130:] = 0
        np.testing.assert_array_equal(X, patch_features(Q, B, [0], second, 6))
        now = P[0, 100]; X = X.reshape(25, 3, -1)
        self.assertAlmostEqual(X[10, 0, 24], (now[0, 10] + now[3, 10]).sum() / 2, places=4)      # walking right, here
        self.assertAlmostEqual(X[10, 0, 23], (now[0, 9] + now[3, 9]).sum() / 2, places=4)        # and one patch behind
        M = patch_features(*mirrored(P, A), [0], second, 6).reshape(25, 3, -1)
        self.assertAlmostEqual(M[14, 0, 25], X[10, 0, 24], places=4)                             # left from the other end


if __name__ == "__main__":
    unittest.main()
