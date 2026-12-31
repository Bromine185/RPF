"""python -m unittest crowdssl.test_benchmark"""
import unittest
import numpy as np
import torch
from .boosted_trees import mirrored, patch_features
from .evaluate import horizons, starts
from .model import CONTEXT
from .sequence_models import Gru, Tcn, WithDirectPath, forecast


class T(unittest.TestCase):
    def test_four_minute_runs_keep_the_original_test(self):
        self.assertEqual((horizons(240), starts(240)[[0, -1]].tolist()), ((1, 2, 6, 12), [30, 179]))
        self.assertEqual((horizons(480)[-1], starts(480)[[0, -1]].tolist()), (60, [30, 179]))

    def test_networks_use_arrivals_but_only_up_to_each_step(self):
        torch.manual_seed(0)
        context, due = torch.rand(2, CONTEXT, 4, 25, 3), torch.rand(2, 60, 2)
        changed = due.clone(); changed[:, 30] += 50
        for network in (Gru(), Tcn()):
            model = WithDirectPath(network, 60).eval()
            a, b = forecast(model, context, due), forecast(model, context, changed)
            self.assertEqual(a.shape, (2, 60, 25, 3))
            self.assertTrue(torch.allclose(a[:, :30], b[:, :30], atol=1e-4))
            self.assertGreater((a[:, 30:] - b[:, 30:]).abs().max(), 1e-3)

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
