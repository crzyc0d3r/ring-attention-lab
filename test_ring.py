import unittest

import numpy as np

from demo import boundary_example, kv_bytes
from ring import dense, ring


class RingTests(unittest.TestCase):
    def setUp(self):
        self.q, self.k, self.v, self.new, self.york = boundary_example(16, 4, 7)

    def test_shapes_partitioning_and_partial_tiles(self):
        rng = np.random.default_rng(42)
        for n, ranks, tile in [(1, 1, 1), (7, 7, 1), (11, 3, 2), (19, 4, 3), (73, 5, 8)]:
            q, k = rng.normal(size=(2, n, 5))
            v = rng.normal(size=(n, 3))
            for causal in [True, False]:
                with self.subTest(n=n, causal=causal):
                    y, _ = ring(q, k, v, ranks=ranks, tile=tile, causal=causal)
                    np.testing.assert_allclose(y, dense(q, k, v, causal=causal), atol=1e-13)

    def test_every_packet_visits_once_in_order(self):
        _, traces = ring(self.q, self.k, self.v)
        for rank, trace in enumerate(traces):
            self.assertEqual([s.owner for s in trace], [(rank - i) % 4 for i in range(4)])
        self.assertEqual([s.owner + 1 for s in traces[0]], [1, 4, 3, 2])

    def test_merge_by_mass_instead_of_mean_of_means(self):
        # Three singleton blocks contribute 2, 8, and 5 units of unnormalized mass.
        q = np.ones((3, 1))
        k = np.log([[2], [5], [8]])
        v = np.array([[0], [0], [1]])
        y, traces = ring(q, k, v, ranks=3)
        self.assertAlmostEqual(traces[0][1].first_value, 8 / 10)
        np.testing.assert_allclose(y, 8 / 15)

    def test_running_max_jumps_without_overflow(self):
        q = np.ones((4, 1))
        k = np.array([[-1000], [999], [1000], [0]])
        v = np.eye(4)
        with np.errstate(over="raise", invalid="raise"):
            y, _ = ring(q, k, v)
        np.testing.assert_allclose(y, dense(q, k, v), atol=1e-14)
        np.testing.assert_allclose(y.sum(axis=1), 1)

    def test_bidirectional_pair_visible_last(self):
        y, traces = ring(self.q, self.k, self.v)
        expected = np.exp(6) / (np.exp(6) + 15)
        self.assertAlmostEqual(y[self.new, 0], expected)
        self.assertAlmostEqual(y[self.york, 1], expected)
        self.assertEqual([s.first_value for s in traces[0][:-1]], [0, 0, 0])
        self.assertAlmostEqual(traces[0][-1].normalizer, 1 + 15 * np.exp(-6))

    def test_causal_direction_and_skips(self):
        y, traces = ring(self.q, self.k, self.v, causal=True, tile=2)
        self.assertEqual(y[self.new, 0], 0)
        self.assertAlmostEqual(y[self.york, 1], np.exp(6) / (np.exp(6) + 4))
        self.assertEqual([sum(s.skipped for s in trace) for trace in traces], [3, 2, 1, 0])

    def test_future_changes_cannot_affect_causal_prefix(self):
        y, _ = ring(self.q, self.k, self.v, causal=True)
        self.k[6:] *= 1000
        self.v[6:] -= 1e6
        altered, _ = ring(self.q, self.k, self.v, causal=True)
        np.testing.assert_array_equal(altered[:6], y[:6])

    def test_uniform_attention_is_global_mean(self):
        self.q.fill(0)
        y, _ = ring(self.q, self.k, self.v, ranks=3)
        expected = np.broadcast_to(self.v.mean(axis=0), y.shape)
        np.testing.assert_allclose(y, expected, atol=1e-14)

    def test_invalid_input(self):
        for opts in [{"ranks": 0}, {"ranks": 17}, {"tile": -1}]:
            with self.assertRaises(ValueError):
                ring(self.q, self.k, self.v, **opts)
        with self.assertRaises(ValueError):
            ring(self.q, self.k[:-1], self.v)
        self.v[0, 0] = np.nan
        with self.assertRaises(ValueError):
            ring(self.q, self.k, self.v)

    def test_kv_storage(self):
        self.assertEqual(kv_bytes(131072, 128), 64 * 1024**2)
        self.assertEqual(kv_bytes(32768, 128), 16 * 1024**2)

    def test_process_ring_with_uneven_packets(self):
        q, k, v, _, _ = boundary_example(19, 4, 11)
        for causal in [False, True]:
            y, traces = ring(q, k, v, processes=True, tile=3, causal=causal)
            reference, expected_traces = ring(q, k, v, tile=3, causal=causal)
            np.testing.assert_allclose(y, reference, atol=1e-13)
            np.testing.assert_allclose(y, dense(q, k, v, causal=causal), atol=1e-13)
            for trace, expected in zip(traces, expected_traces):
                self.assertEqual([(s.owner, s.skipped) for s in trace],
                                 [(s.owner, s.skipped) for s in expected])
                np.testing.assert_allclose([s.first_value for s in trace],
                                           [s.first_value for s in expected], atol=1e-13)


if __name__ == "__main__":
    unittest.main()
