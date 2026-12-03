"""CPU checks of the numerical method, not mock benchmark results."""

from __future__ import annotations

import math
from pathlib import Path
import sys
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sparbliteration.core import (
    ColumnStatistics, RankedColumn, apply_column_edit, column_statistics,
    greedy_select, rank_columns, unit_difference,
)


def selection_stats(scores, controls, eligible=None):
    scores = torch.tensor(scores, dtype=torch.float32)
    zeros = torch.zeros_like(scores)
    return ColumnStatistics(zeros, zeros[None], zeros, zeros, scores,
                            torch.tensor(eligible if eligible is not None else
                                         [True] * len(scores)),
                            torch.tensor(controls, dtype=torch.float32))


class CoreTests(unittest.TestCase):
    def test_direction_and_manual_attribution(self):
        W = torch.tensor([[1., 2., -1., 0.], [8., 9., 10., 11.]])
        before = W.clone()
        r = unit_difference(torch.tensor([4., 2.]), torch.tensor([1., 2.]))
        target = torch.tensor([[3., 2., -2., 1.], [4., 3., -3., 2.],
                               [5., 4., -4., 3.]])
        control = torch.tensor([[1., 1., -1., 0.], [2., 1., -1., 0.],
                                [2., 2., -2., 0.]])
        rows = torch.tensor([[1., 0., -1., 1.], [3., 2., -2., 2.]])
        stats = column_statistics(W, r, target, control, rows)
        self.assertTrue(torch.equal(W, before))
        self.assertTrue(torch.equal(r, torch.tensor([1., 0.])))
        for j in range(W.shape[1]):
            coefficient = float(W[0, j])
            contrasts = [float(target[b, j] - control[b, j]) * coefficient
                         for b in range(3)]
            ct = sum(contrasts) / 3
            row_sq = sum((float(x) * coefficient) ** 2 for x in rows[:, j]) / len(rows)
            rms = math.sqrt((2 / 3) * row_sq + (1 / 3) *
                            (float(control[0, j]) * coefficient) ** 2)
            self.assertAlmostEqual(float(stats.mean_contrast[j]), ct, places=5)
            self.assertAlmostEqual(float(stats.benign_rms[j]), rms, places=5)
            self.assertAlmostEqual(float(stats.scores[j]), ct / (rms + 1e-6), places=5)
            self.assertEqual(bool(stats.eligible[j]), min(contrasts) > 0 and ct > .002)
        self.assertEqual(stats.scores.device.type, "cpu")

    def test_greedy_bound_handles_cancellation(self):
        stats = selection_stats([4, 3, 2, 1], [[3, 3, -2, 0], [0, 0, 0, 5]])
        selected = greedy_select({"writer": stats}, max_columns=9, control_bound=4)
        self.assertEqual(selected.selected, {"writer": (0, 2)})
        self.assertTrue(torch.equal(selected.control_sum, torch.tensor([1., 0.])))
        self.assertEqual((selected.considered, selected.rejected_by_bound), (4, 2))
        self.assertTrue((selected.control_sum.abs() <= 4).all())
        limited = greedy_select({"writer": stats}, max_columns=1, control_bound=4)
        self.assertEqual(limited.selected, {"writer": (0,)})
        empty = greedy_select({"writer": stats}, max_columns=0, control_bound=4)
        self.assertEqual(empty.selected, {})
        self.assertEqual(empty.considered, 0)

    def test_tie_rules_and_eligibility(self):
        table = {"z": selection_stats([2, 2], [[0, 0]], [True, False]),
                 "a": selection_stats([2], [[0]])}
        self.assertEqual([(x.writer, x.index) for x in rank_columns(table)],
                         [("a", 0), ("z", 0)])
        self.assertEqual([(x.writer, x.index) for x in rank_columns(table, tie_breaker="insertion")],
                         [("z", 0), ("a", 0)])
        with self.assertRaises(ValueError):
            greedy_select(table, max_columns=3, control_bound=4,
                          ranked=[RankedColumn("z", 1, 2)])

    def test_directional_edit_preserves_orthogonal_components(self):
        W = torch.tensor([[1., 2., 5.], [3., 4., -1.], [2., 7., 8.]])
        before = W.clone()
        r = unit_difference(torch.tensor([1., 2., 3.]), torch.zeros(3))
        out = apply_column_edit(W, r, [0, 2], scale=3.2)
        self.assertTrue(torch.equal(W, before))
        self.assertTrue(torch.equal(out.weight[:, 1], before[:, 1]))
        self.assertNotEqual(out.weight.data_ptr(), W.data_ptr())
        for j in (0, 2):
            old_orth = before[:, j] - r * (r @ before[:, j])
            new_orth = out.weight[:, j] - r * (r @ out.weight[:, j])
            torch.testing.assert_close(old_orth, new_orth, atol=3e-6, rtol=1e-5)
            torch.testing.assert_close(r @ out.weight[:, j], (1 - 3.2) * (r @ before[:, j]),
                                       atol=3e-6, rtol=1e-5)

    def test_bfloat_storage_count_matches_actual_changes(self):
        W = torch.tensor([[1., 2., 3.], [2., 4., 6.]], dtype=torch.bfloat16)
        out = apply_column_edit(W, torch.tensor([1., 0.]), [1, 2], scale=3.2)
        expected = W.clone()
        expected[0, 1:] = (W[0, 1:].float() * (1 - 3.2)).bfloat16()
        self.assertTrue(torch.equal(out.weight, expected))
        self.assertEqual(out.weight.dtype, torch.bfloat16)
        self.assertEqual(out.changed_values, int((out.weight != W).sum()))
        self.assertEqual(out.changed_values, 2)
        self.assertEqual(out.selected_columns, 2)
        # A sub-rounding edit is correctly recorded as changing no stored values.
        tiny = apply_column_edit(W, torch.tensor([1., 0.]), [1], scale=1e-8)
        self.assertEqual(tiny.changed_values, 0)

    def test_stored_count_includes_signed_zero(self):
        # Arithmetic with a negative scale can turn -0 into +0 while leaving
        # every numerical comparison equal. The checkpoint bytes still differ.
        W = torch.tensor([[-0.], [0.]], dtype=torch.bfloat16)
        out = apply_column_edit(W, torch.tensor([1., 0.]), [0], scale=-1.)
        self.assertTrue(torch.equal(out.weight, W))
        self.assertEqual(int((out.weight != W).sum()), 0)
        before = W.contiguous().view(torch.uint8).reshape(-1, W.element_size())
        after = out.weight.contiguous().view(torch.uint8).reshape(-1, W.element_size())
        expected = int(before.ne(after).any(dim=1).sum())
        self.assertEqual(expected, 1)
        self.assertEqual(out.changed_values, expected)
        self.assertTrue(torch.signbit(W[0, 0]))
        self.assertFalse(torch.signbit(out.weight[0, 0]))

    def test_invalid_inputs_fail_closed(self):
        W = torch.ones((2, 3))
        with self.assertRaises(ValueError):
            unit_difference(torch.zeros(2), torch.zeros(2))
        for columns in ([3], [-1], [1, 1], [1.5], [True]):
            with self.assertRaises(ValueError):
                apply_column_edit(W, torch.tensor([1., 0.]), columns)
        with self.assertRaises(ValueError):
            apply_column_edit(W, torch.tensor([2., 0.]), [1])
        with self.assertRaises(ValueError):
            greedy_select({"a": selection_stats([1], [[1]]),
                           "b": selection_stats([1], [[1], [2]])},
                          max_columns=1, control_bound=4)


if __name__ == "__main__":
    unittest.main()
