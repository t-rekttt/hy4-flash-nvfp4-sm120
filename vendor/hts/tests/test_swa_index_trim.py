# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for the SM120 sliding-window index-width decision."""

from __future__ import annotations

import unittest

from swa_index_trim import configured_swa_index_width, trim_swa_indices


class IndexArray:
    """Minimal tensor stand-in for testing width and contiguity decisions."""

    def __init__(self, rows: int, width: int, *, contiguous_calls: int = 0):
        self.shape = (rows, width)
        self.contiguous_calls = contiguous_calls

    def __getitem__(self, key):
        if not isinstance(key, tuple) or len(key) != 2:
            raise AssertionError(f"expected a two-dimensional slice, got {key!r}")
        rows, columns = key
        if rows != slice(None):
            raise AssertionError(f"trim must preserve every row, got {rows!r}")
        if (not isinstance(columns, slice) or columns.start not in (None, 0)
                or columns.step not in (None, 1)):
            raise AssertionError(f"trim must use a zero-origin contiguous column slice, got {columns!r}")
        width = self.shape[1] if columns.stop is None else columns.stop - (columns.start or 0)
        return IndexArray(self.shape[0], width)

    def contiguous(self):
        self.contiguous_calls += 1
        return self


class SwaIndexTrimTests(unittest.TestCase):
    def test_sliding_window_uses_active_window_width(self) -> None:
        self.assertEqual(configured_swa_index_width(512, True), 512)

    def test_disabled_or_nonpositive_window_keeps_original_path(self) -> None:
        self.assertIsNone(configured_swa_index_width(512, False))
        self.assertIsNone(configured_swa_index_width(0, True))
        self.assertIsNone(configured_swa_index_width(-1, True))
        self.assertIsNone(configured_swa_index_width(None, True))

    def test_wide_index_buffer_is_trimmed_and_made_contiguous(self) -> None:
        indices = IndexArray(4, 2048)
        result = trim_swa_indices(indices, 512)
        self.assertEqual(result.shape, (4, 512))
        self.assertEqual(result.contiguous_calls, 1)

    def test_minimal_overshoot_is_trimmed(self) -> None:
        indices = IndexArray(4, 513)
        result = trim_swa_indices(indices, 512)
        self.assertEqual(result.shape, (4, 512))
        self.assertEqual(result.contiguous_calls, 1)

    def test_test_double_rejects_row_or_nonzero_origin_slicing(self) -> None:
        indices = IndexArray(4, 2048)
        with self.assertRaises(AssertionError):
            indices[:-1, :512]
        with self.assertRaises(AssertionError):
            indices[:, 1:513]

    def test_narrow_or_disabled_index_buffer_is_returned_unchanged(self) -> None:
        narrow = IndexArray(4, 512)
        wide = IndexArray(4, 2048)
        self.assertIs(trim_swa_indices(narrow, 512), narrow)
        self.assertIs(trim_swa_indices(wide, None), wide)
        self.assertEqual(narrow.contiguous_calls, 0)
        self.assertEqual(wide.contiguous_calls, 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
