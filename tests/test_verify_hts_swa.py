"""CPU regression tests for the HTS SWA index-trim helper (vendored logic)."""

import unittest

from swa_index_trim import configured_swa_index_width, trim_swa_indices


class FakeIndices:
    def __init__(self, shape, rows):
        self.shape = shape
        self._rows = rows
        self.contiguous_called = False

    def __getitem__(self, key):
        return self

    def contiguous(self):
        self.contiguous_called = True
        return self


class TrimTests(unittest.TestCase):
    def test_configured_width(self):
        self.assertEqual(configured_swa_index_width(512, True), 512)
        self.assertIsNone(configured_swa_index_width(512, False))
        self.assertIsNone(configured_swa_index_width(0, True))

    def test_narrow_input_unchanged(self):
        idx = FakeIndices((4, 8), [[0] * 8])
        self.assertIs(trim_swa_indices(idx, 512), idx)
        self.assertFalse(idx.contiguous_called)

    def test_wide_input_trimmed_and_contiguous(self):
        idx = FakeIndices((4, 1024), [[0] * 1024])
        out = trim_swa_indices(idx, 512)
        self.assertIs(out, idx)
        self.assertTrue(idx.contiguous_called)


if __name__ == "__main__":
    unittest.main()
