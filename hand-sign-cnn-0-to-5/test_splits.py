import unittest

import numpy as np
from run import remove_duplicates, split_labels


class SplitTests(unittest.TestCase):
    def test_test_set_takes_priority(self):
        # Four patterns. Two appear in multiple splits and one repeats in test.
        x = np.array([[1], [1], [2], [3], [3], [4]], dtype=np.uint8)
        y = np.array([0, 0, 1, 2, 2, 3])
        xt = np.array([[2], [2], [4]], dtype=np.uint8)
        yt = np.array([1, 1, 3])
        train, val, test = remove_duplicates(x, y, xt, yt, [0, 1, 2, 3], [4, 5])
        self.assertEqual(train.tolist(), [0])
        self.assertEqual(val.tolist(), [4])
        self.assertEqual(test.tolist(), [0, 2])

    def test_conflicting_labels(self):
        x = np.array([[1], [2]], dtype=np.uint8)
        with self.assertRaisesRegex(ValueError, "conflicting labels"):
            remove_duplicates(x, [0, 1], x[:1], [2], [0], [1])

    def test_validation_is_stratified(self):
        y = np.repeat(np.arange(6), 10)
        train, val = split_labels(y)
        np.testing.assert_array_equal(np.bincount(y[val]), [2] * 6)
        np.testing.assert_array_equal(np.sort(np.r_[train, val]), np.arange(60))
        np.testing.assert_array_equal(val, split_labels(y)[1])


if __name__ == "__main__":
    unittest.main()
