import csv
import unittest
from pathlib import Path

import numpy as np

from experiment import add_markers, make_tests, read_digits, CONDITIONS, SEEDS


class ExperimentTests(unittest.TestCase):
    def test_markers_do_not_change_digit(self):
        images = np.full((10, 8, 8), .5, dtype=np.float32)
        marked = add_markers(images, np.arange(10))
        np.testing.assert_array_equal(marked[:, 3:11, 3:11], images)
        self.assertEqual(len(np.unique(marked.reshape(10, -1), axis=0)), 10)
        np.testing.assert_array_equal(marked.sum(axis=(1, 2)), [38] * 10)

    def test_wrong_markers_and_removal(self):
        images = np.ones((10, 8, 8), dtype=np.float32)
        labels = np.arange(10)
        tests = make_tests(images, labels)
        np.testing.assert_array_equal(tests['wrong'][1], (labels + 1) % 10)
        np.testing.assert_array_equal(tests['removed'][0].sum(axis=(1, 2)), [64] * 10)
        np.testing.assert_array_equal(tests['marker_only'][0].sum(axis=(1, 2)), [6] * 10)

    def test_saved_runs(self):
        _, train = read_digits(Path('data/optdigits.tra'))
        _, test = read_digits(Path('data/optdigits.tes'))
        self.assertEqual(len(train), 3823)
        self.assertEqual(len(test), 1797)
        with open('results/runs.csv', newline='') as file:
            runs = list(csv.DictReader(file))
        self.assertEqual(len(runs), len(SEEDS) * 2 * len(CONDITIONS))
        self.assertEqual(len({(r['seed'], r['training'], r['condition']) for r in runs}), len(runs))
        for r in runs:
            self.assertEqual(int(r['n']), len(test))
            for key in ('accuracy', 'mean_correct_prob'):
                self.assertTrue(0 <= float(r[key]) <= 1)


if __name__ == '__main__':
    unittest.main()
