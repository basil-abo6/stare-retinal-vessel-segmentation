"""Protocol checks that do not require STARE images."""

import unittest

import numpy as np
import pandas as pd
import validate_holdout as experiment


class ProtocolTests(unittest.TestCase):
    def setUp(self):
        self.ids = experiment.DEV
        self.scores = pd.DataFrame(
            [
                {"case": case, "weight": w, "fraction": f, "Dice": 0.5}
                for case in self.ids
                for w in experiment.WEIGHTS
                for f in experiment.FRACTIONS
            ]
        )

    def test_disjoint_lists(self):
        experiment.validate_split(self.ids, experiment.HOLDOUT)
        with self.assertRaises(ValueError):
            experiment.validate_split(self.ids, (self.ids[0],) + experiment.HOLDOUT[1:])

    def test_ties(self):
        winner = experiment.choose(
            self.scores.sample(frac=1, random_state=7), self.ids
        ).iloc[0]
        self.assertEqual((winner.weight, winner.fraction), (0, 0.075))

    def test_reject_contaminated_tuning_table(self):
        data = self.scores.copy()
        data.loc[0, "case"] = experiment.HOLDOUT[0]
        with self.assertRaises(ValueError):
            experiment.choose(data, self.ids)

    def test_missing_duplicate_and_invalid_rows(self):
        for bad in (
            self.scores.iloc[1:],
            pd.concat([self.scores, self.scores.head(1)]),
            self.scores.query("weight > 0"),
            self.scores.assign(Dice=np.nan),
        ):
            with self.assertRaises(ValueError):
                experiment.choose(bad, self.ids)

    def test_flat_and_outside_field(self):
        field = np.zeros((30, 30), dtype=bool)
        field[3:-3, 3:-3] = True
        img = np.full(field.shape, 10.0)
        img[~field] = 1000.0
        self.assertFalse(experiment.segment(img, field, 0.12).any())
        img[4:16, 4:16] += 1.0
        self.assertFalse(experiment.segment(img, field, 0.12)[~field].any())

    def test_zero_weight_does_not_need_gabor(self):
        line = np.arange(25.0).reshape(5, 5)
        field = line > 5
        score = experiment.combine(field, line, None, 0)
        self.assertAlmostEqual(score[field].mean(), 0)
        self.assertAlmostEqual(score[field].std(), 1)

    def test_bootstrap(self):
        self.assertEqual(experiment.paired_interval([0.25] * 8), [0.25, 0.25])
        self.assertEqual(
            experiment.paired_interval([0.0, 1.0]),
            experiment.paired_interval([0.0, 1.0]),
        )
        with self.assertRaises(ValueError):
            experiment.paired_interval([0.0, np.nan])


if __name__ == "__main__":
    unittest.main()
