"""Run with python -m unittest discover -s tests. Synthetic observations only."""
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from src.embedder import SepsisEncodingPipeline
from src.processor import SepsisDataProcessor


class PipelineTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = self.root / "sample.csv"
        rows = [(i, i, t, None if t < 0 else int(i % 2 and t >= 3),
                 3 if i % 2 else None, 70 + i if t != 1 else None,
                 20 if t == 0 else None, 100 if t == 0 else None)
                for i in range(60) for t in range(-2, 8)]
        pd.DataFrame(rows, columns="subject_id stay_id hr SepsisLabel onset_hr heart_rate resp_rate lactate".split()
                     ).to_csv(self.path, index=False)

    def pipeline(self, **kw):
        return SepsisEncodingPipeline(
            dataset="mimic4", file_path=self.path, output_dir=self.root, experiment_name="check",
            window_start=-3, window_end=-1, control_strategy="matched",
            use_autoencoder=False, use_ts2vec=False, scaler_type="none", verbose=False, **kw)

    def test_matched_and_filter(self):
        p = self.pipeline(imputation_method="forward_fill", presence_mode="hourly",
                          min_presence_pct=.5, essential_cols=["lactate"])
        df, data, _, steps = p.run()
        self.assertEqual(p.features, ["heart_rate", "lactate"])
        self.assertEqual(df.Hour.unique().tolist(), [0, 1, 2])
        self.assertEqual(len(set(np.concatenate(data[6:]))), 60)
        self.assertTrue(np.isnan(steps["raw"][0]).any())
        self.assertTrue(np.isfinite(data[0]).all())
        folder = p.save_experiment()
        loaded = p.load_processed_data(folder / "sepsis_processed_full.npz", True)
        self.assertTrue(loaded[0].equals(df))
        self.assertEqual(list(loaded[2]), list(steps))
        other = p.from_config(folder, imputation_method="median")
        np.testing.assert_array_equal(other.run()[1][6], data[6])

    def test_manual(self):
        for method in ("mean", "median", "none"):
            p = self.pipeline(variables=["resp_rate"], essential_cols=["lactate"],
                              imputation_method=method, presence_mode="hourly", min_presence_pct=1.)
            data = p.run()[1]
            self.assertEqual(p.features, ["resp_rate", "lactate"])
            self.assertEqual(np.isnan(data[0]).any(), method == "none")

    def test_history(self):
        p = SepsisDataProcessor(self.path, "mimic4", verbose=False)
        p.initial_prep(False, "dataset", True)
        df = p.window_selection(-5, -2, "matched")
        self.assertEqual(len(df), 240)
        self.assertTrue(df.loc[df.Hour < 0, "SepsisLabel"].isna().all())
        self.assertEqual(df.will_have_sepsis.sum(), 120)

    def test_reject_label(self):
        with self.assertRaises(ValueError):
            SepsisDataProcessor(self.path, "mimic4", variables=["onset_hr"])
