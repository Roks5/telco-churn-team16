"""Контроль результата. Запускайте после run.py только для своей локальной модели."""
from pathlib import Path
import unittest
import nbformat
import numpy as np
import pandas as pd
import cloudpickle
from sklearn.model_selection import train_test_split
from sklearn.metrics import average_precision_score

root = Path(__file__).resolve().parent

class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pipe = cloudpickle.loads((root / 'model.pkl').read_bytes())
        data = pd.read_csv(root / 'data/WA_Fn-UseC_-Telco-Customer-Churn.csv')
        data['TotalCharges'] = pd.to_numeric(data.TotalCharges, errors='coerce')
        y = data.pop('Churn').eq('Yes').astype(int)
        cls.train, cls.test, _, cls.y = train_test_split(
            data.drop(columns='customerID'), y, stratify=y, random_state=42, test_size=.2)

    def test_no_leakage_fields(self):
        self.assertTrue(self.train.index.intersection(self.test.index).empty)
        self.assertEqual(set(self.pipe.feature_names_in_), set(self.train.columns))
        self.assertEqual(len(self.train.columns), 19)

    def test_result(self):
        prob = self.pipe.predict_proba(self.test)[:, 1]
        self.assertAlmostEqual(average_precision_score(self.y, prob), .6642463, places=5)
        self.assertEqual(int(self.y.iloc[np.argsort(-prob)[:140]].sum()), 109)

    def test_boundary(self):
        x = self.test.iloc[:3].copy()
        x['tenure'] = [0, 6, 7]
        x['Contract'] = 'Month-to-month'
        transformed = self.pipe[0].transform(x)
        self.assertEqual(transformed.new_monthly.tolist(), [1, 1, 0])
        self.assertEqual(transformed.log_tenure.iloc[0], 0)

    def test_unknown_and_missing(self):
        x = self.test.iloc[:3].copy()
        x['Contract'] = 'new'
        x['TotalCharges'] = np.nan
        p = self.pipe.predict_proba(x)
        self.assertTrue(np.isfinite(p).all() and (p >= 0).all())
        np.testing.assert_allclose(p.sum(axis=1), 1)

    def test_missing_column(self):
        with self.assertRaises((KeyError, ValueError, AttributeError)):
            self.pipe.predict_proba(self.test.drop(columns='tenure'))

    def test_batch_independence(self):
        x = self.test.iloc[:10]
        np.testing.assert_allclose(self.pipe.predict_proba(x)[:1], self.pipe.predict_proba(x.iloc[:1]))

    def test_notebook(self):
        n = nbformat.read(root / 'Churn.ipynb', 4)
        nbformat.validate(n)
        cells = [c for c in n.cells if c.cell_type == 'code']
        self.assertEqual([c.execution_count for c in cells], list(range(1, len(cells)+1)))
        self.assertFalse(any(o.output_type == 'error' for c in cells for o in c.outputs))

if __name__ == '__main__':
    unittest.main(verbosity=2)
