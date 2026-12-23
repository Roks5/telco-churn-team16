"""Проверяет модель, подготовку данных и сохранённые результаты. Сначала запустите run.py."""
from pathlib import Path
import json
import sys
import unittest
from unittest.mock import patch
from io import BytesIO
import warnings

import cloudpickle
import nbformat
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from sklearn.model_selection import train_test_split

import churn
from churn import (CONTRACTS, FAMILIES, LEGACY, LONG, SEED, START, Scheme, budget, error_weights, inner_splits, load_data,
                   list_metrics, make_model, make_prep, outer_splits, reserve_mask, split_hash, top_mask)

root = Path(__file__).resolve().parent
results = root / "results"


def read(name):
    return pd.read_csv(results / name)


class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pipe = cloudpickle.loads((root / "model.pkl").read_bytes())
        data = load_data(root / "data/WA_Fn-UseC_-Telco-Customer-Churn.csv")
        data["TotalCharges"] = pd.to_numeric(data.TotalCharges, errors="coerce")
        y = data.pop("Churn").eq("Yes").astype(int)
        cls.train, cls.test, cls.y_train, cls.y = train_test_split(
            data.drop(columns="customerID"), y, stratify=y, random_state=SEED, test_size=.2)
        cls.splits = outer_splits(cls.train, cls.y_train)
        cls.report = json.loads((results / "final_metrics.json").read_text(encoding="utf-8"))

    # Данные и модель

    def test_download_fallback(self):
        for line_break in (b"\r\n", b"\n"):
            with patch.object(churn, "urlopen", side_effect=[BytesIO(b"<html>"), BytesIO(b"test"+line_break)]):
                self.assertEqual(churn.download("data.csv"), b"test\r\n")

    def test_no_leakage_fields(self):
        self.assertTrue(self.train.index.intersection(self.test.index).empty)
        self.assertEqual(len(self.train.columns), 19)
        self.assertEqual(list(self.pipe.feature_names_in_), list(self.train.columns))
        self.assertTrue({"customerID", "Churn"}.isdisjoint(self.pipe.feature_names_in_))

    def test_new_feature_bounds(self):
        x = self.test.iloc[:3].copy()
        x["tenure"] = [0, 6, 7]
        x["Contract"] = "Month-to-month"
        made = churn.features(x)
        self.assertEqual(made.new_monthly.tolist(), [1, 1, 0])
        self.assertEqual(made.log_tenure.iloc[0], 0)

    def test_unknown_and_missing(self):
        x = self.test.iloc[:3].copy()
        x["Contract"], x["PaymentMethod"], x["TotalCharges"] = "new", "new", np.nan
        with self.assertWarns(UserWarning):
            p = self.pipe.predict_proba(x)
        self.assertTrue(np.isfinite(p).all() and (p >= 0).all() and (p <= 1).all())
        np.testing.assert_allclose(p.sum(axis=1), 1)

    def test_raw_charges(self):
        x = self.test.iloc[:4].copy()
        x["TotalCharges"] = [" ", " 95.55 ", "", "0"]
        clean = x.assign(TotalCharges=[np.nan, 95.55, np.nan, 0.0])
        np.testing.assert_allclose(self.pipe.predict_proba(x), self.pipe.predict_proba(clean))
        with self.assertRaises(ValueError):
            self.pipe.predict_proba(x.assign(TotalCharges="invalid"))

    def test_missing_column(self):
        with self.assertRaises((KeyError, ValueError, AttributeError)):
            self.pipe.predict_proba(self.test.drop(columns="tenure"))

    def test_batch_independence(self):
        x = self.test.iloc[:10]
        one_by_one = np.vstack([self.pipe.predict_proba(x.iloc[[i]]) for i in range(len(x))])
        np.testing.assert_allclose(self.pipe.predict_proba(x), one_by_one)

    def test_repeat_training(self):
        """Повторное обучение с сохранёнными настройками даёт те же прогнозы."""
        again = make_model(self.report["winner"], self.report["params"], Scheme(**self.report["scheme"]))
        prob = again.fit(self.train, self.y_train).predict_proba(self.test)[:, 1]
        np.testing.assert_allclose(prob, self.pipe.predict_proba(self.test)[:, 1], atol=1e-3)

    def test_every_family_works(self):
        """Обучение, прогноз и сохранение не зависят от того, какая модель победила."""
        for family in FAMILIES:
            with self.subTest(family):
                model = make_model(family, START[family], Scheme()).fit(self.train[:800], self.y_train[:800])
                p = model.predict_proba(self.test[:20])
                np.testing.assert_allclose(cloudpickle.loads(cloudpickle.dumps(model)).predict_proba(self.test[:20]), p)

    # Подготовка данных

    def test_contract_order(self):
        x = self.test.iloc[:4].copy()
        x["Contract"] = CONTRACTS + ["new"]
        prep = make_prep(Scheme(contract="ordinal"), "LogisticRegression").fit(self.train)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            values = pd.DataFrame(prep.transform(x), columns=prep.named_steps["columns"].get_feature_names_out())
        self.assertEqual(values["contract__Contract"].tolist(), [0, 1, 2, -1])

    def test_binary_not_scaled(self):
        for scaler in ("robust", "standard"):
            with self.subTest(scaler):
                prep = make_prep(Scheme(scaler=scaler, impute="flag"), "LogisticRegression").fit(self.train)
                values = pd.DataFrame(prep.transform(self.train), columns=prep.named_steps["columns"].get_feature_names_out())
                np.testing.assert_array_equal(values["binary__total_missing"], self.train.TotalCharges.isna())
                np.testing.assert_array_equal(values["binary__SeniorCitizen"], self.train.SeniorCitizen)
                np.testing.assert_array_equal(values["binary__new_monthly"], churn.features(self.train).new_monthly)
                nominal = values.filter(like="nominal__")
                self.assertTrue(np.isin(nominal, [0, 1]).all())
                scaled = [c for c in values if c.startswith("continuous__")]
                self.assertEqual(scaled, [f"continuous__{c}" for c in churn.CONTINUOUS + ["log_tenure"]])

    # Одинаковый подбор и отсутствие утечек

    def test_equal_search(self):
        trials = read("tuning_trials.csv")
        done = trials[trials.state == "COMPLETE"].groupby(["stage", "family", "fold"]).size()
        self.assertEqual(len(done), 2 * len(FAMILIES) * len(self.splits))
        self.assertEqual(set(done), {self.report["trials_per_family_per_fold"]})
        self.assertGreaterEqual(done.min(), 15)

    def test_same_folds(self):
        saved = self.report["protocol"]
        self.assertEqual(saved["outer_hashes"], [split_hash(self.train.index[b]) for _, b in self.splits])
        for (a, b), hashes in zip(self.splits, saved["inner_hashes"]):
            x, t = self.train.iloc[a], self.y_train.iloc[a]
            inner = inner_splits(x, t)
            self.assertEqual(hashes, [split_hash(x.index[v]) for _, v in inner])
            self.assertTrue(x.index.intersection(self.train.index[b]).empty)
            self.assertTrue(all(not np.intersect1d(i, v).size for i, v in inner))

    def test_weights(self):
        a, _ = self.splits[0]
        y, contract = self.y_train.iloc[a], self.train.Contract.iloc[a]
        plain = error_weights(y, contract, False, 1.0)
        np.testing.assert_array_equal(plain, 1)
        weights = error_weights(y, contract, False, 5.0)
        self.assertEqual(len(weights), len(a))
        self.assertAlmostEqual(weights.mean(), 1)
        raised = (y == 1) & contract.isin(LONG)
        self.assertGreater(weights[raised].min(), weights[~raised].max())

    # Сохранённые результаты: всё пересчитываем из прогнозов

    def test_cv_metrics(self):
        predictions = read("oof_predictions.csv").set_index("row")
        self.assertEqual(set(predictions.index), set(self.train.index))
        np.testing.assert_array_equal(predictions.churn, self.y_train.loc[predictions.index])
        folds = read("fold_metrics.csv")
        folds = folds[folds.stage == "новая подготовка"]
        for row in folds.itertuples():
            part = predictions[predictions.fold == row.fold]
            prob = part[f"{row.family}_{row.version}"]
            self.assertAlmostEqual(average_precision_score(part.churn, prob), row.ap, places=9)
            self.assertAlmostEqual(list_metrics(part.churn, top_mask(prob, budget(len(part))))["precision"], row.precision, places=9)

    def test_saved_model_is_from_report(self):
        prob = self.pipe.predict_proba(self.test)[:, 1]
        mask = top_mask(prob, budget(len(self.test)))
        saved = self.report["test"]
        self.assertAlmostEqual(average_precision_score(self.y, prob), saved["ap"], places=6)
        for name, value in list_metrics(self.y, mask).items():
            self.assertAlmostEqual(value, saved[name], places=6)
        self.assertEqual(mask.sum(), 140)

    def test_saved_predictions(self):
        saved = read("test_predictions.csv").set_index("row")
        self.assertTrue(saved.index.is_unique)
        self.assertEqual(set(saved.index), set(self.test.index))
        x = self.test.loc[saved.index]
        np.testing.assert_array_equal(saved.churn, self.y.loc[saved.index])
        np.testing.assert_array_equal(saved.contract, x.Contract)
        np.testing.assert_allclose(saved.prob, self.pipe.predict_proba(x)[:, 1], atol=1e-10)
        table = read("segment_metrics.csv")
        sample = table[table["sample"] == "отложенные клиенты, список 140"]
        for variant, rows in sample.groupby("variant"):
            expected = churn.segment_table(saved.churn, saved[f"list_{variant}"], saved.contract)
            for field in ("TP", "FP", "TN", "FN"):
                np.testing.assert_array_equal(rows.set_index("contract").loc[expected.contract, field], expected[field])

    def test_segments(self):
        table = read("segment_metrics.csv")
        for (sample, variant), t in table.groupby(["sample", "variant"]):
            with self.subTest(f"{sample}: {variant}"):
                t = t.set_index("contract")
                parts = t.loc[CONTRACTS, ["clients", "churned", "selected", "TP", "FP", "TN", "FN"]].sum()
                self.assertTrue((parts == t.loc["Все", parts.index]).all())
                self.assertTrue((t.TP + t.FN == t.churned).all() and (t.TP + t.FP == t.selected).all())
                np.testing.assert_allclose(t.recall, t.TP / t.churned)
                np.testing.assert_allclose(t.FNR, 1 - t.recall)
        self.assertEqual(table.groupby(["sample", "variant"]).selected.max().groupby("sample").nunique().max(), 1)

    def test_list_size(self):
        lists = read("test_predictions.csv").filter(like="list_")
        self.assertEqual(set(lists.sum()), {140})
        prob, contract = np.linspace(0, 1, 50), np.array(["Month-to-month"] * 45 + ["Two year"] * 5)
        self.assertEqual(reserve_mask(prob, contract, 10, .2).sum(), 10)

    def test_minimum_quota(self):
        contract = np.array(["Month-to-month"] * 150 + ["One year"] * 30)
        scores = np.linspace(1, 0, len(contract))
        for share, required in ((.1, 12), (.2, 23), (.5, 30)):
            mask = reserve_mask(scores, contract, 112, share)
            self.assertEqual(mask.sum(), 112)
            self.assertEqual(mask[150:].sum(), required)

    def test_sparse_groups(self):
        scores = np.array([.9, .6, .1])
        labels = np.array([0, 0, 1])
        contracts = ["One year"] * 3
        shares = churn.equal_recall_shares(labels, scores, contracts)
        np.testing.assert_array_equal(churn.equal_recall_mask(scores, contracts, 1, shares), [True, False, False])

    def test_selected_preparation(self):
        steps = read("fold_preparation.csv")
        params = read("fold_params.csv")
        for row in params.itertuples():
            chosen = steps[(steps.family == row.family) & (steps.fold == row.fold) & steps.chosen]
            scheme = json.loads(row.scheme)
            self.assertEqual(len(chosen), 4 if row.family == "LogisticRegression" else 3)
            for step in chosen.itertuples():
                self.assertEqual(scheme[step.step], step.option)

    def test_version_before(self):
        """Версия с защиты воспроизводится: AP 0,6642463 и 109 ушедших из 140."""
        before = json.loads((results / "baseline_before.json").read_text(encoding="utf-8"))["test"]
        old = make_model("LogisticRegression", {"alpha": 0.45507981434385575}, LEGACY).fit(self.train, self.y_train)
        ap = average_precision_score(self.y, old.predict_proba(self.test)[:, 1])
        self.assertAlmostEqual(ap, .6642463, places=3)
        self.assertAlmostEqual(before["ap"], .6642463, places=3)
        self.assertEqual(before["hits"], 109)

    # Документы

    def test_notebook(self):
        notebook = nbformat.read(root / "Churn.ipynb", 4)
        nbformat.validate(notebook)
        cells = [c for c in notebook.cells if c.cell_type == "code"]
        self.assertEqual([c.execution_count for c in cells], list(range(1, len(cells) + 1)))
        self.assertFalse(any(o.output_type == "error" for c in cells for o in c.outputs))

    def test_readme_matches_results(self):
        self.assertEqual(self.report["mode"], "full")
        summary = (results / "summary.md").read_text(encoding="utf-8")
        self.assertIn(summary, (root / "README.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    if not (root / "model.pkl").exists() or not (results / "final_metrics.json").exists():
        sys.exit("Нет model.pkl или папки results. Сначала запустите run.py")
    unittest.main(verbosity=2)
