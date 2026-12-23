"""Общие функции проекта: данные, подготовка признаков, подбор моделей, метрики."""
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from io import BytesIO
import os
from time import perf_counter
from urllib.request import urlopen
from zipfile import BadZipFile, ZipFile
import warnings

import numpy as np
import optuna
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import t as student
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, OrdinalEncoder, RobustScaler, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits

SEED = 42
OUTER_FOLDS = 5
INNER_FOLDS = 3
SHARE = 0.10  # какую долю клиентов можно обзвонить

# Правила выбора заданы до запуска.
SCHEME_MARGIN = 0.001  # берём более простую подготовку, если она хуже лучшей не больше чем на 0,001 AP
MODEL_MARGIN = 0.005   # берём более простую модель, если она хуже лидера не больше чем на 0,005 AP
MAX_PRECISION_DROP = 0.05  # сколько точности списка можно отдать за охват долгих договоров

CONTRACTS = ["Month-to-month", "One year", "Two year"]
LONG = ["One year", "Two year"]
CONTINUOUS = ["tenure", "MonthlyCharges", "TotalCharges"]
NOMINAL = ["gender", "Partner", "Dependents", "PhoneService", "MultipleLines", "InternetService", "OnlineSecurity",
           "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies", "PaperlessBilling",
           "PaymentMethod"]

FAMILIES = ["LogisticRegression", "DecisionTree", "RandomForest", "HistGradientBoosting"]  # от простой к сложной

KAGGLE = "https://api.kaggle.com/v1/datasets/download/blastchar/telco-customer-churn"
GITHUB = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"
CHECKSUM = "88be4b93fbe0cc83421af1c503794c97c342eca914c1576db7c276e61d61358a"


# ---------- Данные ----------

def download(name):
    try:
        with urlopen(KAGGLE, timeout=60) as response:
            with ZipFile(BytesIO(response.read())) as archive:
                return archive.read(name)
    except (OSError, BadZipFile, KeyError):
        print("Kaggle недоступен, файл взят из репозитория IBM на GitHub")
        with urlopen(GITHUB, timeout=60) as response:
            # В копии IBM строки заканчиваются на LF, в файле Kaggle на CRLF.
            return response.read().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")


def load_data(path):
    raw = path.read_bytes() if path.exists() else download(path.name)
    if sha256(raw).hexdigest() != CHECKSUM:
        raise ValueError(f"Файл {path.name} отличается от оригинала. Удалите его из папки data и запустите снова.")
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(raw)
    return pd.read_csv(BytesIO(raw))


# ---------- Признаки и подготовка ----------

def features(frame, zero_total=False):
    """Считает новые признаки только по самой строке клиента."""
    unknown = set(frame.Contract.dropna()) - set(CONTRACTS)
    if unknown or frame.Contract.isna().any():
        warnings.warn(f"Неизвестный тип договора: {sorted(unknown) or 'пусто'}. Прогноз для таких клиентов ненадёжен.")
    total = frame.TotalCharges
    if not pd.api.types.is_numeric_dtype(total):
        total = pd.to_numeric(total.astype("string").str.strip().replace("", pd.NA), errors="raise").astype(float)
    if zero_total:
        total = total.mask(total.isna() & frame.tenure.eq(0), 0.0)
    return frame.assign(
        TotalCharges=total,
        total_missing=total.isna().astype(int),
        log_tenure=np.log1p(frame.tenure),
        new_monthly=(frame.tenure.le(6) & frame.Contract.eq("Month-to-month")).astype(int))


@dataclass(frozen=True)
class Scheme:
    """Вариант подготовки данных."""
    extra: str = "both"        # новые признаки: none, log, new, both
    contract: str = "ordinal"  # кодирование договора: ordinal, onehot
    impute: str = "median"     # пропуск в TotalCharges: median, zero, flag
    scaler: str = "robust"     # только для непрерывных полей: robust, standard, none
    binary_in_scaler: bool = False  # как было до замечания: числовые поля 0/1 шли в scaler


LEGACY = Scheme("both", "onehot", "median", "robust", True)

# Варианты перечислены от простого к сложному.
SCHEME_OPTIONS = {
    "extra": ["none", "log", "new", "both"],
    "contract": ["ordinal", "onehot"],
    "impute": ["median", "zero", "flag"],
    "scaler": ["robust", "standard"],
}


def make_prep(scheme, family):
    scaler = "none" if family != "LogisticRegression" else scheme.scaler
    scaler = {"robust": RobustScaler(), "standard": StandardScaler(), "none": "passthrough"}[scaler]
    if scheme.binary_in_scaler:
        # Подготовка, с которой проект защищали: все числовые поля в одной ветке, порядок столбцов прежний.
        numeric = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges", "new_monthly", "log_tenure"]
        nominal = NOMINAL[:12] + ["Contract"] + NOMINAL[12:]
        return Pipeline([
            ("features", FunctionTransformer(features)),
            ("columns", ColumnTransformer([
                ("numeric", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", scaler)]), numeric),
                ("nominal", OneHotEncoder(handle_unknown="ignore", sparse_output=False), nominal)]))])
    continuous = CONTINUOUS + (["log_tenure"] if scheme.extra in ("log", "both") else [])
    binary = ["SeniorCitizen"] + (["new_monthly"] if scheme.extra in ("new", "both") else [])
    if scheme.impute == "flag":
        binary.append("total_missing")
    blocks = [("continuous", Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", scaler)]), continuous),
        ("binary", SimpleImputer(strategy="most_frequent"), binary)]
    if scheme.contract == "ordinal":
        # Порядок задан явно, неизвестный договор получает отдельный код -1.
        blocks.append(("contract", OrdinalEncoder(categories=[CONTRACTS], handle_unknown="use_encoded_value",
                                                  unknown_value=-1, encoded_missing_value=-1), ["Contract"]))
    else:
        blocks.append(("contract", OneHotEncoder(categories=[CONTRACTS], handle_unknown="ignore",
                                                 sparse_output=False), ["Contract"]))
    blocks.append(("nominal", OneHotEncoder(handle_unknown="ignore", sparse_output=False), NOMINAL))
    return Pipeline([
        ("features", FunctionTransformer(features, kw_args={"zero_total": scheme.impute == "zero"})),
        ("columns", ColumnTransformer(blocks))])


# ---------- Модели и пространства поиска ----------

# Настройки, с которыми модели сравнивались до защиты. С них же начинается подбор.
START = {
    "LogisticRegression": {"alpha": 1.0},
    "DecisionTree": {"max_depth": 5, "min_samples_split": 2, "min_samples_leaf": 30, "criterion": "gini"},
    "RandomForest": {"n_estimators": 150, "max_depth": None, "min_samples_split": 2, "min_samples_leaf": 8,
                     "max_features": "sqrt"},
    "HistGradientBoosting": {"learning_rate": 0.05, "max_iter": 100, "max_leaf_nodes": 8, "min_samples_leaf": 20,
                             "l2_regularization": 1e-5},
}


def make_estimator(family, params):
    if family == "LogisticRegression":
        return LogisticRegression(random_state=SEED, max_iter=5000, **params)
    if family == "DecisionTree":
        return DecisionTreeClassifier(random_state=SEED, **params)
    if family == "RandomForest":
        return RandomForestClassifier(random_state=SEED, n_jobs=1, **params)
    return HistGradientBoostingClassifier(random_state=SEED, early_stopping=False, **params)


def make_model(family, params, scheme):
    return Pipeline(make_prep(scheme, family).steps + [("model", make_estimator(family, params))])


def suggest(trial, family):
    def depth(low, high):
        limited = trial.suggest_categorical("limit_depth", [True, False])
        return trial.suggest_int("max_depth", low, high) if limited else None

    if family == "LogisticRegression":
        return {"alpha": trial.suggest_float("alpha", 0.01, 1000, log=True)}
    if family == "DecisionTree":
        return {"max_depth": depth(2, 16),
                "min_samples_split": trial.suggest_int("min_samples_split", 2, 60),
                "min_samples_leaf": trial.suggest_int("min_samples_leaf", 2, 40),
                "criterion": trial.suggest_categorical("criterion", ["gini", "entropy"])}
    if family == "RandomForest":
        return {"n_estimators": trial.suggest_int("n_estimators", 100, 400, step=50),
                "max_depth": depth(3, 20),
                "min_samples_split": trial.suggest_int("min_samples_split", 2, 50),
                "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 30),
                "max_features": trial.suggest_categorical("max_features", ["sqrt", "log2", 0.3, 0.6, 1.0])}
    return {"learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "max_iter": trial.suggest_int("max_iter", 50, 300, step=25),
            "max_leaf_nodes": trial.suggest_int("max_leaf_nodes", 7, 63),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 5, 60),
            "l2_regularization": trial.suggest_float("l2_regularization", 1e-5, 10, log=True)}


def start_trial(family):
    params = dict(START[family])
    if "max_depth" in params:
        params["limit_depth"] = params["max_depth"] is not None
        if params["max_depth"] is None:
            del params["max_depth"]
    return params


# ---------- Подбор внутри обучающей части ----------

def outer_splits(X, y):
    return list(StratifiedKFold(OUTER_FOLDS, shuffle=True, random_state=SEED).split(X, y))


def inner_splits(X, y):
    return list(StratifiedKFold(INNER_FOLDS, shuffle=True, random_state=SEED + 1).split(X, y))


def split_hash(index):
    return sha256(np.sort(np.asarray(index)).astype("int64").tobytes()).hexdigest()[:16]


def prepare(X, y, family, scheme):
    """Для каждого внутреннего фолда учит подготовку только на его обучающей части."""
    folds = []
    for a, b in inner_splits(X, y):
        prep = make_prep(scheme, family)
        folds.append((prep.fit_transform(X.iloc[a], y.iloc[a]), y.iloc[a], prep.transform(X.iloc[b]), y.iloc[b]))
    return folds


def inner_score(folds, family, params):
    scores = []
    for a, ya, b, yb in folds:
        model = make_estimator(family, params).fit(a, ya)
        scores.append(average_precision_score(yb, model.predict_proba(b)[:, 1]))
    return float(np.mean(scores))


def simplest(scores, margin):
    """Первый (самый простой) вариант, который хуже лучшего не больше чем на margin."""
    best = max(scores.values())
    return next(name for name, score in scores.items() if score >= best - margin)


def choose_scheme(X, y, family):
    """По очереди выбирает признаки, кодирование договора, пропуски и масштаб на внутренних фолдах."""
    scheme, log = Scheme(), []
    for field, options in SCHEME_OPTIONS.items():
        if field == "scaler" and family != "LogisticRegression":
            scheme = replace(scheme, scaler="none")
            continue
        scores = {}
        for option in options:
            candidate = replace(scheme, **{field: option})
            scores[option] = inner_score(prepare(X, y, family, candidate), family, START[family])
        chosen = simplest(scores, SCHEME_MARGIN)
        scheme = replace(scheme, **{field: chosen})
        log += [{"step": field, "option": o, "inner_ap": s, "chosen": o == chosen} for o, s in scores.items()]
    return scheme, log


def tune(X, y, family, scheme, n_trials):
    """Optuna: одинаковое число завершённых попыток для каждого семейства."""
    folds = prepare(X, y, family, scheme)

    def objective(trial):
        params = suggest(trial, family)
        trial.set_user_attr("params", params)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            score = inner_score(folds, family, params)
        trial.set_user_attr("converged", not any(issubclass(w.category, ConvergenceWarning) for w in caught))
        return score

    optuna.logging.set_verbosity(optuna.logging.ERROR)
    study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=SEED, n_startup_trials=5))
    study.enqueue_trial(start_trial(family))
    done = lambda: sum(t.state == optuna.trial.TrialState.COMPLETE for t in study.trials)
    while done() < n_trials and len(study.trials) < 2 * n_trials:
        study.optimize(objective, n_trials=n_trials - done(), catch=(ValueError,))
    if done() < n_trials:
        raise RuntimeError(f"{family}: завершено только {done()} из {n_trials} попыток")
    trials = [{"trial": t.number, "state": t.state.name, "inner_ap": t.value,
               "converged": t.user_attrs.get("converged"), "seconds": t.duration.total_seconds(),
               "params": t.user_attrs.get("params")} for t in study.trials]
    return study.best_trial.user_attrs["params"], trials


# ---------- Метрики ----------

def budget(n):
    return int(np.floor(SHARE * n))


def top_mask(score, k):
    mask = np.zeros(len(score), dtype=bool)
    mask[np.argsort(-np.asarray(score), kind="stable")[:k]] = True
    return mask


def list_metrics(y, mask):
    y = np.asarray(y)
    hits = int(y[mask].sum())
    precision = hits / mask.sum()
    return {"selected": int(mask.sum()), "hits": hits, "precision": precision, "recall": hits / y.sum(),
            "lift": precision / y.mean()}


def quality(y, prob, k):
    return {"ap": average_precision_score(y, prob), "roc_auc": roc_auc_score(y, prob),
            "brier": brier_score_loss(y, prob), **list_metrics(y, top_mask(prob, k))}


def wilson(hits, n, z=1.96):
    """Доверительный интервал для доли, подходит и для малых групп."""
    if n == 0:
        return np.nan, np.nan
    p, d = hits / n, 1 + z**2 / n
    centre, half = (p + z**2 / (2 * n)) / d, z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / d
    return max(0.0, centre - half), min(1.0, centre + half)


def segment_table(y, mask, contract, prob=None):
    y, mask, contract = np.asarray(y).astype(bool), np.asarray(mask), np.asarray(contract)
    rows = []
    for name in CONTRACTS + ["Все"]:
        g = np.ones(len(y), dtype=bool) if name == "Все" else contract == name
        tp, fp = int((g & mask & y).sum()), int((g & mask & ~y).sum())
        fn, tn = int((g & ~mask & y).sum()), int((g & ~mask & ~y).sum())
        low, high = wilson(tp, tp + fn)
        row = {"contract": name, "clients": int(g.sum()), "churned": tp + fn, "selected": tp + fp,
               "TP": tp, "FP": fp, "TN": tn, "FN": fn, "precision": tp / (tp + fp) if tp + fp else np.nan,
               "recall": tp / (tp + fn), "recall_low": low, "recall_high": high, "FNR": fn / (tp + fn),
               "FPR": fp / (fp + tn)}
        if prob is not None:
            row["ap"] = average_precision_score(y[g], np.asarray(prob)[g])
            row["brier"] = brier_score_loss(y[g], np.asarray(prob)[g])
            row["mean_prob"] = float(np.asarray(prob)[g].mean())
        rows.append(row)
    return pd.DataFrame(rows)


def recall_gap(table):
    recall = table[table.contract != "Все"].recall
    return float(recall.max() - recall.min())


def corrected_t(diff, test_share):
    """Поправка Надо и Бенжио: фолды зависимы, поэтому дисперсия увеличена."""
    diff = np.asarray(diff)
    se = np.sqrt(diff.var(ddof=1) * (1 / len(diff) + test_share / (1 - test_share)))
    return float(diff.mean()), float(2 * student.sf(abs(diff.mean() / se), len(diff) - 1))


# ---------- Вложенная проверка ----------

def run_fold(X, y, family, fold, split, n_trials, scheme=None):
    """Один внешний фолд: выбор и подбор на обучающей части, оценка на отложенной."""
    a, b = split
    Xa, ya, Xb, yb = X.iloc[a], y.iloc[a], X.iloc[b], y.iloc[b]
    with threadpool_limits(1):
        start = perf_counter()
        steps = []
        if scheme is None:
            scheme, steps = choose_scheme(Xa, ya, family)
        params, trials = tune(Xa, ya, family, scheme, n_trials)
        search_seconds = perf_counter() - start
        rows, probs = [], {}
        for version, version_params in (("baseline", START[family]), ("tuned", params)):
            start = perf_counter()
            model = make_model(family, version_params, scheme).fit(Xa, ya)
            fit_seconds = perf_counter() - start
            prob = model.predict_proba(Xb)[:, 1]
            train_ap = average_precision_score(ya, model.predict_proba(Xa)[:, 1])
            row = {"family": family, "version": version, "fold": fold, **quality(yb, prob, budget(len(b))),
                   "train_ap": train_ap, "fit_seconds": fit_seconds}
            row["gap"] = train_ap - row["ap"]
            if version == "tuned":
                row["search_seconds"] = search_seconds
            rows.append(row)
            probs[version] = prob
    key = {"family": family, "fold": fold}
    return {**key, "rows": rows, "probs": probs, "index": b, "params": params, "scheme": scheme,
            "trials": [{**key, **t} for t in trials], "steps": [{**key, **s} for s in steps]}


def parallel_jobs(jobs):
    # В Windows loky путает короткий и полный пути к временной папке.
    backend = "threading" if os.name == "nt" else "loky"
    return Parallel(n_jobs=jobs, backend=backend)


def nested_cv(X, y, splits, n_trials, scheme=None, jobs=1, families=FAMILIES):
    tasks = [(family, fold) for family in reversed(families) for fold in range(len(splits))]
    return parallel_jobs(jobs)(
        delayed(run_fold)(X, y, family, fold, splits[fold], n_trials, scheme) for family, fold in tasks)


def compare(runs):
    folds = pd.DataFrame([row for run in runs for row in run["rows"]])
    folds["order"] = folds.family.map({f: i for i, f in enumerate(FAMILIES)})
    folds = folds.sort_values(["order", "version", "fold"]).drop(columns="order").reset_index(drop=True)
    groups = folds.groupby(["family", "version"], sort=False)
    table = groups.agg(ap=("ap", "mean"), sd=("ap", lambda s: s.std(ddof=0)), train_ap=("train_ap", "mean"),
                       gap=("gap", "mean"), roc_auc=("roc_auc", "mean"), brier=("brier", "mean"),
                       precision=("precision", "mean"), recall=("recall", "mean"), lift=("lift", "mean"),
                       fit_seconds=("fit_seconds", "mean"), search_seconds=("search_seconds", "sum")).reset_index()
    return folds, table


def choose_family(table):
    """Самое простое семейство, которое отстаёт от лидера не больше чем на MODEL_MARGIN."""
    tuned = table[table.version == "tuned"].set_index("family").ap
    return simplest({f: tuned[f] for f in FAMILIES}, MODEL_MARGIN), tuned.idxmax()


def oof(runs, family, version, n):
    prob = np.full(n, np.nan)
    for run in runs:
        if run["family"] == family:
            prob[run["index"]] = run["probs"][version]
    assert np.isfinite(prob).all()
    return prob


# ---------- Ошибки по типам договора ----------

WEIGHTS = {"без весов": (False, 1.0), "баланс классов": (True, 1.0), "долгие ×1,5": (False, 1.5),
           "долгие ×2": (False, 2.0), "долгие ×3": (False, 3.0), "долгие ×5": (False, 5.0), "долгие ×10": (False, 10.0)}


def error_weights(y, contract, balanced, multiplier, smoothing=20, limit=10.0):
    """Веса считаются только по переданным (обучающим) строкам, среднее равно 1."""
    y, long = np.asarray(y) == 1, np.isin(contract, LONG)
    weights = np.ones(len(y))
    if balanced:
        weights[y] = (~y).sum() / y.sum()
    count = (y & long).sum()
    weights[y & long] *= 1 + (multiplier - 1) * count / (count + smoothing)  # мало примеров, слабее множитель
    weights = np.minimum(weights, limit)
    return weights / weights.mean()


def fit_weighted(family, params, scheme, X, y, name):
    weights = error_weights(y, X.Contract, *WEIGHTS[name])
    return make_model(family, params, scheme).fit(X, y, model__sample_weight=weights)


def reserve_mask(prob, contract, k, share):
    """Не меньше share мест в списке отдаёт годовым и двухлетним договорам."""
    long = np.isin(contract, LONG)
    first = top_mask(np.where(long, prob, -1), min(int(np.ceil(share * k)), int(long.sum())))
    rest = top_mask(np.where(first, -1, prob), k - first.sum())
    return first | rest


def equal_recall_shares(y, prob, contract, share=SHARE):
    """По обучающим OOF-прогнозам ищет, какую долю каждой группы обзвонить, чтобы охват ушедших был одинаковым."""
    y, prob, contract = np.asarray(y), np.asarray(prob), np.asarray(contract)
    k, best = int(np.floor(share * len(y))), {}
    ranked = {s: y[contract == s][np.argsort(-prob[contract == s], kind="stable")].cumsum() for s in CONTRACTS}
    for target in np.arange(0.01, 1.0, 0.005):
        counts = {s: int(np.searchsorted(r, np.ceil(target * r[-1])) + 1)
                  for s, r in ranked.items() if len(r) and r[-1]}
        if sum(counts.values()) > k:
            break
        best = {s: counts[s] / len(ranked[s]) for s in CONTRACTS}
    return best


def equal_recall_mask(prob, contract, k, shares):
    prob, contract = np.asarray(prob), np.asarray(contract)
    mask = np.zeros(len(prob), dtype=bool)
    for name, share in shares.items():
        g = contract == name
        mask |= top_mask(np.where(g, prob, -1), int(np.floor(share * g.sum())))
    if mask.sum() > k:
        mask &= top_mask(np.where(mask, prob, -1), k)
    return mask | top_mask(np.where(mask, -1, prob), k - mask.sum()) if mask.sum() < k else mask


def business_rule(X_train, y_train, X_new, smoothing=20):
    """Простое правило без модели: частота ухода по договору и стажу на обучающей части."""
    bands = [-1, 6, 12, 24, 48, np.inf]
    keys = lambda X: pd.MultiIndex.from_arrays([X.Contract, pd.cut(X.tenure, bands).astype(str)])
    stats = pd.Series(np.asarray(y_train)).groupby(keys(X_train)).agg(["sum", "size"])
    rate = (stats["sum"] + smoothing * np.mean(y_train)) / (stats["size"] + smoothing)
    score = rate.reindex(keys(X_new)).fillna(np.mean(y_train)).to_numpy()
    return score - 1e-6 * X_new.tenure.to_numpy()  # при равенстве раньше идут клиенты с меньшим стажем


def pick_weights(rows):
    """Больше всего найденных на долгих договорах при потере точности не больше MAX_PRECISION_DROP."""
    base = rows["без весов"]
    allowed = {n: r for n, r in rows.items() if r["precision"] >= base["precision"] - MAX_PRECISION_DROP}
    return max(allowed, key=lambda n: (allowed[n]["long_recall"], allowed[n]["precision"]))


def weights_inner(X, y, family, params, scheme):
    """Сравнивает веса на внутренних фолдах, возвращает показатели и OOF-прогнозы без весов."""
    selected = {n: np.zeros(len(X), dtype=bool) for n in WEIGHTS}
    plain = np.zeros(len(X))
    for a, b in inner_splits(X, y):
        for name in WEIGHTS:
            prob = fit_weighted(family, params, scheme, X.iloc[a], y.iloc[a], name).predict_proba(X.iloc[b])[:, 1]
            selected[name][b] = top_mask(prob, budget(len(b)))
            if name == "без весов":
                plain[b] = prob
    churned, long = np.asarray(y) == 1, np.isin(X.Contract, LONG)
    rows = {n: {"precision": churned[m].mean(), "long_recall": (m & churned & long).sum() / (churned & long).sum()}
            for n, m in selected.items()}
    return rows, plain


def segment_fold(X, y, split, fold, family, params, scheme):
    """Все способы уменьшить перекос на одном внешнем фолде."""
    a, b = split
    Xa, ya, Xb = X.iloc[a], y.iloc[a], X.iloc[b]
    k = budget(len(b))
    with threadpool_limits(1):
        inner, plain = weights_inner(Xa, ya, family, params, scheme)
        chosen = pick_weights(inner)
        probs = {n: fit_weighted(family, params, scheme, Xa, ya, n).predict_proba(Xb)[:, 1] for n in WEIGHTS}
    masks = {n: top_mask(p, k) for n, p in probs.items()}
    masks["веса, выбранные внутри"] = masks[chosen]
    probs["веса, выбранные внутри"] = probs[chosen]
    base = probs["без весов"]
    masks["квота 10%"] = reserve_mask(base, Xb.Contract, k, 0.10)
    masks["квота 20%"] = reserve_mask(base, Xb.Contract, k, 0.20)
    shares = equal_recall_shares(ya, plain, Xa.Contract)
    masks["равный охват"] = equal_recall_mask(base, Xb.Contract, k, shares)
    masks["правило договор + стаж"] = top_mask(business_rule(Xa, ya, Xb), k)
    return {"fold": fold, "index": b, "masks": masks, "probs": probs, "chosen": chosen, "shares": shares}


def segment_cv(X, y, splits, runs, family, jobs=1):
    chosen = {r["fold"]: r for r in runs if r["family"] == family}
    return parallel_jobs(jobs)(
        delayed(segment_fold)(X, y, splits[f], f, family, chosen[f]["params"], chosen[f]["scheme"])
        for f in range(len(splits)))


# ---------- Опыты с подготовкой данных ----------

def experiment(X, y, splits, family, scheme, params=None):
    """Одна подготовка при неизменной модели на внешних фолдах обучающей части."""
    params = params or START[family]
    scores, seconds, mask = [], [], np.zeros(len(X), dtype=bool)
    for a, b in splits:
        start = perf_counter()
        model = make_model(family, params, scheme).fit(X.iloc[a], y.iloc[a])
        seconds.append(perf_counter() - start)
        prob = model.predict_proba(X.iloc[b])[:, 1]
        scores.append(average_precision_score(y.iloc[b], prob))
        mask[b] = top_mask(prob, budget(len(b)))
    segments = segment_table(y, mask, X.Contract).set_index("contract")
    return {"family": family, **asdict(scheme), "ap": np.mean(scores), "sd": np.std(scores),
            "columns": model[:-1].transform(X.iloc[:5]).shape[1], "fit_seconds": np.mean(seconds),
            "found_month": f"{segments.TP['Month-to-month']}/{segments.churned['Month-to-month']}",
            "found_long": f"{segments.TP[LONG].sum()}/{segments.churned[LONG].sum()}"}
