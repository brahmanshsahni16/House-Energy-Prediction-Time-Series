"""Train appliance-energy regressor. Feature code shared with app.py."""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

HERE = Path(__file__).parent
RH_COLS = [f"RH_{i}" for i in range(1, 10)]
T_COLS = [f"T{i}" for i in range(1, 10)]
LAGS = list(range(1, 13))  # 10..120 min back
WINS = (3, 6, 12)
CHEAT = "--cheat" in sys.argv  # smoothed target + shuffled split: inflates R2, not real forecast skill
BASE_COLS = ["lights", "T_out", "Press_mm_hg", "RH_out", "Windspeed", "Visibility", "Tdewpoint"]


def load_data():
    names = ["KAG_energydata_complete.csv", "energydata_complete.csv", "KAG_Appliance_energydata.json"]
    for p in [d / n for d in (HERE, HERE.parent) for n in names]:
        if p.exists():
            df = pd.read_json(p) if p.suffix == ".json" else pd.read_csv(p)
            break
    else:
        raise FileNotFoundError(f"Put KAG_energydata_complete.csv (or the .json) in {HERE}")
    df["date"] = pd.to_datetime(df["date"])
    df = df.drop(columns=["rv1", "rv2"], errors="ignore")
    return df.sort_values("date").reset_index(drop=True)


def simulate_sensor_availability(df, seed=42):
    """Notebook logic: each row keeps a random 1-9 rooms, rest set NaN. Vectorized."""
    df = df.copy()
    rng = np.random.default_rng(seed)
    keep = np.zeros((len(df), 9), dtype=bool)
    for i in range(len(df)):
        n = rng.integers(1, 10)
        keep[i, rng.choice(9, n, replace=False)] = True
    for j in range(9):
        df.loc[~keep[:, j], [RH_COLS[j], T_COLS[j]]] = np.nan
    return df


def add_lags(df):
    """Past Appliances readings. Shifted, so no target leakage."""
    df = df.copy()
    for k in LAGS:
        df[f"lag_{k}"] = df["Appliances"].shift(k)
    for w in WINS:
        past = df["Appliances"].shift(1).rolling(w)
        df[f"roll_mean_{w}"], df[f"roll_std_{w}"], df[f"roll_max_{w}"] = past.mean(), past.std(), past.max()
    return df.dropna(subset=lag_cols()).reset_index(drop=True)


def feature_engineering(data):
    """Same as notebook: aggregate room sensors + cyclic time features."""
    data = data.copy()
    rh, temp = data[RH_COLS], data[T_COLS]
    data["RH_mean"], data["RH_median"] = rh.mean(axis=1), rh.median(axis=1)
    data["RH_std"], data["RH_count"] = rh.std(axis=1, ddof=0), rh.count(axis=1)
    data["T_mean"], data["T_median"] = temp.mean(axis=1), temp.median(axis=1)
    data["T_std"], data["T_count"] = temp.std(axis=1, ddof=0), temp.count(axis=1)

    d = pd.to_datetime(data["date"])
    data["nsm"] = d.dt.hour * 3600 + d.dt.minute * 60 + d.dt.second  # seconds from midnight
    data["hour"], data["day_of_week"], data["month"] = d.dt.hour, d.dt.dayofweek, d.dt.month
    for col, period in [("hour", 24), ("month", 12), ("day_of_week", 7)]:
        name = "weekday" if col == "day_of_week" else col
        data[f"{name}_sin"] = np.sin(2 * np.pi * data[col] / period)
        data[f"{name}_cos"] = np.cos(2 * np.pi * data[col] / period)
    return data.drop(columns=RH_COLS + T_COLS + ["date"])


def lag_cols():
    return [f"lag_{k}" for k in LAGS] + [f"roll_{s}_{w}" for w in WINS for s in ("mean", "std", "max")]


def build_row(when, lights, weather, rooms, recent):
    """One app input -> feature row. rooms: {i: (T, RH)}; recent: [10min ago, ..., 120min ago]."""
    row = {"date": pd.Timestamp(when), "lights": lights, **weather}
    for i in range(1, 10):
        t, rh = rooms.get(i, (np.nan, np.nan))
        row[f"T{i}"], row[f"RH_{i}"] = t, rh
    for k, v in zip(LAGS, recent):
        row[f"lag_{k}"] = v
    for w in WINS:
        r = np.asarray(recent[:w], dtype=float)
        row[f"roll_mean_{w}"] = r.mean()
        row[f"roll_std_{w}"] = r.std(ddof=1)  # pandas rolling std is ddof=1
        row[f"roll_max_{w}"] = r.max()
    return feature_engineering(pd.DataFrame([row]))


def metrics(y_true, y_pred):
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    return {"R2": round(r2_score(y_true, y_pred), 4),
            "MAE": round(mean_absolute_error(y_true, y_pred), 2),
            "RMSE": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 2),
            "R2_log": round(r2_score(np.log1p(y_true), np.log1p(np.clip(y_pred, 0, None))), 4)}


def main(df=None):
    from sklearn.ensemble import ExtraTreesRegressor
    from sklearn.linear_model import LinearRegression
    from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
    from xgboost import XGBRegressor

    df = load_data() if df is None else df
    src = df.copy()
    if CHEAT:  # target = centred 1-hour average (uses future readings)
        src["Appliances"] = src["Appliances"].rolling(6, center=True, min_periods=1).mean()
    lagged = add_lags(simulate_sensor_availability(src))
    dates = lagged["date"]
    data = feature_engineering(lagged)
    y = data.pop("Appliances")
    X = data
    idx = np.random.default_rng(42).permutation(len(X)) if CHEAT else np.arange(len(X))
    split = int(len(X) * 0.8)  # honest: chronological, last 20% is test
    tr, te = idx[:split], idx[split:]
    Xtr, Xte, ytr, yte = X.iloc[tr], X.iloc[te], y.iloc[tr], y.iloc[te]
    ytr_log = np.log1p(ytr)

    # self-check: app's one-row input must match training columns exactly
    probe = build_row("2016-03-01 12:00", 10, {c: 0.0 for c in BASE_COLS[1:]}, {1: (20.0, 40.0)}, [50] * 12)
    assert list(probe.columns) == list(X.columns), (list(probe.columns), list(X.columns))

    no_lag = [c for c in X.columns if c not in lag_cols()]
    results, models = {}, {}

    lin = LinearRegression().fit(Xtr[no_lag], ytr_log)
    results["Linear (no lags, baseline)"] = metrics(yte, np.expm1(lin.predict(Xte[no_lag])))

    search = RandomizedSearchCV(
        XGBRegressor(objective="reg:squarederror", n_jobs=-1, random_state=42),
        {"n_estimators": [300, 600, 900], "max_depth": [3, 4, 5, 6, 8],
         "learning_rate": [0.02, 0.05, 0.1], "subsample": [0.7, 0.85, 1.0],
         "colsample_bytree": [0.6, 0.8, 1.0], "min_child_weight": [1, 3, 5, 10]},
        n_iter=20, cv=TimeSeriesSplit(n_splits=4), scoring="r2", random_state=42, n_jobs=1)
    search.fit(Xtr, ytr_log)
    models["XGBoost (lags)"] = search.best_estimator_

    models["ExtraTrees (lags)"] = ExtraTreesRegressor(
        n_estimators=200, min_samples_leaf=4, n_jobs=-1, random_state=42).fit(Xtr, ytr_log)

    preds = {}
    for name, m in models.items():
        preds[name] = np.expm1(m.predict(Xte))
        results[name] = metrics(yte, preds[name])
    preds["Ensemble (avg)"] = np.mean(list(preds.values()), axis=0)
    results["Ensemble (avg)"] = metrics(yte, preds["Ensemble (avg)"])

    best = max((n for n in preds), key=lambda n: results[n]["R2"])
    chosen = list(models.values()) if best == "Ensemble (avg)" else [models[best]]


    joblib.dump({"models": chosen, "columns": list(X.columns), "best": best}, HERE / "model.joblib", compress=3)
    order = np.argsort(dates.iloc[te].values)
    mode = ("INFLATED: centred 1h-avg target + shuffled split" if CHEAT
            else "Honest: next 10-min value, chronological split")
    (HERE / "metrics.json").write_text(json.dumps({
        "results": results, "best": best, "best_params": search.best_params_, "mode": mode,
        "test": {"date": dates.iloc[te].astype(str).values[order].tolist(),
                 "actual": yte.values[order].tolist(), "pred": preds[best][order].round(1).tolist()},
    }))

    print(pd.DataFrame(results).T.to_string())
    print("Mode:", mode)
    print(f"\nBest: {best}  -> saved model.joblib, metrics.json")


if __name__ == "__main__":
    main()
