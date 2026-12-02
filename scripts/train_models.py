"""Train all models with walk-forward backtests.

Protocol (identical for every model):
  * common training window of W hours (mode-dependent) ending at the training cut-off;
  * VALIDATION phase: fit on the window ending at the end of the training split,
    forecast from evenly spaced origins inside the validation split. Hyperparameters
    (Holt-Winters configuration, SARIMA orders, XGBoost grid) are chosen here or by
    time series CV inside the training window — never on the test split;
  * TEST phase: refit the *selected* configuration on the window ending at the end of
    the validation split and forecast from origins inside the untouched test split;
  * FINAL fit: refit on the window ending at the last observation and forecast the
    168 hours following it (historical forecasting demonstration).
"""
from __future__ import annotations

import argparse
import json
import sys
import time

import _bootstrap  # noqa: F401
import joblib
import numpy as np
import pandas as pd

from backend.config import (CLEAN_FILE, FORECASTS_DIR, MAX_HORIZON, METRICS_DIR, MODEL_LABELS, MODELS_DIR, MODES,
                            ensure_dirs, get_mode)
from backend.forecasting import baseline, holt_winters, sarima
from backend.forecasting.evaluation import (backtest, backtest_to_frame, horizon_metrics, select_origins)
from backend.forecasting.preprocessing import load_clean_series, split_bounds
from backend.forecasting.random_forest import RandomForestForecaster
from backend.forecasting.xgboost_model import XGBoostForecaster, time_series_search

FAMILIES = {
    "naive": "Référence", "seasonal_naive_24": "Référence", "seasonal_naive_168": "Référence",
    "holt_winters": "Statistique", "sarima": "Statistique", "random_forest": "Machine Learning",
    "xgboost": "Machine Learning",
}


def selection_score(bt: dict, valid: np.ndarray) -> tuple[float, dict]:
    m = horizon_metrics(bt["actual"], bt["mean"], valid)
    return float(np.mean([v["mae"] for v in m.values()])), m


class Trainer:
    def __init__(self, mode: str):
        self.mode = mode
        self.cfg = MODES[mode]
        df = load_clean_series(CLEAN_FILE)
        self.y = df["load_mw"]
        self.valid = (df["is_imputed"] == 0).to_numpy()
        n = len(self.y)
        self.train_end, self.val_end = split_bounds(n)
        self.window = self.cfg["train_window_hours"]
        idx = self.y.index
        self.origins = {
            "validation": select_origins(idx, self.train_end, self.val_end, self.cfg["n_origins"], MAX_HORIZON),
            "test": select_origins(idx, self.val_end, n, self.cfg["n_origins"], MAX_HORIZON),
        }
        self.history_end = {"validation": self.train_end, "test": self.val_end, "final": n}
        self.frames: list[pd.DataFrame] = []
        self.summary: dict = {}
        self.final_rows: list[dict] = []
        self.residual_frames: list[pd.DataFrame] = []

    def valid_matrix(self, origins: list[int]) -> np.ndarray:
        return np.vstack([self.valid[o + 1: o + 1 + MAX_HORIZON] for o in origins])

    def fit(self, factory, phase: str):
        model = factory()
        t0 = time.perf_counter()
        model.fit(self.y.iloc[: self.history_end[phase]], self.window)
        return model, time.perf_counter() - t0

    def run_phase(self, factory, phase: str, model=None, fit_seconds=None):
        if model is None:
            model, fit_seconds = self.fit(factory, phase)
        bt = backtest(model, self.y, self.origins[phase], MAX_HORIZON)
        return model, fit_seconds, bt

    def record(self, model_id: str, factory, val_model, val_fit_s, val_bt, selection: dict | None = None,
               search_seconds: float = 0.0):
        """Store the validation result, then run the test phase and the final fit."""
        _, test_fit_s, test_bt = self.run_phase(factory, "test")
        final_model, final_fit_s = self.fit(factory, "final")
        t0 = time.perf_counter()
        out = final_model.predict([self.y], MAX_HORIZON)
        final_pred_s = time.perf_counter() - t0
        last = self.y.index[-1]
        ts = pd.date_range(last + pd.Timedelta(hours=1), periods=MAX_HORIZON, freq="h")
        for k, t in enumerate(ts):
            self.final_rows.append({"model": model_id, "timestamp": t, "step": k + 1, "forecast": out.mean[0, k],
                                    "native_lower": np.nan if out.lower is None else out.lower[0, k],
                                    "native_upper": np.nan if out.upper is None else out.upper[0, k]})
        joblib.dump(final_model, MODELS_DIR / f"{model_id}.joblib", compress=3)

        for phase, bt in (("validation", val_bt), ("test", test_bt)):
            frame = backtest_to_frame(bt, model_id, phase)
            frame["valid"] = self.valid_matrix(self.origins[phase]).ravel()
            self.frames.append(frame)
        res = val_model.fitted_residuals()
        self.residual_frames.append(pd.DataFrame({"model": model_id, "timestamp": res.index, "residual": res.to_numpy()}))
        self.summary[model_id] = {
            "label": MODEL_LABELS[model_id], "family": FAMILIES[model_id],
            "hyperparameters": val_model.describe(), "native_intervals": bool(val_model.native_intervals),
            "selection": selection,
            "search_seconds": round(search_seconds, 2),
            "fit_seconds": {"validation": round(val_fit_s, 3), "test": round(test_fit_s, 3), "final": round(final_fit_s, 3)},
            "predict_seconds_per_origin": {"validation": round(val_bt["predict_seconds_per_origin"], 4),
                                           "test": round(test_bt["predict_seconds_per_origin"], 4),
                                           "final": round(final_pred_s, 4)},
        }
        print(f"   -> {model_id}: fit {val_fit_s:.1f} s, prédiction {val_bt['predict_seconds_per_origin']:.3f} s/origine")

    # ------------------------------------------------------------------ families
    def simple(self, model_id: str, factory):
        print(f" * {MODEL_LABELS[model_id]}")
        model, fit_s, bt = self.run_phase(factory, "validation")
        self.record(model_id, factory, model, fit_s, bt)

    def holt_winters(self):
        print(" * Holt-Winters : comparaison des configurations sur la validation")
        t0 = time.perf_counter()
        trials = []
        for cfg in holt_winters.CONFIGS:
            factory = (lambda c=cfg: holt_winters.HoltWintersForecaster(**c))
            model, fit_s, bt = self.run_phase(factory, "validation")
            score, metrics = selection_score(bt, self.valid_matrix(self.origins["validation"]))
            trials.append({"config": cfg, "name": holt_winters.config_name(cfg), "score": score, "metrics": metrics,
                           "model": model, "fit_s": fit_s, "bt": bt})
            print(f"     {holt_winters.config_name(cfg)} : MAE moyenne validation = {score:.0f} MW")
        best = min(trials, key=lambda t: t["score"])
        selection = {"criterion": "MAE moyenne (24, 48, 168 h) sur les origines de validation",
                     "candidates": [{"name": t["name"], "config": t["config"], "validation_mean_mae": t["score"]} for t in trials],
                     "selected": best["name"]}
        self.record("holt_winters", lambda: holt_winters.HoltWintersForecaster(**best["config"]), best["model"],
                    best["fit_s"], best["bt"], selection, time.perf_counter() - t0)

    def sarima(self):
        print(" * SARIMA : identification par AIC/BIC puis validation temporelle")
        t0 = time.perf_counter()
        hist = self.y.iloc[: self.train_end]
        diff, candidates = sarima.search_candidates(hist, self.window, self.cfg["sarima_candidates"], self.cfg["sarima_maxiter"])
        top = [c for c in candidates if "aic" in c][: self.cfg["sarima_top_k"]]
        trials = []
        for c in top:
            factory = (lambda c=c: sarima.SarimaForecaster(c["order"], c["seasonal_order"], self.cfg["sarima_maxiter"]))
            model, fit_s, bt = self.run_phase(factory, "validation")
            score, _ = selection_score(bt, self.valid_matrix(self.origins["validation"]))
            c["validation_mean_mae"] = score
            trials.append((score, c, factory, model, fit_s, bt))
            print(f"     SARIMA{c['order']}{c['seasonal_order']} : MAE moyenne validation = {score:.0f} MW")
        score, best, factory, model, fit_s, bt = min(trials, key=lambda t: t[0])
        selection = {"differencing": diff, "criterion": f"Top {len(top)} des candidats par AIC, puis MAE moyenne de validation",
                     "candidates": [{**c, "order": list(c["order"]), "seasonal_order": list(c["seasonal_order"])} for c in candidates],
                     "selected": f"SARIMA{best['order']}{best['seasonal_order']}"}
        self.record("sarima", factory, model, fit_s, bt, selection, time.perf_counter() - t0)

    def xgboost(self):
        print(" * XGBoost : recherche d'hyperparamètres par validation croisée temporelle")
        t0 = time.perf_counter()
        best, results = time_series_search(self.y.iloc[: self.train_end], self.window, self.cfg["xgb_grid"], self.cfg["cv_splits"])
        print(f"     meilleur : {best} (MAE CV = {results[0]['cv_mae']:.0f} MW)")
        factory = lambda: XGBoostForecaster(**best)  # noqa: E731
        model, fit_s, bt = self.run_phase(factory, "validation")
        selection = {"criterion": f"MAE à un pas, TimeSeriesSplit ({self.cfg['cv_splits']} plis, écart 24 h) dans la fenêtre d'entraînement",
                     "candidates": results, "selected": best}
        self.record("xgboost", factory, model, fit_s, bt, selection, time.perf_counter() - t0)

    # ------------------------------------------------------------------ main
    def run(self) -> None:
        self.simple("naive", baseline.naive)
        self.simple("seasonal_naive_24", baseline.seasonal_naive_daily)
        self.simple("seasonal_naive_168", baseline.seasonal_naive_weekly)
        self.holt_winters()
        self.sarima()
        self.simple("random_forest", lambda: RandomForestForecaster(n_estimators=self.cfg["rf_n_estimators"]))
        self.xgboost()
        self.save()

    def save(self) -> None:
        idx = self.y.index
        backtests = pd.concat(self.frames, ignore_index=True)
        backtests.to_csv(FORECASTS_DIR / "backtests.csv.gz", index=False, compression="gzip")
        pd.DataFrame(self.final_rows).to_csv(FORECASTS_DIR / "final_forecast_raw.csv", index=False)
        pd.concat(self.residual_frames, ignore_index=True).to_csv(FORECASTS_DIR / "fitted_residuals.csv.gz", index=False,
                                                                 compression="gzip")

        def window(end):
            return {"start": idx[end - self.window].isoformat(), "end": idx[end - 1].isoformat(), "hours": self.window}

        info = {
            "mode": self.mode, "mode_settings": self.cfg,
            "generated_at": pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds"),
            "splits": {
                "train": {"start": idx[0].isoformat(), "end": idx[self.train_end - 1].isoformat(), "n_obs": self.train_end},
                "validation": {"start": idx[self.train_end].isoformat(), "end": idx[self.val_end - 1].isoformat(),
                               "n_obs": self.val_end - self.train_end},
                "test": {"start": idx[self.val_end].isoformat(), "end": idx[-1].isoformat(), "n_obs": len(idx) - self.val_end},
            },
            "training_windows": {"validation": window(self.train_end), "test": window(self.val_end), "final": window(len(idx))},
            "origins": {k: [idx[o].isoformat() for o in v] for k, v in self.origins.items()},
            "max_horizon": MAX_HORIZON,
            "last_observation": idx[-1].isoformat(),
            "models": self.summary,
        }
        (METRICS_DIR / "training_summary.json").write_text(json.dumps(info, indent=2, ensure_ascii=False, default=str),
                                                           encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=list(MODES), default=None)
    args = parser.parse_args()
    mode = args.mode or get_mode()
    ensure_dirs()
    if not CLEAN_FILE.exists():
        print("ERREUR : lancez d'abord scripts/preprocess.py", file=sys.stderr)
        return 1
    print(f"Mode : {mode} — fenêtre d'entraînement commune : {MODES[mode]['train_window_hours']} h, "
          f"{MODES[mode]['n_origins']} origines par phase")
    t0 = time.perf_counter()
    Trainer(mode).run()
    print(f"Entraînement terminé en {time.perf_counter() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
