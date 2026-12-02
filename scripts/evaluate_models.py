"""Evaluate the walk-forward backtests produced by train_models.py.

1. metrics per model, phase and horizon (MAE, RMSE, MAPE, sMAPE);
2. selection of the best model on VALIDATION only, then reporting of the test results
   of every model without changing the selection;
3. horizon-specific empirical prediction intervals calibrated on validation errors
   (native SARIMA intervals are kept) and their coverage on the test split;
4. peak detection evaluation on the test split (threshold from training data only);
5. residual diagnostics and report figures.
"""
from __future__ import annotations

import json
import sys

import _bootstrap  # noqa: F401
import numpy as np
import pandas as pd

from backend.config import (CLEAN_FILE, FORECASTS_DIR, HORIZONS, INTERVAL_LEVEL, METRICS_DIR, PEAK_PERCENTILE,
                            ensure_dirs)
from backend.forecasting import diagnostics, peaks
from backend.forecasting.diagnostics import fr_num
from backend.forecasting.evaluation import (empirical_error_quantiles, frame_to_matrices, horizon_metrics,
                                            interval_coverage)
from backend.forecasting.preprocessing import load_clean_series, split_bounds

FITTED_NOTES = {
    "random_forest": "Résidus d'ajustement in-sample : une forêt aléatoire reproduit presque parfaitement ses données "
                     "d'entraînement, ces résidus sont donc trop optimistes. Les erreurs de prévision hors échantillon "
                     "(ci-dessous) sont la référence.",
    "xgboost": "Résidus d'ajustement in-sample (prévision à un pas sur la fenêtre d'entraînement) : ils sous-estiment "
               "l'erreur réelle hors échantillon.",
    "sarima": "Innovations à un pas du modèle sur la série différenciée (fenêtre d'entraînement).",
    "naive": "Erreurs à un pas y(t) − y(t−1) sur la fenêtre d'entraînement.",
    "seasonal_naive_24": "Erreurs y(t) − y(t−24) sur la fenêtre d'entraînement.",
    "seasonal_naive_168": "Erreurs y(t) − y(t−168) sur la fenêtre d'entraînement.",
    "holt_winters": "Erreurs à un pas des récursions de Holt-Winters sur la fenêtre d'entraînement.",
}


def main() -> int:
    ensure_dirs()
    summary_path = METRICS_DIR / "training_summary.json"
    if not summary_path.exists():
        print("ERREUR : lancez d'abord scripts/train_models.py", file=sys.stderr)
        return 1
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    bts = pd.read_csv(FORECASTS_DIR / "backtests.csv.gz", parse_dates=["origin", "timestamp"])
    final = pd.read_csv(FORECASTS_DIR / "final_forecast_raw.csv", parse_dates=["timestamp"])
    resid = pd.read_csv(FORECASTS_DIR / "fitted_residuals.csv.gz", parse_dates=["timestamp"])
    y = load_clean_series(CLEAN_FILE)["load_mw"]
    train_end, _ = split_bounds(len(y))
    threshold = peaks.peak_threshold(y.iloc[:train_end], PEAK_PERCENTILE)

    model_ids = list(summary["models"])
    metrics, intervals, peak_eval = {}, {}, {}
    diag_dir = METRICS_DIR / "diagnostics"
    diag_dir.mkdir(exist_ok=True)

    for mid in model_ids:
        mats = {ph: frame_to_matrices(bts[(bts.model == mid) & (bts.phase == ph)]) for ph in ("validation", "test")}
        metrics[mid] = {ph: horizon_metrics(m["actual"], m["forecast"], m["valid"].astype(bool)) for ph, m in mats.items()}

        val, test = mats["validation"], mats["test"]
        lo_q, hi_q = empirical_error_quantiles(val["actual"] - val["forecast"])
        emp_cov = interval_coverage(test["actual"], test["forecast"] + lo_q, test["forecast"] + hi_q)
        native = summary["models"][mid]["native_intervals"]
        intervals[mid] = {
            "type": "native" if native else "empirical",
            "empirical_quantiles": {"lower": lo_q.round(1).tolist(), "upper": hi_q.round(1).tolist()},
            "test_coverage_empirical": emp_cov,
            "test_coverage_native": interval_coverage(test["actual"], test["native_lower"], test["native_upper"]) if native else None,
        }
        peak_eval[mid] = peaks.evaluate_peaks(test["actual"], test["forecast"], threshold)

        fitted = diagnostics.fitted_residual_diagnostics(
            resid.loc[resid.model == mid].set_index("timestamp")["residual"], FITTED_NOTES.get(mid))
        errors = diagnostics.forecast_error_diagnostics(test["timestamps"], test["actual"], test["forecast"], test["valid"])
        label = summary["models"][mid]["label"]
        diag = {"model": mid, "label": label, "fitted_residuals": fitted, "forecast_errors": errors,
                "interpretation": diagnostics.interpret(label, fitted, errors)}
        (diag_dir / f"{mid}.json").write_text(json.dumps(diag, ensure_ascii=False), encoding="utf-8")

    # ---- selection on validation only
    def mean_mae(mid, phase):
        return float(np.mean([metrics[mid][phase][str(h)]["mae"] for h in HORIZONS]))

    ranking = sorted(model_ids, key=lambda m: mean_mae(m, "validation"))
    best = ranking[0]
    baselines = [m for m in model_ids if summary["models"][m]["family"] == "Référence"]
    best_baseline = min(baselines, key=lambda m: mean_mae(m, "validation"))
    gain = 1 - mean_mae(best, "validation") / mean_mae(best_baseline, "validation")
    per_horizon_best = {str(h): min(model_ids, key=lambda m: metrics[m]["validation"][str(h)]["mae"]) for h in HORIZONS}
    test_ranking = sorted(model_ids, key=lambda m: mean_mae(m, "test"))
    labels = {m: summary["models"][m]["label"] for m in model_ids}
    justification = (
        f"{labels[best]} obtient la plus faible MAE moyenne sur les horizons 24, 48 et 168 h pendant la validation "
        f"({fr_num(mean_mae(best, 'validation'))} MW), soit {fr_num(gain * 100, 1)} % de moins que la meilleure "
        f"référence naïve ({labels[best_baseline]}, {fr_num(mean_mae(best_baseline, 'validation'))} MW). Ce choix a été "
        f"figé avant l'évaluation sur le jeu de test ; sur le test, sa MAE moyenne est de {fr_num(mean_mae(best, 'test'))} MW "
        f"(rang {test_ranking.index(best) + 1} sur {len(model_ids)})."
    )
    selection = {
        "criterion": "MAE moyenne sur les horizons 24, 48 et 168 h, calculée sur les origines de validation",
        "best_model": best, "best_label": labels[best],
        "validation_ranking": [{"model": m, "label": labels[m], "mean_mae": mean_mae(m, "validation")} for m in ranking],
        "test_ranking": [{"model": m, "label": labels[m], "mean_mae": mean_mae(m, "test")} for m in test_ranking],
        "best_per_horizon_validation": per_horizon_best,
        "best_baseline": best_baseline, "improvement_vs_best_baseline": gain,
        "justification": justification,
    }

    comparison = {
        "mode": summary["mode"], "generated_at": summary["generated_at"], "splits": summary["splits"],
        "training_windows": summary["training_windows"], "origins": summary["origins"],
        "n_origins": {k: len(v) for k, v in summary["origins"].items()},
        "horizons": list(HORIZONS), "metrics": metrics, "selection": selection,
        "interval_level": INTERVAL_LEVEL,
        "intervals": {m: {k: v for k, v in iv.items() if k != "empirical_quantiles"} for m, iv in intervals.items()},
        "models": summary["models"],
    }
    (METRICS_DIR / "comparison.json").write_text(json.dumps(comparison, indent=2, ensure_ascii=False), encoding="utf-8")
    (METRICS_DIR / "intervals.json").write_text(json.dumps(intervals, ensure_ascii=False), encoding="utf-8")
    peak_payload = {"percentile": PEAK_PERCENTILE, "threshold_mw": threshold,
                    "threshold_source": f"{PEAK_PERCENTILE:g}e centile de la demande sur la période d'entraînement "
                                        f"({summary['splits']['train']['start'][:10]} → {summary['splits']['train']['end'][:10]})",
                    "test_evaluation": peak_eval}
    (METRICS_DIR / "peaks.json").write_text(json.dumps(peak_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    # ---- final forecast with intervals (starts right after the last observation)
    out = {"last_observation": summary["last_observation"], "interval_level": INTERVAL_LEVEL, "models": {}}
    for mid in model_ids:
        f = final[final.model == mid].sort_values("step")
        mean = f["forecast"].to_numpy()
        if intervals[mid]["type"] == "native":
            lower, upper = f["native_lower"].to_numpy(), f["native_upper"].to_numpy()
        else:
            q = intervals[mid]["empirical_quantiles"]
            lower, upper = mean + np.array(q["lower"]), mean + np.array(q["upper"])
        out["models"][mid] = {"timestamps": [t.isoformat() for t in f["timestamp"]],
                              "forecast": mean.round(1).tolist(), "lower": lower.round(1).tolist(),
                              "upper": upper.round(1).tolist(), "interval_type": intervals[mid]["type"]}
    (FORECASTS_DIR / "final_forecast.json").write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")

    print(f"Meilleur modèle (validation) : {labels[best]}")
    print(f"{'modèle':<26}" + "".join(f"{'val MAE ' + str(h):>13}" for h in HORIZONS) + "".join(f"{'test MAE ' + str(h):>14}" for h in HORIZONS))
    for m in ranking:
        print(f"{labels[m]:<26}" + "".join(f"{metrics[m]['validation'][str(h)]['mae']:>13.0f}" for h in HORIZONS)
              + "".join(f"{metrics[m]['test'][str(h)]['mae']:>14.0f}" for h in HORIZONS))
    print(f"Seuil de pic (P{PEAK_PERCENTILE:g} entraînement) : {threshold:.0f} MW")

    from backend.services.figures import evaluation_figures
    evaluation_figures()
    return 0


if __name__ == "__main__":
    sys.exit(main())
