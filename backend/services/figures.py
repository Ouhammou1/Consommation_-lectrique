"""Static report figures (PNG) and result tables built from the cached artifacts."""
from __future__ import annotations

import json

import matplotlib
import matplotlib.dates

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from backend.config import (ANALYSIS_DIR, CLEAN_FILE, FIGURES_DIR, FORECASTS_DIR, HORIZONS, METRICS_DIR,  # noqa: E402
                            ensure_dirs)

COLORS = {"naive": "#9ca3af", "seasonal_naive_24": "#6b7280", "seasonal_naive_168": "#374151",
          "holt_winters": "#0d9488", "sarima": "#7c3aed", "random_forest": "#16a34a", "xgboost": "#2563eb"}
plt.rcParams.update({"figure.dpi": 120, "axes.spines.top": False, "axes.spines.right": False, "font.size": 9,
                     "axes.grid": True, "grid.alpha": 0.25})


def _load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _save(fig, name):
    for ax in fig.axes:
        if isinstance(ax.xaxis.get_major_formatter(), matplotlib.dates.AutoDateFormatter):
            ax.xaxis.set_major_formatter(matplotlib.dates.ConciseDateFormatter(ax.xaxis.get_major_locator()))
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / name, bbox_inches="tight")
    plt.close(fig)


def exploration_figures() -> None:
    ensure_dirs()
    df = pd.read_csv(CLEAN_FILE, parse_dates=["timestamp"])
    seas = _load(ANALYSIS_DIR / "seasonality.json")
    dec = _load(ANALYSIS_DIR / "decomposition.json")
    acfp = _load(ANALYSIS_DIR / "acf_pacf.json")

    fig, ax = plt.subplots(figsize=(10, 3.2))
    ax.plot(df["timestamp"], df["load_mw"] / 1000, lw=0.25, color="#94a3b8", label="Horaire")
    daily = seas["averages"]["daily"]
    ax.plot(pd.to_datetime(daily["timestamps"]), np.array(daily["values"], dtype=float) / 1000, lw=0.9, color="#1d4ed8",
            label="Moyenne journalière")
    ax.set_ylabel("GW"); ax.set_title("Demande électrique allemande (ENTSO-E, OPSD)"); ax.legend(loc="lower left")
    _save(fig, "01_historique.png")

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.2))
    hp = seas["hourly_profile"]
    axes[0].plot(hp["hours"], np.array(hp["weekday"]) / 1000, marker="o", ms=3, label="Semaine")
    axes[0].plot(hp["hours"], np.array(hp["weekend"]) / 1000, marker="o", ms=3, label="Week-end")
    axes[0].set_title("Profil horaire (heure locale)"); axes[0].set_xlabel("Heure"); axes[0].set_ylabel("GW"); axes[0].legend()
    axes[1].bar(seas["weekday_profile"]["days"], np.array(seas["weekday_profile"]["mean"]) / 1000, color="#3b82f6")
    axes[1].set_title("Moyenne par jour"); axes[1].tick_params(axis="x", rotation=45); axes[1].set_ylim(40, None)
    axes[2].bar(seas["monthly_profile"]["months"], np.array(seas["monthly_profile"]["mean"]) / 1000, color="#0d9488")
    axes[2].set_title("Moyenne par mois"); axes[2].tick_params(axis="x", rotation=45); axes[2].set_ylim(40, None)
    _save(fig, "02_profils_saisonniers.png")

    hm = seas["heatmap"]
    fig, ax = plt.subplots(figsize=(9, 3))
    im = ax.imshow(np.array(hm["values"]) / 1000, aspect="auto", cmap="YlOrRd")
    ax.set_yticks(range(7), hm["days"]); ax.set_xticks(range(0, 24, 2)); ax.set_xlabel("Heure locale"); ax.grid(False)
    fig.colorbar(im, ax=ax, label="GW"); ax.set_title("Demande moyenne par heure et jour de la semaine")
    _save(fig, "03_heatmap.png")

    h = dec["hourly_mstl"]
    t = pd.to_datetime(h["timestamps"])
    fig, axes = plt.subplots(5, 1, figsize=(10, 7.5), sharex=True)
    for ax, key, title in zip(axes, ["observed", "trend", "seasonal_24", "seasonal_168", "resid"],
                              ["Observé", "Tendance", "Saisonnalité 24 h", "Saisonnalité 168 h", "Résidu"]):
        ax.plot(t, np.array(h[key], dtype=float) / 1000, lw=0.7); ax.set_ylabel("GW"); ax.set_title(title, loc="left")
    fig.suptitle("Décomposition MSTL — 8 dernières semaines d'entraînement")
    _save(fig, "04_decomposition_mstl.png")

    fig, axes = plt.subplots(4, 2, figsize=(11, 8))
    for row, s in zip(axes, acfp["series"]):
        for ax, key in zip(row, ["acf", "pacf"]):
            vals = np.array(s[key])
            ax.vlines(range(len(vals)), 0, vals, lw=0.8)
            ax.axhspan(-s["conf"], s["conf"], color="#94a3b8", alpha=0.3)
            ax.set_title(f"{key.upper()} — {s['label']}", loc="left", fontsize=8)
    _save(fig, "05_acf_pacf.png")

    roll = seas["rolling"]
    fig, ax = plt.subplots(figsize=(10, 3))
    tt = pd.to_datetime(roll["timestamps"])
    ax.plot(tt, np.array(roll["mean"], dtype=float) / 1000, label="Moyenne mobile 30 j")
    ax2 = ax.twinx(); ax2.plot(tt, np.array(roll["std"], dtype=float) / 1000, color="#f97316", label="Écart-type mobile 30 j")
    ax.set_ylabel("GW"); ax2.set_ylabel("GW (écart-type)"); ax.set_title("Moyenne et écart-type mobiles")
    fig.legend(loc="upper right")
    _save(fig, "06_statistiques_mobiles.png")


def evaluation_figures() -> None:
    ensure_dirs()
    comp = _load(METRICS_DIR / "comparison.json")
    peaks = _load(METRICS_DIR / "peaks.json")
    final = _load(FORECASTS_DIR / "final_forecast.json")
    models = list(comp["models"])
    labels = {m: comp["models"][m]["label"] for m in models}
    best = comp["selection"]["best_model"]

    # Result tables (CSV + Markdown) for the report.
    rows = []
    for m in models:
        for phase in ("validation", "test"):
            for h in HORIZONS:
                r = comp["metrics"][m][phase][str(h)]
                rows.append({"modèle": labels[m], "phase": phase, "horizon_h": h, "MAE": r["mae"], "RMSE": r["rmse"],
                             "MAPE_%": r["mape"], "sMAPE_%": r["smape"]})
    table = pd.DataFrame(rows)
    table.to_csv(METRICS_DIR / "comparison_table.csv", index=False)
    test = table[table.phase == "test"].pivot_table(index="modèle", columns="horizon_h", values=["MAE", "RMSE", "MAPE_%"])
    (METRICS_DIR / "comparison_table_test.md").write_text(test.round(1).to_markdown(), encoding="utf-8")

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
    x = np.arange(len(HORIZONS)); w = 0.8 / len(models)
    for ax, phase in zip(axes, ("validation", "test")):
        for i, m in enumerate(models):
            vals = [comp["metrics"][m][phase][str(h)]["mae"] / 1000 for h in HORIZONS]
            ax.bar(x + i * w - 0.4 + w / 2, vals, w, color=COLORS.get(m), label=labels[m])
        ax.set_xticks(x, [f"{h} h" for h in HORIZONS]); ax.set_title(f"MAE — {phase}"); ax.set_ylabel("GW")
    axes[1].legend(fontsize=7, loc="upper left")
    _save(fig, "07_comparaison_mae.png")

    bts = pd.read_csv(FORECASTS_DIR / "backtests.csv.gz", parse_dates=["origin", "timestamp"])
    test_bt = bts[bts.phase == "test"]
    origin = test_bt.groupby("origin")["actual"].max().idxmax()  # window with the highest observed demand
    sub = test_bt[test_bt.origin == origin]
    fig, ax = plt.subplots(figsize=(10, 3.6))
    obs = sub[sub.model == best]
    ax.plot(obs["timestamp"], obs["actual"] / 1000, color="black", lw=1.4, label="Observé")
    for m in [best, "sarima", "seasonal_naive_168"]:
        if m in models:
            s = sub[sub.model == m]
            ax.plot(s["timestamp"], s["forecast"] / 1000, lw=1, color=COLORS.get(m), label=labels[m])
    ax.axhline(peaks["threshold_mw"] / 1000, color="#dc2626", ls="--", lw=0.8, label="Seuil de pic")
    ax.set_ylabel("GW"); ax.set_title(f"Test : prévision 168 h depuis {pd.Timestamp(origin):%Y-%m-%d %H:%M} UTC"); ax.legend(fontsize=7)
    _save(fig, "08_test_observe_vs_prevu.png")

    diag = _load(METRICS_DIR / "diagnostics" / f"{best}.json")
    fr, fe = diag["fitted_residuals"], diag["forecast_errors"]
    fig, axes = plt.subplots(2, 2, figsize=(11, 6))
    axes[0, 0].plot(pd.to_datetime(fr["series"]["timestamps"]), fr["series"]["values"], lw=0.6)
    axes[0, 0].set_title("Résidus d'ajustement (30 derniers jours)", loc="left")
    axes[0, 1].bar(fr["histogram"]["centers"], fr["histogram"]["counts"], width=np.diff(fr["histogram"]["centers"]).mean())
    axes[0, 1].set_title("Histogramme des résidus d'ajustement", loc="left")
    a = np.array(fr["acf"]); axes[1, 0].vlines(range(len(a)), 0, a, lw=0.8)
    axes[1, 0].axhspan(-fr["acf_conf"], fr["acf_conf"], color="#94a3b8", alpha=0.3); axes[1, 0].set_title("ACF des résidus", loc="left")
    axes[1, 1].plot(range(1, len(fe["bias_by_step"]) + 1), fe["bias_by_step"]); axes[1, 1].axhline(0, color="black", lw=0.6)
    axes[1, 1].set_title("Erreur moyenne de prévision (test) par pas d'horizon", loc="left"); axes[1, 1].set_xlabel("h")
    fig.suptitle(f"Diagnostic des résidus — {labels[best]}")
    _save(fig, "09_diagnostic_residus.png")

    fc = final["models"][best]
    df = pd.read_csv(CLEAN_FILE, parse_dates=["timestamp"]).tail(24 * 7)
    t = pd.to_datetime(fc["timestamps"])
    fig, ax = plt.subplots(figsize=(10, 3.6))
    ax.plot(df["timestamp"], df["load_mw"] / 1000, color="black", lw=1, label="Observé")
    ax.plot(t, np.array(fc["forecast"]) / 1000, color=COLORS.get(best), lw=1.2, label=f"Prévision {labels[best]}")
    ax.fill_between(t, np.array(fc["lower"]) / 1000, np.array(fc["upper"]) / 1000, color=COLORS.get(best), alpha=0.15,
                    label=f"Intervalle {int(final['interval_level'] * 100)} %")
    ax.axhline(peaks["threshold_mw"] / 1000, color="#dc2626", ls="--", lw=0.8, label="Seuil de pic (P95 entraînement)")
    ax.set_ylabel("GW"); ax.set_title("Prévision 168 h après la dernière observation (démonstration historique)"); ax.legend(fontsize=7)
    _save(fig, "10_prevision_finale.png")

