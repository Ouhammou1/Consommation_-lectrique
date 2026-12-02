import { useState } from "react";
import type { Data, Shape } from "plotly.js";
import { AlertOctagon, AlertTriangle, CheckCircle2 } from "lucide-react";
import { api } from "../services/api";
import { useApi } from "../services/useApi";
import { fmtDate, fmtDateTime, fmtMW, fmtNum, fmtPct, fmtWeekdayTime, toLocalAxis } from "../services/format";
import type { Horizon, ModelId, PeaksResponse } from "../types/api";
import { Async, Card, Explanation, Segmented, Select, Stat } from "../components/ui";
import { Plot } from "../components/Plot";
import { HORIZON_OPTIONS, MODEL_OPTIONS } from "../services/constants";

const ALERT_STYLE = {
  normal: { cls: "border-emerald-200 bg-emerald-50 text-emerald-900", Icon: CheckCircle2 },
  vigilance: { cls: "border-orange-300 bg-orange-50 text-orange-900", Icon: AlertTriangle },
  alerte: { cls: "border-red-300 bg-red-50 text-red-900", Icon: AlertOctagon },
} as const;

function chart(p: PeaksResponse): { data: Data[]; shapes: Partial<Shape>[] } {
  const x = p.forecast.timestamps.map(toLocalAxis);
  const above = p.forecast.forecast.map((v) => (v >= p.threshold_mw ? v : null));
  const data: Data[] = [
    { x: p.history.timestamps.map(toLocalAxis), y: p.history.values, type: "scatter", mode: "lines", name: "Observé", line: { color: "#0f172a", width: 1.5 } },
    { x, y: p.forecast.upper, type: "scatter", mode: "lines", line: { width: 0 }, showlegend: false, hoverinfo: "skip" },
    { x, y: p.forecast.lower, type: "scatter", mode: "lines", line: { width: 0 }, fill: "tonexty", fillcolor: "#2563eb22", name: "Intervalle 90 %", hoverinfo: "skip" },
    { x, y: p.forecast.forecast, type: "scatter", mode: "lines", name: `Prévision ${p.label}`, line: { color: "#2563eb", width: 2 } },
    { x, y: above, type: "scatter", mode: "markers", name: "Heures au-dessus du seuil", marker: { color: "#dc2626", size: 6 } },
  ];
  const shapes: Partial<Shape>[] = [
    { type: "line", xref: "paper", x0: 0, x1: 1, y0: p.threshold_mw, y1: p.threshold_mw, line: { color: "#dc2626", dash: "dash", width: 1.5 } },
    { type: "line", xref: "paper", x0: 0, x1: 1, y0: p.threshold_mw * 0.97, y1: p.threshold_mw * 0.97, line: { color: "#f97316", dash: "dot", width: 1 } },
    ...p.summary.peak_periods.map((per) => ({
      type: "rect" as const, xref: "x" as const, yref: "paper" as const, x0: toLocalAxis(per.start), x1: toLocalAxis(per.end), y0: 0, y1: 1,
      fillcolor: "#dc2626", opacity: 0.08, line: { width: 0 },
    })),
  ];
  return { data, shapes };
}

const fmtRatio = (v: number | null) => (v == null ? "n.d." : fmtPct(v, 0));

function HistoricalTable({ p }: { p: PeaksResponse }) {
  const ev = p.historical_evaluation;
  const rows = Object.keys(ev.by_model) as ModelId[];
  return (
    <Card title="Performance historique de détection des pics (jeu de test)"
      subtitle={`${ev.n_origins} fenêtres de ${p.horizon} h entre le ${fmtDate(ev.period.start)} et le ${fmtDate(ev.period.end)}, même seuil (${fmtMW(p.threshold_mw)})`}>
      <div className="overflow-x-auto">
        <table className="w-full text-sm">
          <thead className="text-left text-xs text-slate-500">
            <tr className="border-b border-slate-200">
              <th className="py-2 pr-3">Modèle</th><th className="pr-3">Heures de pic observées</th><th className="pr-3">Précision</th><th className="pr-3">Rappel</th>
              <th className="pr-3">F1</th><th className="pr-3">Fausses alertes</th><th className="pr-3">Pics manqués</th>
              <th className="pr-3">Erreur sur le max. de la fenêtre</th><th>Décalage du pic journalier</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((m) => {
              const e = ev.by_model[m];
              return (
                <tr key={m} className={`border-b border-slate-100 ${m === p.model ? "bg-blue-50/60" : ""}`}>
                  <td className="py-1.5 pr-3 font-medium">{ev.labels[m]}</td>
                  <td className="pr-3">{e.observed_peak_hours}</td>
                  <td className="pr-3">{fmtRatio(e.precision)}</td>
                  <td className="pr-3">{fmtRatio(e.recall)}</td>
                  <td className="pr-3">{fmtRatio(e.f1)}</td>
                  <td className="pr-3 text-orange-700">{e.false_alerts}</td>
                  <td className="pr-3 text-red-700">{e.missed_peaks}</td>
                  <td className="pr-3">{fmtMW(e.peak_magnitude_mae_mw)} <span className="text-xs text-slate-500">(biais {fmtMW(e.peak_magnitude_bias_mw)})</span></td>
                  <td>{fmtNum(e.daily_peak_timing_mae_hours, 1)} h</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      <Explanation>
        Précision : part des heures annoncées en pic qui l'étaient vraiment (peu de fausses alertes). Rappel : part des
        heures de pic réelles qui ont été annoncées (peu de pics manqués). L'erreur sur le maximum compare la demande maximale
        prévue et observée dans chaque fenêtre ; le décalage du pic journalier mesure l'écart, en heures, entre l'heure du
        maximum prévu et observé de chaque journée. « n.d. » : non défini lorsqu'aucun pic n'est observé ou annoncé.
      </Explanation>
    </Card>
  );
}

export default function Peaks() {
  const [model, setModel] = useState<ModelId | undefined>(undefined);
  const [horizon, setHorizon] = useState<Horizon>(168);
  const [percentile, setPercentile] = useState(95);
  const [draft, setDraft] = useState("95");
  const peaks = useApi((init) => api.peaks({ model, horizon, percentile }, init), [model, horizon, percentile]);

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-end gap-4 rounded-lg border border-slate-200 bg-white p-4">
        <Select label="Modèle" value={model ?? peaks.data?.model ?? "xgboost"} onChange={setModel} options={MODEL_OPTIONS} />
        <Segmented label="Horizon" value={horizon} onChange={setHorizon} options={HORIZON_OPTIONS} />
        <form className="flex items-end gap-2" onSubmit={(e) => {
          e.preventDefault();
          const v = Number(draft.replace(",", "."));
          if (Number.isFinite(v) && v >= 50 && v <= 99.9) setPercentile(v);
        }}>
          <label className="flex flex-col gap-1 text-xs font-medium text-slate-600">
            Centile du seuil (entraînement)
            <input type="number" min={50} max={99.9} step={0.5} value={draft} onChange={(e) => setDraft(e.target.value)}
              className="w-28 rounded-md border border-slate-300 px-2 py-1.5 text-sm" />
          </label>
          <button type="submit" className="rounded-md bg-blue-600 px-3 py-1.5 text-sm font-medium text-white hover:bg-blue-700">Appliquer</button>
        </form>
      </div>

      <Async state={peaks}>
        {(p) => {
          const style = ALERT_STYLE[p.summary.level];
          const { data, shapes } = chart(p);
          return (
            <>
              <div className={`flex items-start gap-3 rounded-lg border p-3 ${style.cls}`} role="status">
                <style.Icon className="mt-0.5 h-5 w-5 shrink-0" />
                <div>
                  <p className="font-semibold">{p.summary.label}</p>
                  <p className="text-sm">{p.summary.message}</p>
                </div>
              </div>
              <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-4">
                <Stat label="Demande maximale prévue" value={fmtMW(p.summary.max_mw)}
                  tone={p.summary.level === "alerte" ? "danger" : p.summary.level === "vigilance" ? "warning" : "default"} />
                <Stat label="Date et heure du maximum" value={<span className="text-base">{fmtWeekdayTime(p.summary.max_timestamp)}</span>} hint="Heure de Berlin" />
                <Stat label="Seuil de pic" value={fmtMW(p.threshold_mw)} hint={`${fmtPct(p.share_of_training_hours_above)} des heures d'entraînement au-dessus`} />
                <Stat label="Heures de pic prévues" value={p.summary.n_peak_hours} hint={`sur ${p.horizon} h`}
                  tone={p.summary.n_peak_hours > 0 ? "danger" : "default"} />
              </div>
              <Card title="Prévision et seuil de pic" subtitle={p.threshold_source}>
                <Plot height={380} data={data} layout={{ shapes, yaxis: { title: { text: "MW" } } }} />
                <p className="mt-1 text-xs text-slate-500">
                  Ligne rouge : seuil de pic. Ligne orange pointillée : seuil de vigilance (−3 %). Zones rouges : périodes où la
                  prévision dépasse le seuil.
                </p>
                {p.summary.peak_periods.length > 0 && (
                  <ul className="mt-2 space-y-1 text-sm">
                    {p.summary.peak_periods.map((per) => (
                      <li key={per.start} className="text-red-700">
                        {fmtDateTime(per.start)} → {fmtDateTime(per.end)} : jusqu'à {fmtMW(per.max_mw)}
                      </li>
                    ))}
                  </ul>
                )}
                <Explanation>{p.note}</Explanation>
              </Card>
              <HistoricalTable p={p} />
            </>
          );
        }}
      </Async>
    </div>
  );
}
