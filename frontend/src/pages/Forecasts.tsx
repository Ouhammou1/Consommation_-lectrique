import { useState } from "react";
import type { Data } from "plotly.js";
import { Download, Info } from "lucide-react";
import { api, exportForecastUrl } from "../services/api";
import { useApi } from "../services/useApi";
import { MODEL_COLORS, fmtDateTime, fmtMW, fmtNum, fmtWeekdayTime, toLocalAxis } from "../services/format";
import type { ForecastResponse, Horizon, ModelId } from "../types/api";
import { HORIZON_OPTIONS, MODEL_OPTIONS } from "../services/constants";
import { Async, Card, Explanation, Segmented, Select, Stat } from "../components/ui";
import { Plot } from "../components/Plot";

function chartData(f: ForecastResponse, single: boolean): Data[] {
  const traces: Data[] = [
    { x: f.history.timestamps.map(toLocalAxis), y: f.history.values, type: "scatter", mode: "lines", name: "Observé",
      line: { color: "#0f172a", width: 1.5 }, hovertemplate: "%{y:,.0f} MW" },
  ];
  for (const b of f.forecasts) {
    const x = b.timestamps.map(toLocalAxis);
    const color = MODEL_COLORS[b.model];
    if (single) {
      traces.push(
        { x, y: b.upper, type: "scatter", mode: "lines", line: { width: 0 }, showlegend: false, hoverinfo: "skip" },
        { x, y: b.lower, type: "scatter", mode: "lines", line: { width: 0 }, fill: "tonexty", fillcolor: `${color}26`,
          name: `Intervalle ${Math.round(f.interval_level * 100)} %`, hoverinfo: "skip" },
      );
    }
    traces.push({ x, y: b.forecast, type: "scatter", mode: "lines", name: b.label, line: { color, width: single ? 2 : 1.4 },
      hovertemplate: "%{y:,.0f} MW" });
  }
  return traces;
}

export default function Forecasts() {
  const [scope, setScope] = useState<"single" | "all">("single");
  const [model, setModel] = useState<ModelId | null>(null);
  const [horizon, setHorizon] = useState<Horizon>(24);
  const models = useApi((init) => api.models(init), []);
  const selected: ModelId | null = model ?? models.data?.best_model ?? null;
  const fc = useApi(
    (init) => api.forecast({ model: scope === "all" ? "all" : (selected ?? "xgboost"), horizon, history_hours: 168 }, init),
    [scope, selected, horizon],
  );

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-end gap-4 rounded-lg border border-slate-200 bg-white p-4">
        <Segmented label="Affichage" value={scope} onChange={setScope}
          options={[{ value: "single", label: "Un modèle" }, { value: "all", label: "Tous les modèles" }]} />
        {scope === "single" && selected && (
          <Select label="Modèle" value={selected} onChange={setModel}
            options={MODEL_OPTIONS.map((o) => ({ ...o, label: o.value === models.data?.best_model ? `${o.label} (meilleur)` : o.label }))} />
        )}
        <Segmented label="Horizon" value={horizon} onChange={setHorizon} options={HORIZON_OPTIONS} />
        <a href={exportForecastUrl(scope === "all" ? "all" : (selected ?? "xgboost"), horizon)}
          className="ml-auto inline-flex items-center gap-1.5 rounded-md border border-slate-300 px-3 py-1.5 text-sm text-slate-700 hover:bg-slate-50">
          <Download className="h-4 w-4" /> Exporter en CSV
        </a>
      </div>

      <Async state={fc}>
        {(f) => {
          const single = scope === "single";
          const block = f.forecasts[0];
          return (
            <>
              <div className="flex items-start gap-2 rounded-lg border border-blue-200 bg-blue-50 p-3 text-sm text-blue-900">
                <Info className="mt-0.5 h-4 w-4 shrink-0" />
                <p>
                  {f.disclaimer} Dernière observation : <strong>{fmtDateTime(f.last_observation)}</strong> (heure de Berlin) ;
                  première heure prévue : <strong>{fmtDateTime(block.timestamps[0])}</strong>.
                </p>
              </div>
              {single && (
                <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-4">
                  <Stat label="Maximum prévu" value={fmtMW(block.max_mw)} hint={fmtWeekdayTime(block.max_timestamp)} />
                  <Stat label="Minimum prévu" value={fmtMW(block.min_mw)} hint={fmtWeekdayTime(block.min_timestamp)} />
                  <Stat label="Modèle" value={block.label} hint={block.model === f.best_model ? "Meilleur modèle en validation" : "Modèle choisi"} />
                  <Stat label="Intervalle de prévision" value={`${Math.round(f.interval_level * 100)} %`}
                    hint={block.interval_type === "native" ? "Intervalle du modèle (gaussien)" : "Empirique (erreurs de validation)"} />
                </div>
              )}
              <Card title={`Prévision sur ${horizon} heures`} subtitle="7 derniers jours observés puis prévision (heure de Berlin)">
                <Plot height={380} data={chartData(f, single)}
                  layout={{ yaxis: { title: { text: "MW" } },
                    shapes: [{ type: "line", xref: "x", yref: "paper", x0: toLocalAxis(f.last_observation), x1: toLocalAxis(f.last_observation), y0: 0, y1: 1, line: { color: "#94a3b8", dash: "dot", width: 1 } }] }} />
                <Explanation>{f.interval_note}</Explanation>
              </Card>
              {!single && (
                <Card title="Maximum et minimum prévus par modèle">
                  <div className="overflow-x-auto">
                    <table className="w-full text-sm">
                      <thead className="text-left text-xs text-slate-500">
                        <tr className="border-b border-slate-200"><th className="py-2">Modèle</th><th>Maximum</th><th>Heure du maximum</th><th>Minimum</th><th>Heure du minimum</th></tr>
                      </thead>
                      <tbody>
                        {f.forecasts.map((b) => (
                          <tr key={b.model} className="border-b border-slate-100">
                            <td className="py-1.5 font-medium">{b.label}{b.model === f.best_model ? " ★" : ""}</td>
                            <td>{fmtMW(b.max_mw)}</td><td>{fmtDateTime(b.max_timestamp)}</td>
                            <td>{fmtMW(b.min_mw)}</td><td>{fmtDateTime(b.min_timestamp)}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </Card>
              )}
              <Card title="Tableau des prévisions" subtitle="Valeurs en MW, heure de Berlin">
                <div className="max-h-96 overflow-auto">
                  <table className="w-full text-sm">
                    <thead className="sticky top-0 bg-white text-left text-xs text-slate-500">
                      <tr className="border-b border-slate-200">
                        <th className="py-2 pr-3">Date et heure</th>
                        {single ? (<><th className="pr-3">Prévision</th><th className="pr-3">Borne basse</th><th>Borne haute</th></>)
                          : f.forecasts.map((b) => <th key={b.model} className="pr-3">{b.label}</th>)}
                      </tr>
                    </thead>
                    <tbody>
                      {block.timestamps.map((t, i) => (
                        <tr key={t} className="border-b border-slate-100">
                          <td className="py-1 pr-3 whitespace-nowrap">{fmtDateTime(t)}</td>
                          {single ? (
                            <><td className="pr-3 font-medium">{fmtNum(block.forecast[i])}</td><td className="pr-3">{fmtNum(block.lower[i])}</td><td>{fmtNum(block.upper[i])}</td></>
                          ) : (
                            f.forecasts.map((b) => <td key={b.model} className="pr-3">{fmtNum(b.forecast[i])}</td>)
                          )}
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </Card>
            </>
          );
        }}
      </Async>
    </div>
  );
}
