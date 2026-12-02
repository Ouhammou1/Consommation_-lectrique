import { useMemo, useState } from "react";
import type { Data } from "plotly.js";
import { Trophy } from "lucide-react";
import { api } from "../services/api";
import { useApi } from "../services/useApi";
import { MODEL_COLORS, fmtDate, fmtDateTime, fmtMW, fmtNum, fmtP, fmtPct, toLocalAxis } from "../services/format";
import type { Comparison as ComparisonData, Diagnostics, Horizon, ModelId } from "../types/api";
import { Async, Badge, Card, Collapsible, Explanation, Segmented, Select } from "../components/ui";
import { Plot } from "../components/Plot";
import { HORIZON_OPTIONS, MODEL_OPTIONS } from "../services/constants";

type MetricKey = "mae" | "rmse" | "mape" | "smape";
const METRICS: { value: MetricKey; label: string }[] = [
  { value: "mae", label: "MAE" },
  { value: "rmse", label: "RMSE" },
  { value: "mape", label: "MAPE" },
  { value: "smape", label: "sMAPE" },
];
const fmtMetric = (k: MetricKey, v: number) => (k === "mape" || k === "smape" ? `${fmtNum(v, 2)} %` : fmtNum(v));

function SelectionCard({ c }: { c: ComparisonData }) {
  return (
    <Card>
      <div className="flex items-start gap-3">
        <Trophy className="mt-0.5 h-5 w-5 text-emerald-600" />
        <div className="space-y-1">
          <h2 className="text-sm font-semibold text-slate-900">Modèle retenu : {c.selection.best_label}</h2>
          <Explanation>{c.selection.justification}</Explanation>
          <p className="text-xs text-slate-500">
            Critère : {c.selection.criterion}. Meilleur modèle par horizon (validation) :{" "}
            {Object.entries(c.selection.best_per_horizon_validation)
              .map(([h, m]) => `${h} h → ${c.models[m].label}`)
              .join(" · ")}
          </p>
        </div>
      </div>
    </Card>
  );
}

function MetricsSection({ c }: { c: ComparisonData }) {
  const [horizon, setHorizon] = useState<Horizon>(24);
  const [metric, setMetric] = useState<MetricKey>("mae");
  const models = c.selection.validation_ranking.map((r) => r.model);
  const h = String(horizon);
  const best = c.selection.best_model;
  const data: Data[] = (["validation", "test"] as const).map((phase) => ({
    x: models.map((m) => c.models[m].label),
    y: models.map((m) => c.metrics[m][phase][h][metric]),
    type: "bar",
    name: phase === "validation" ? "Validation" : "Test",
    marker: { color: phase === "validation" ? "#93c5fd" : "#2563eb" },
  }));
  const minTest = Math.min(...models.map((m) => c.metrics[m].test[h][metric]));
  return (
    <Card title="Erreurs de prévision" subtitle={`Walk-forward : ${c.n_origins.validation} origines en validation, ${c.n_origins.test} en test, mêmes horodatages pour tous les modèles`}
      actions={<div className="flex flex-wrap gap-3">
        <Segmented value={horizon} onChange={setHorizon} options={HORIZON_OPTIONS} />
        <Segmented value={metric} onChange={setMetric} options={METRICS} />
      </div>}>
      <Plot height={300} data={data}
        layout={{ barmode: "group", yaxis: { title: { text: metric === "mape" || metric === "smape" ? "%" : "MW" } }, hovermode: "closest" }} />
      <div className="mt-3 overflow-x-auto">
        <table className="w-full text-sm">
          <thead className="text-left text-xs text-slate-500">
            <tr className="border-b border-slate-200">
              <th className="py-2 pr-3">Modèle (classé par validation)</th>
              {METRICS.map((m) => <th key={m.value} className="pr-3">{m.label} val.</th>)}
              {METRICS.map((m) => <th key={m.value} className="pr-3">{m.label} test</th>)}
              <th className="pr-3">Entraînement</th><th>Prévision / origine</th>
            </tr>
          </thead>
          <tbody>
            {models.map((m) => (
              <tr key={m} className={`border-b border-slate-100 ${m === best ? "bg-emerald-50/60" : ""}`}>
                <td className="py-1.5 pr-3 font-medium whitespace-nowrap">
                  {c.models[m].label} {m === best && <Badge tone="green">retenu</Badge>}
                  <span className="block text-xs font-normal text-slate-500">{c.models[m].family}</span>
                </td>
                {METRICS.map((k) => <td key={k.value} className="pr-3">{fmtMetric(k.value, c.metrics[m].validation[h][k.value])}</td>)}
                {METRICS.map((k) => (
                  <td key={k.value} className={`pr-3 ${k.value === metric && c.metrics[m].test[h][metric] === minTest ? "font-semibold text-blue-700" : ""}`}>
                    {fmtMetric(k.value, c.metrics[m].test[h][k.value])}
                  </td>
                ))}
                <td className="pr-3 whitespace-nowrap">{fmtNum(c.models[m].fit_seconds.test, 2)} s</td>
                <td className="whitespace-nowrap">{fmtNum(c.models[m].predict_seconds_per_origin.test, 3)} s</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="mt-2 text-xs text-slate-500">
        MAE et RMSE en MW. Les métriques sont calculées sur les {h} premières heures de chaque origine. Le temps
        d'entraînement correspond à l'ajustement sur la fenêtre de test (hors recherche d'hyperparamètres).
      </p>
    </Card>
  );
}

function BacktestSection({ best }: { best: ModelId }) {
  const [origin, setOrigin] = useState<string | undefined>(undefined);
  const [model, setModel] = useState<ModelId | "all">(best);
  const bt = useApi((init) => api.backtest({ origin, models: model === "all" ? undefined : model }, init), [origin, model]);
  return (
    <Card title="Observé et prévu sur le jeu de test" subtitle="Prévision à 168 h depuis une origine du test (par défaut : la semaine la plus chargée)">
      <Async state={bt}>
        {(b) => {
          const x = b.timestamps.map(toLocalAxis);
          const traces: Data[] = [];
          if (b.series.length === 1) {
            const s = b.series[0];
            traces.push(
              { x, y: s.upper, type: "scatter", mode: "lines", line: { width: 0 }, showlegend: false, hoverinfo: "skip" },
              { x, y: s.lower, type: "scatter", mode: "lines", line: { width: 0 }, fill: "tonexty", fillcolor: `${MODEL_COLORS[s.model]}26`, name: "Intervalle 90 %", hoverinfo: "skip" },
            );
          }
          traces.push({ x, y: b.actual, type: "scatter", mode: "lines", name: "Observé", line: { color: "#0f172a", width: 1.8 } });
          for (const s of b.series) traces.push({ x, y: s.forecast, type: "scatter", mode: "lines", name: s.label, line: { color: MODEL_COLORS[s.model], width: 1.3 } });
          return (
            <div className="space-y-3">
              <div className="flex flex-wrap gap-3">
                <Select label="Origine (dernière heure observée)" value={b.origin} onChange={(v) => setOrigin(v)}
                  options={b.origins.map((o) => ({ value: o, label: fmtDateTime(o) }))} />
                <Select<ModelId | "all"> label="Modèle" value={model} onChange={setModel}
                  options={[...MODEL_OPTIONS, { value: "all", label: "Tous les modèles" }]} />
              </div>
              <Plot height={340} data={traces} layout={{ yaxis: { title: { text: "MW" } } }} />
            </div>
          );
        }}
      </Async>
    </Card>
  );
}

function DiagnosticsView({ d }: { d: Diagnostics }) {
  const [tab, setTab] = useState<"fitted" | "errors">("errors");
  const fr = d.fitted_residuals;
  const fe = d.forecast_errors;
  const acfBand = { shapes: [{ type: "rect" as const, xref: "paper" as const, x0: 0, x1: 1, y0: -fr.acf_conf, y1: fr.acf_conf, fillcolor: "#94a3b8", opacity: 0.25, line: { width: 0 } }] };
  return (
    <div className="space-y-3">
      <Segmented value={tab} onChange={setTab}
        options={[{ value: "errors", label: "Erreurs de prévision (test, hors échantillon)" }, { value: "fitted", label: "Résidus d'ajustement (entraînement)" }]} />
      {tab === "fitted" ? (
        <>
          {fr.note && <p className="text-xs text-slate-500">{fr.note}</p>}
          <div className="grid gap-4 lg:grid-cols-2">
            <div><p className="text-xs font-medium text-slate-600">Résidus (30 derniers jours de la fenêtre)</p>
              <Plot height={220} data={[{ x: fr.series.timestamps.map(toLocalAxis), y: fr.series.values, type: "scatter", mode: "lines", line: { width: 0.8, color: "#2563eb" } }]} layout={{ showlegend: false }} /></div>
            <div><p className="text-xs font-medium text-slate-600">Histogramme</p>
              <Plot height={220} data={[{ x: fr.histogram.centers, y: fr.histogram.counts, type: "bar", marker: { color: "#64748b" } }]} layout={{ showlegend: false, bargap: 0.02, hovermode: "closest" }} /></div>
            <div><p className="text-xs font-medium text-slate-600">ACF des résidus</p>
              <Plot height={220} data={[{ x: fr.acf.map((_, i) => i), y: fr.acf, type: "bar", marker: { color: "#7c3aed" } }]} layout={{ ...acfBand, showlegend: false, hovermode: "closest", xaxis: { dtick: 24 } }} /></div>
            <div className="text-sm">
              <p className="text-xs font-medium text-slate-600">Statistiques et test de Ljung-Box</p>
              <table className="mt-2 w-full">
                <tbody>
                  <tr className="border-b border-slate-100"><td className="py-1">Moyenne des résidus</td><td>{fmtMW(fr.mean)}</td></tr>
                  <tr className="border-b border-slate-100"><td className="py-1">Écart-type</td><td>{fmtMW(fr.std)}</td></tr>
                  <tr className="border-b border-slate-100"><td className="py-1">Asymétrie / kurtosis excédentaire</td><td>{fmtNum(fr.skewness, 2)} / {fmtNum(fr.excess_kurtosis, 2)}</td></tr>
                  {fr.ljung_box.map((l) => (
                    <tr key={l.lag} className="border-b border-slate-100"><td className="py-1">Ljung-Box, retard {l.lag}</td><td>Q = {fmtNum(l.statistic)} · p = {fmtP(l.p_value)}</td></tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </>
      ) : (
        <div className="grid gap-4 lg:grid-cols-2">
          <div><p className="text-xs font-medium text-slate-600">Erreur moyenne par pas d'horizon (observé − prévu)</p>
            <Plot height={220} data={[{ x: fe.bias_by_step.map((_, i) => i + 1), y: fe.bias_by_step, type: "scatter", mode: "lines", line: { color: "#2563eb" } }]}
              layout={{ showlegend: false, xaxis: { title: { text: "h" }, dtick: 24 }, yaxis: { title: { text: "MW" } } }} /></div>
          <div><p className="text-xs font-medium text-slate-600">Histogramme des erreurs</p>
            <Plot height={220} data={[{ x: fe.histogram.centers, y: fe.histogram.counts, type: "bar", marker: { color: "#64748b" } }]} layout={{ showlegend: false, bargap: 0.02, hovermode: "closest" }} /></div>
          <div><p className="text-xs font-medium text-slate-600">Erreur moyenne par heure locale</p>
            <Plot height={220} data={[{ x: fe.bias_by_hour.hours, y: fe.bias_by_hour.values, type: "bar", marker: { color: fe.bias_by_hour.values.map((v) => (v > 0 ? "#f97316" : "#3b82f6")) } }]}
              layout={{ showlegend: false, hovermode: "closest", xaxis: { dtick: 2 } }} /></div>
          <div className="text-sm">
            <p className="text-xs font-medium text-slate-600">Biais (erreur moyenne)</p>
            <table className="mt-2 w-full"><tbody>
              <tr className="border-b border-slate-100"><td className="py-1">Erreur moyenne globale</td><td>{fmtMW(fe.mean)}</td></tr>
              <tr className="border-b border-slate-100"><td className="py-1">Part d'heures sous-estimées</td><td>{fmtPct(fe.share_underestimation)}</td></tr>
              {Object.entries(fe.bias_by_horizon).map(([h, v]) => (
                <tr key={h} className="border-b border-slate-100"><td className="py-1">Biais à {h} h</td><td>{fmtMW(v)}</td></tr>
              ))}
            </tbody></table>
            <p className="mt-2 text-xs text-slate-500">Erreur positive = sous-estimation (orange), négative = surestimation (bleu).
              Les erreurs multi-horizons sont autocorrélées par construction : le test de Ljung-Box ne s'applique qu'aux résidus d'ajustement.</p>
          </div>
        </div>
      )}
      <div className="rounded-md bg-slate-50 p-3">
        <p className="text-xs font-semibold text-slate-700">Interprétation</p>
        <ul className="mt-1 list-disc space-y-1 pl-5 text-sm text-slate-700">{d.interpretation.map((t) => <li key={t}>{t}</li>)}</ul>
      </div>
    </div>
  );
}

function DiagnosticsSection({ best }: { best: ModelId }) {
  const [model, setModel] = useState<ModelId>(best);
  const diag = useApi((init) => api.diagnostics(model, init), [model]);
  return (
    <Card title="Diagnostic des résidus" actions={<Select label="Modèle" value={model} onChange={setModel} options={MODEL_OPTIONS} />}>
      <Async state={diag}>{(d) => <DiagnosticsView d={d} />}</Async>
    </Card>
  );
}

function IntervalsSection({ c }: { c: ComparisonData }) {
  const rows = useMemo(() => c.selection.validation_ranking.map((r) => r.model), [c]);
  return (
    <Collapsible title={`Couverture des intervalles de prévision ${Math.round(c.interval_level * 100)} % sur le test`}>
      <div className="overflow-x-auto">
        <table className="w-full text-sm">
          <thead className="text-left text-xs text-slate-500">
            <tr className="border-b border-slate-200"><th className="py-2 pr-3">Modèle</th><th className="pr-3">Type</th>
              {c.horizons.map((h) => <th key={h} className="pr-3">Couverture {h} h</th>)}<th>Largeur moy. 168 h</th></tr>
          </thead>
          <tbody>
            {rows.map((m) => {
              const iv = c.intervals[m];
              const cov = iv.type === "native" && iv.test_coverage_native ? iv.test_coverage_native : iv.test_coverage_empirical;
              return (
                <tr key={m} className="border-b border-slate-100">
                  <td className="py-1.5 pr-3 font-medium">{c.models[m].label}</td>
                  <td className="pr-3">{iv.type === "native" ? "Modèle (gaussien)" : "Empirique"}</td>
                  {c.horizons.map((h) => {
                    const v = cov[String(h)].coverage;
                    return <td key={h} className={`pr-3 ${Math.abs(v - c.interval_level) > 0.1 ? "text-orange-600" : ""}`}>{fmtPct(v)}</td>;
                  })}
                  <td>{fmtMW(cov["168"].mean_width)}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      <Explanation>
        Une couverture proche de {Math.round(c.interval_level * 100)} % signifie que l'intervalle contient la valeur observée
        aussi souvent qu'annoncé. Les intervalles empiriques sont calibrés sur les erreurs de validation, horizon par horizon ;
        une couverture plus faible sur le test signale que les erreurs y sont plus grandes (changement de régime, ex. 2020).
        Ce sont des estimations, pas des garanties.
      </Explanation>
    </Collapsible>
  );
}

function ModelDetails() {
  const models = useApi((init) => api.models(init), []);
  return (
    <Collapsible title="Hyperparamètres et protocole">
      <Async state={models}>
        {(m) => (
          <div className="space-y-3 text-sm">
            <p className="text-slate-600">
              Mode d'évaluation : <strong>{m.mode}</strong>. Fenêtre d'entraînement commune à tous les modèles :{" "}
              {Object.entries(m.training_windows).map(([k, w]) => `${k} : ${fmtDate(w.start)} → ${fmtDate(w.end)}`).join(" · ")}.
            </p>
            <div className="grid gap-3 md:grid-cols-2">
              {m.models.map((x) => (
                <div key={x.id} className="rounded-md border border-slate-200 p-3">
                  <p className="font-medium">{x.label} {x.is_best && <Badge tone="green">retenu</Badge>}</p>
                  <ul className="mt-1 space-y-0.5 text-xs text-slate-600">
                    {Object.entries(x.hyperparameters).map(([k, v]) => (
                      <li key={k}><span className="text-slate-500">{k} :</span> {typeof v === "object" ? JSON.stringify(v) : String(v)}</li>
                    ))}
                    {x.search_seconds > 0 && <li><span className="text-slate-500">durée de la sélection :</span> {fmtNum(x.search_seconds, 1)} s</li>}
                  </ul>
                </div>
              ))}
            </div>
          </div>
        )}
      </Async>
    </Collapsible>
  );
}

export default function Comparison() {
  const comp = useApi((init) => api.comparison(init), []);
  return (
    <Async state={comp}>
      {(c) => (
        <div className="space-y-4">
          <SelectionCard c={c} />
          <MetricsSection c={c} />
          <BacktestSection best={c.selection.best_model} />
          <DiagnosticsSection best={c.selection.best_model} />
          <IntervalsSection c={c} />
          <ModelDetails />
          <p className="text-xs text-slate-500">
            Découpage : entraînement {fmtDate(c.splits.train.start)} → {fmtDate(c.splits.train.end)}, validation{" "}
            {fmtDate(c.splits.validation.start)} → {fmtDate(c.splits.validation.end)}, test {fmtDate(c.splits.test.start)} →{" "}
            {fmtDate(c.splits.test.end)}. Résultats générés le {fmtDateTime(c.generated_at)}.
          </p>
        </div>
      )}
    </Async>
  );
}
