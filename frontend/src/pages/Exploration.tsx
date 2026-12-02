import { useState } from "react";
import type { Data } from "plotly.js";
import { api } from "../services/api";
import { useApi } from "../services/useApi";
import { fmtDate, fmtMW, fmtNum, fmtP, toLocalAxis } from "../services/format";
import { Async, Badge, Card, Collapsible, Explanation, Segmented } from "../components/ui";
import { Plot } from "../components/Plot";

function HistoryCard() {
  const [range, setRange] = useState({ start: "2020-09-01", end: "2020-09-30" });
  const [draft, setDraft] = useState(range);
  const history = useApi((init) => api.history(range, init), [range.start, range.end]);
  return (
    <Card
      title="Consommation historique"
      subtitle="Choisissez une période ; au-delà de 120 jours, les données sont agrégées par jour."
      actions={
        <form
          className="flex flex-wrap items-end gap-2"
          onSubmit={(e) => {
            e.preventDefault();
            setRange(draft);
          }}
        >
          <label className="flex flex-col text-xs text-slate-600">
            Début
            <input type="date" className="rounded-md border border-slate-300 px-2 py-1 text-sm" min="2015-01-01" max="2020-09-30"
              value={draft.start} onChange={(e) => setDraft({ ...draft, start: e.target.value })} />
          </label>
          <label className="flex flex-col text-xs text-slate-600">
            Fin
            <input type="date" className="rounded-md border border-slate-300 px-2 py-1 text-sm" min="2015-01-01" max="2020-09-30"
              value={draft.end} onChange={(e) => setDraft({ ...draft, end: e.target.value })} />
          </label>
          <button type="submit" className="rounded-md bg-blue-600 px-3 py-1.5 text-sm font-medium text-white hover:bg-blue-700">
            Appliquer
          </button>
        </form>
      }
    >
      <Async state={history}>
        {(h) => (
          <>
            <Plot
              data={[{ x: h.timestamps.map(toLocalAxis), y: h.values, type: "scatter", mode: "lines",
                line: { color: "#2563eb", width: 1 }, name: "Demande", hovertemplate: "%{y:,.0f} MW<extra></extra>" }]}
              layout={{ yaxis: { title: { text: "MW" } }, showlegend: false }}
            />
            <p className="mt-2 text-xs text-slate-500">
              Résolution : {{ hourly: "horaire", daily: "journalière", weekly: "hebdomadaire" }[h.resolution]} · moyenne{" "}
              {fmtMW(h.stats.mean)} · min {fmtMW(h.stats.min)} · max {fmtMW(h.stats.max)} · écart-type {fmtMW(h.stats.std)}
            </p>
          </>
        )}
      </Async>
    </Card>
  );
}

function SeasonalCards() {
  const seas = useApi((init) => api.seasonality(init), []);
  return (
    <Async state={seas}>
      {(s) => (
        <>
          <div className="grid gap-4 lg:grid-cols-2">
            <Card title="Profil journalier" subtitle="Demande moyenne par heure locale">
              <Plot height={280}
                data={[
                  { x: s.hourly_profile.hours, y: s.hourly_profile.weekday, type: "scatter", mode: "lines+markers", name: "Jours ouvrés", line: { color: "#2563eb" } },
                  { x: s.hourly_profile.hours, y: s.hourly_profile.weekend, type: "scatter", mode: "lines+markers", name: "Week-end", line: { color: "#f97316" } },
                ]}
                layout={{ xaxis: { dtick: 2, ticksuffix: " h" }, yaxis: { title: { text: "MW" } } }}
              />
            </Card>
            <Card title="Profil hebdomadaire" subtitle={`Semaine : ${fmtMW(s.weekday_vs_weekend.weekday_mean)} · week-end : ${fmtMW(s.weekday_vs_weekend.weekend_mean)}`}>
              <Plot height={280}
                data={[{ x: s.weekday_profile.days, y: s.weekday_profile.mean, type: "bar", marker: { color: "#3b82f6" }, hovertemplate: "%{y:,.0f} MW<extra></extra>" }]}
                layout={{ yaxis: { title: { text: "MW" }, range: [40000, Math.max(...s.weekday_profile.mean) * 1.05] }, showlegend: false }}
              />
            </Card>
          </div>
          <Card title="Carte de chaleur : heure × jour de la semaine">
            <Plot height={300}
              data={[{ z: s.heatmap.values, x: s.heatmap.hours, y: s.heatmap.days, type: "heatmap", colorscale: "YlOrRd",
                reversescale: false, colorbar: { title: { text: "MW" } }, hovertemplate: "%{y} %{x} h : %{z:,.0f} MW<extra></extra>" }]}
              layout={{ xaxis: { title: { text: "Heure locale" }, dtick: 2 }, yaxis: { autorange: "reversed" }, hovermode: "closest", margin: { l: 84 } }}
            />
            <Explanation>{s.explanation}</Explanation>
          </Card>
          <Collapsible title="Saisonnalité mensuelle et annuelle">
            <div className="grid gap-4 lg:grid-cols-2">
              <Plot height={260}
                data={[{ x: s.monthly_profile.months, y: s.monthly_profile.mean, type: "bar", marker: { color: "#0d9488" }, hovertemplate: "%{y:,.0f} MW<extra></extra>" }]}
                layout={{ yaxis: { title: { text: "MW" }, range: [40000, Math.max(...s.monthly_profile.mean) * 1.05] }, showlegend: false }}
              />
              <Plot height={260}
                data={[
                  { x: s.annual.years, y: s.annual.mean, type: "bar", name: "Moyenne", marker: { color: "#64748b" } },
                  { x: s.annual.years, y: s.annual.max, type: "scatter", mode: "lines+markers", name: "Maximum", line: { color: "#dc2626" } },
                ]}
                layout={{ yaxis: { title: { text: "MW" } } }}
              />
            </div>
            <p className="mt-2 text-xs text-slate-500">L'année 2020 s'arrête fin septembre et inclut la baisse de demande liée au confinement du printemps.</p>
          </Collapsible>
          <Collapsible title="Moyenne et écart-type mobiles (30 jours)">
            <Plot height={280}
              data={[
                { x: s.rolling.timestamps, y: s.rolling.mean, type: "scatter", mode: "lines", name: "Moyenne mobile", line: { color: "#2563eb" } },
                { x: s.rolling.timestamps, y: s.rolling.std, type: "scatter", mode: "lines", name: "Écart-type mobile", yaxis: "y2", line: { color: "#f97316" } },
              ]}
              layout={{ yaxis: { title: { text: "Moyenne (MW)" } }, yaxis2: { title: { text: "Écart-type (MW)" }, overlaying: "y", side: "right", showgrid: false } }}
            />
            <Explanation>{s.rolling.explanation}</Explanation>
          </Collapsible>
        </>
      )}
    </Async>
  );
}

function DecompositionSection() {
  const dec = useApi((init) => api.decomposition(init), []);
  const [view, setView] = useState<"hourly" | "daily">("hourly");
  return (
    <Collapsible title="Décomposition tendance / saisonnalité (STL)">
      <Async state={dec}>
        {(d) => {
          const panels: { key: string; label: string; x: string[]; y: number[] }[] =
            view === "hourly"
              ? [
                  { key: "observed", label: "Observé", x: d.hourly_mstl.timestamps.map(toLocalAxis), y: d.hourly_mstl.observed },
                  { key: "trend", label: "Tendance", x: d.hourly_mstl.timestamps.map(toLocalAxis), y: d.hourly_mstl.trend },
                  { key: "s24", label: "Saison 24 h", x: d.hourly_mstl.timestamps.map(toLocalAxis), y: d.hourly_mstl.seasonal_24 },
                  { key: "s168", label: "Saison 168 h", x: d.hourly_mstl.timestamps.map(toLocalAxis), y: d.hourly_mstl.seasonal_168 },
                  { key: "resid", label: "Résidu", x: d.hourly_mstl.timestamps.map(toLocalAxis), y: d.hourly_mstl.resid },
                ]
              : [
                  { key: "observed", label: "Observé", x: d.daily_stl.timestamps, y: d.daily_stl.observed },
                  { key: "trend", label: "Tendance", x: d.daily_stl.timestamps, y: d.daily_stl.trend },
                  { key: "s7", label: "Saison 7 j", x: d.daily_stl.timestamps, y: d.daily_stl.seasonal_7 },
                  { key: "resid", label: "Résidu", x: d.daily_stl.timestamps, y: d.daily_stl.resid },
                ];
          const n = panels.length;
          const data: Data[] = panels.map((p, i) => ({
            x: p.x, y: p.y, type: "scatter", mode: "lines", name: p.label, line: { width: 1, color: i === 0 ? "#334155" : "#2563eb" },
            xaxis: "x", yaxis: i === 0 ? "y" : (`y${i + 1}` as "y2"),
          }));
          const layout: Record<string, unknown> = { grid: { rows: n, columns: 1, pattern: "coupled" }, showlegend: false, margin: { l: 64, r: 16, t: 8, b: 32 } };
          panels.forEach((p, i) => {
            layout[i === 0 ? "yaxis" : `yaxis${i + 1}`] = { title: { text: p.label, font: { size: 11 } }, gridcolor: "#f1f5f9" };
          });
          return (
            <div className="space-y-3">
              <Segmented value={view} onChange={setView}
                options={[{ value: "hourly", label: "Horaire (MSTL, 8 semaines)" }, { value: "daily", label: "Journalière (STL)" }]} />
              <Plot height={n * 130} data={data} layout={layout} />
              {view === "hourly" && (
                <p className="text-xs text-slate-500">
                  Force de la saisonnalité journalière : <strong>{fmtNum(d.hourly_mstl.strength_daily, 2)}</strong> ·
                  hebdomadaire : <strong>{fmtNum(d.hourly_mstl.strength_weekly, 2)}</strong> (0 = absente, 1 = très marquée)
                </p>
              )}
              <Explanation>{d.explanation}</Explanation>
            </div>
          );
        }}
      </Async>
    </Collapsible>
  );
}

function AcfSection() {
  const acf = useApi((init) => api.acfPacf(init), []);
  const [key, setKey] = useState("brute");
  return (
    <Collapsible title="Autocorrélation (ACF et PACF)">
      <Async state={acf}>
        {(a) => {
          const s = a.series.find((x) => x.key === key) ?? a.series[0];
          const bars = (vals: number[], color: string): Data[] => [
            { x: vals.map((_, i) => i), y: vals, type: "bar", marker: { color }, hovertemplate: "retard %{x} : %{y:.3f}<extra></extra>" },
          ];
          const band = { shapes: [{ type: "rect" as const, xref: "paper" as const, x0: 0, x1: 1, y0: -s.conf, y1: s.conf, fillcolor: "#94a3b8", opacity: 0.25, line: { width: 0 } }] };
          return (
            <div className="space-y-3">
              <Segmented value={key} onChange={setKey} options={a.series.map((x) => ({ value: x.key, label: x.label }))} />
              <div className="grid gap-4 lg:grid-cols-2">
                <div>
                  <p className="text-xs font-medium text-slate-600">ACF (retards 0 à 170 h)</p>
                  <Plot height={240} data={bars(s.acf, "#2563eb")} layout={{ ...band, showlegend: false, hovermode: "closest", xaxis: { dtick: 24 } }} />
                </div>
                <div>
                  <p className="text-xs font-medium text-slate-600">PACF (retards 0 à 72 h)</p>
                  <Plot height={240} data={bars(s.pacf, "#7c3aed")} layout={{ ...band, showlegend: false, hovermode: "closest", xaxis: { dtick: 24 } }} />
                </div>
              </div>
              <Explanation>{a.explanation}</Explanation>
            </div>
          );
        }}
      </Async>
    </Collapsible>
  );
}

function StationaritySection() {
  const st = useApi((init) => api.stationarity(init), []);
  return (
    <Collapsible title="Tests de stationnarité (ADF et KPSS)">
      <Async state={st}>
        {(s) => (
          <div className="space-y-3">
            <Explanation>{s.explanation}</Explanation>
            <div className="overflow-x-auto">
              <table className="w-full text-sm">
                <thead className="text-left text-xs text-slate-500">
                  <tr className="border-b border-slate-200">
                    <th className="py-2 pr-3">Série</th><th className="pr-3">ADF (stat.)</th><th className="pr-3">p-valeur ADF</th>
                    <th className="pr-3">KPSS (stat.)</th><th className="pr-3">p-valeur KPSS</th><th>Conclusion</th>
                  </tr>
                </thead>
                <tbody>
                  {s.tests.map((t) => (
                    <tr key={t.key} className="border-b border-slate-100 align-top">
                      <td className="py-2 pr-3 font-medium">{t.label}</td>
                      <td className="pr-3">{fmtNum(t.adf.statistic, 2)}</td>
                      <td className="pr-3">{fmtP(t.adf.p_value)}</td>
                      <td className="pr-3">{fmtNum(t.kpss.statistic, 3)}</td>
                      <td className="pr-3">{fmtNum(t.kpss.p_value, 3)}</td>
                      <td>
                        <Badge tone={t.verdict === "stationnaire" ? "green" : t.verdict === "non stationnaire" ? "red" : "orange"}>{t.verdict}</Badge>
                        <p className="mt-1 text-xs text-slate-500">{t.interpretation}</p>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <p className="text-xs text-slate-500">
              Échantillon : {fmtDate(s.sample.start)} → {fmtDate(s.sample.end)} ({s.sample.n_obs.toLocaleString("fr-FR")} h, période
              d'entraînement uniquement). La p-valeur KPSS est bornée entre 0,01 et 0,10 par les tables du test.
            </p>
            <div className="rounded-md bg-slate-50 p-3 text-sm text-slate-700">{s.conclusion}</div>
          </div>
        )}
      </Async>
    </Collapsible>
  );
}

function QualityCard() {
  const q = useApi((init) => api.quality(init), []);
  return (
    <Card title="Qualité des données">
      <Async state={q}>
        {(d) => (
          <div className="space-y-3">
            <div className="grid grid-cols-2 gap-2 text-sm sm:grid-cols-3 lg:grid-cols-6">
              {[
                ["Observations", d.n_observations.toLocaleString("fr-FR")],
                ["Valeurs manquantes", d.n_missing_values],
                ["Horodatages dupliqués", d.n_duplicates],
                ["Intervalles irréguliers", d.n_irregular_intervals],
                ["Erreurs de mesure", d.n_data_errors],
                ["Valeurs imputées", d.n_imputed],
              ].map(([k, v]) => (
                <div key={String(k)} className="rounded-md bg-slate-50 px-3 py-2">
                  <p className="text-xs text-slate-500">{k}</p>
                  <p className="font-semibold">{v}</p>
                </div>
              ))}
            </div>
            <p className="text-sm text-slate-600">
              Période : {fmtDate(d.start)} → {fmtDate(d.end)} · valeurs extrêmes (règle IQR, diagnostic uniquement) :{" "}
              {d.extreme_values_iqr.n_high} hautes, {d.extreme_values_iqr.n_low} basses. Les pics élevés sont des demandes
              réelles et sont conservés.
            </p>
            <details className="text-sm text-slate-600">
              <summary className="cursor-pointer font-medium text-slate-700">Opérations de prétraitement</summary>
              <ul className="mt-2 list-disc space-y-1 pl-5">
                {d.operations.map((o) => <li key={o}>{o}</li>)}
              </ul>
            </details>
          </div>
        )}
      </Async>
    </Card>
  );
}

export default function Exploration() {
  return (
    <div className="space-y-4">
      <HistoryCard />
      <SeasonalCards />
      <DecompositionSection />
      <AcfSection />
      <StationaritySection />
      <QualityCard />
    </div>
  );
}
