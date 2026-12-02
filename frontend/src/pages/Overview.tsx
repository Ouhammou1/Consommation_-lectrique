import { Info } from "lucide-react";
import { api } from "../services/api";
import { useApi } from "../services/useApi";
import { fmtDate, fmtDateTime, fmtGW, fmtMW, toLocalAxis } from "../services/format";
import { Async, Card, ErrorBox, Explanation, Loading, Stat } from "../components/ui";
import { Plot } from "../components/Plot";

export default function Overview() {
  const info = useApi((init) => api.datasetInfo(init), []);
  const history = useApi((init) => api.history({ resolution: "daily" }, init), []);
  const comparison = useApi((init) => api.comparison(init), []);

  return (
    <div className="space-y-4">
      {info.loading && !info.data && <Loading />}
      {info.error && <ErrorBox message={info.error} onRetry={info.reload} />}
      {info.data && (
        <>
          <div className="flex items-start gap-2 rounded-lg border border-blue-200 bg-blue-50 p-3 text-sm text-blue-900">
            <Info className="mt-0.5 h-4 w-4 shrink-0" />
            <p>
              Démonstration de prévision historique. Dernière observation disponible :{" "}
              <strong>{fmtDateTime(info.data.summary.end)}</strong> (heure de Berlin). Les prévisions démarrent juste
              après cette date.
            </p>
          </div>
          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-4">
            <Stat
              label="Dernière demande observée"
              value={fmtMW(info.data.summary.last_value_mw)}
              hint={fmtDateTime(info.data.summary.end)}
            />
            <Stat
              label="Demande moyenne"
              value={fmtMW(info.data.summary.mean_mw)}
              hint={`${fmtDate(info.data.summary.start)} → ${fmtDate(info.data.summary.end)}`}
            />
            <Stat
              label="Maximum historique"
              value={fmtMW(info.data.summary.max_mw)}
              hint={fmtDateTime(info.data.summary.max_timestamp)}
            />
            {comparison.data ? (
              <Stat
                label="Meilleur modèle (validation)"
                value={comparison.data.selection.best_label}
                hint={`MAE moyenne validation : ${fmtMW(comparison.data.selection.validation_ranking[0].mean_mae)}`}
                tone="success"
              />
            ) : (
              <Stat
                label="Meilleur modèle"
                value="—"
                hint={comparison.error ?? "Chargement…"}
              />
            )}
          </div>
        </>
      )}

      <Card title="Demande électrique historique" subtitle="Moyenne journalière, heure locale allemande">
        <Async state={history} empty={(d) => d.values.length === 0}>
          {(h) => (
            <Plot
              height={340}
              data={[
                {
                  x: h.timestamps.map(toLocalAxis),
                  y: h.values,
                  type: "scatter",
                  mode: "lines",
                  line: { color: "#2563eb", width: 1 },
                  name: "Demande journalière moyenne",
                  hovertemplate: "%{y:,.0f} MW<extra></extra>",
                },
              ]}
              layout={{ yaxis: { title: { text: "MW" } }, showlegend: false }}
            />
          )}
        </Async>
      </Card>

      <Card title="À propos de l'analyse">
        <div className="space-y-2">
          <Explanation>
            L'application étudie la charge électrique horaire réelle de l'Allemagne (source ENTSO-E via Open Power System
            Data) afin de prévoir la demande des 24, 48 et 168 prochaines heures et d'anticiper les pics de consommation.
          </Explanation>
          <Explanation>
            Sept modèles sont comparés : trois références naïves, Holt-Winters, SARIMA, Random Forest et XGBoost. Les
            données sont découpées chronologiquement (70 % entraînement, 15 % validation, 15 % test) ; le meilleur modèle
            est choisi sur la validation puis évalué une seule fois sur le test.
          </Explanation>
          {comparison.data && (
            <ul className="grid gap-1 text-sm text-slate-600 sm:grid-cols-3">
              {(["train", "validation", "test"] as const).map((k) => [k, comparison.data!.splits[k]] as const).map(([k, seg]) => (
                <li key={k} className="rounded-md bg-slate-50 px-3 py-2">
                  <span className="font-medium text-slate-800">
                    {{ train: "Entraînement", validation: "Validation", test: "Test" }[k]}
                  </span>
                  <br />
                  {fmtDate(seg.start)} → {fmtDate(seg.end)}
                </li>
              ))}
            </ul>
          )}
          {info.data && (
            <p className="text-xs text-slate-500">
              Écart-type de la demande : {fmtGW(info.data.summary.std_mw)} · minimum : {fmtMW(info.data.summary.min_mw)}{" "}
              ({fmtDateTime(info.data.summary.min_timestamp)}) · {info.data.summary.n_observations.toLocaleString("fr-FR")}{" "}
              observations horaires.
            </p>
          )}
        </div>
      </Card>
    </div>
  );
}
