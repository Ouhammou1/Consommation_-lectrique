import { useEffect, useRef } from "react";
import Plotly from "plotly.js-cartesian-dist-min";
import type { Data, Layout } from "plotly.js";

// Minimal French locale for Plotly (month/day names, decimal comma, thin-space thousands).
Plotly.register({
  moduleType: "locale",
  name: "fr",
  dictionary: {},
  format: {
    days: ["Dimanche", "Lundi", "Mardi", "Mercredi", "Jeudi", "Vendredi", "Samedi"],
    shortDays: ["Dim", "Lun", "Mar", "Mer", "Jeu", "Ven", "Sam"],
    months: ["Janvier", "Février", "Mars", "Avril", "Mai", "Juin", "Juillet", "Août", "Septembre", "Octobre", "Novembre", "Décembre"],
    shortMonths: ["Janv", "Févr", "Mars", "Avr", "Mai", "Juin", "Juil", "Août", "Sept", "Oct", "Nov", "Déc"],
    date: "%d/%m/%Y",
    decimal: ",",
    thousands: " ",
  },
} as unknown as Parameters<typeof Plotly.register>[0]);

const BASE_LAYOUT: Partial<Layout> = {
  margin: { l: 56, r: 16, t: 16, b: 40 },
  paper_bgcolor: "#ffffff",
  plot_bgcolor: "#ffffff",
  font: { family: "Inter, system-ui, sans-serif", size: 12, color: "#334155" },
  xaxis: { gridcolor: "#f1f5f9", linecolor: "#e2e8f0", zeroline: false },
  yaxis: { gridcolor: "#f1f5f9", linecolor: "#e2e8f0", zeroline: false },
  legend: { orientation: "h", y: -0.18, x: 0 },
  hovermode: "x unified",
  separators: ", ",
};

interface Props {
  data: Data[];
  layout?: Partial<Layout>;
  height?: number;
}

/** Thin wrapper around Plotly (cartesian bundle) with a light, consistent style. */
export function Plot({ data, layout = {}, height = 320 }: Props) {
  const ref = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    const merged: Partial<Layout> = {
      ...BASE_LAYOUT,
      ...layout,
      height,
      xaxis: { ...BASE_LAYOUT.xaxis, ...layout.xaxis },
      yaxis: { ...BASE_LAYOUT.yaxis, ...layout.yaxis },
      margin: { ...BASE_LAYOUT.margin, ...layout.margin },
    };
    Plotly.react(el, data, merged, { responsive: true, displaylogo: false, locale: "fr" });
  }, [data, layout, height]);

  useEffect(() => {
    const el = ref.current;
    return () => {
      if (el) Plotly.purge(el);
    };
  }, []);

  return <div ref={ref} className="w-full" style={{ minHeight: height }} />;
}
