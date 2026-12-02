import type { ModelId } from "../types/api";

const TZ = "Europe/Berlin";

export const MODEL_COLORS: Record<ModelId, string> = {
  naive: "#9ca3af",
  seasonal_naive_24: "#6b7280",
  seasonal_naive_168: "#374151",
  holt_winters: "#0d9488",
  sarima: "#7c3aed",
  random_forest: "#16a34a",
  xgboost: "#2563eb",
};

const nf0 = new Intl.NumberFormat("fr-FR", { maximumFractionDigits: 0 });
const nf1 = new Intl.NumberFormat("fr-FR", { maximumFractionDigits: 1, minimumFractionDigits: 1 });

export const fmtMW = (v: number | null | undefined) => (v == null || Number.isNaN(v) ? "—" : `${nf0.format(v)} MW`);
export const fmtGW = (v: number | null | undefined) => (v == null || Number.isNaN(v) ? "—" : `${nf1.format(v / 1000)} GW`);
export const fmtNum = (v: number | null | undefined, digits = 0) =>
  v == null || Number.isNaN(v)
    ? "—"
    : new Intl.NumberFormat("fr-FR", { maximumFractionDigits: digits, minimumFractionDigits: digits }).format(v);
export const fmtPct = (v: number | null | undefined, digits = 1) =>
  v == null || Number.isNaN(v) ? "—" : `${fmtNum(v * 100, digits)} %`;
export const fmtP = (p: number) => (p < 0.001 ? "< 0,001" : fmtNum(p, 3));

/** Date/time in German local time, e.g. "30/09/2020 01:00". */
export function fmtDateTime(iso: string): string {
  return new Intl.DateTimeFormat("fr-FR", {
    timeZone: TZ,
    day: "2-digit",
    month: "2-digit",
    year: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  }).format(new Date(iso));
}

export function fmtDate(iso: string): string {
  return new Intl.DateTimeFormat("fr-FR", { timeZone: TZ, day: "2-digit", month: "short", year: "numeric" }).format(
    new Date(iso),
  );
}

export function fmtWeekdayTime(iso: string): string {
  return new Intl.DateTimeFormat("fr-FR", {
    timeZone: TZ,
    weekday: "long",
    day: "numeric",
    month: "long",
    hour: "2-digit",
    minute: "2-digit",
  }).format(new Date(iso));
}

/** Plotly displays dates without timezone: convert UTC ISO strings to local "YYYY-MM-DD HH:mm". */
export function toLocalAxis(iso: string): string {
  const parts = new Intl.DateTimeFormat("sv-SE", {
    timeZone: TZ,
    year: "numeric",
    month: "2-digit",
    day: "2-digit",
    hour: "2-digit",
    minute: "2-digit",
    hourCycle: "h23",
  }).format(new Date(iso));
  return parts;
}
