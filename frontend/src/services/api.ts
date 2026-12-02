import type {
  AcfPacf,
  Backtest,
  Comparison,
  DatasetInfo,
  Decomposition,
  Diagnostics,
  ForecastResponse,
  Health,
  History,
  Horizon,
  ModelId,
  ModelsResponse,
  PeaksResponse,
  Quality,
  Seasonality,
  Stationarity,
} from "../types/api";

export const API_BASE: string = (import.meta.env?.VITE_API_URL as string | undefined) ?? "/api";

export class ApiRequestError extends Error {
  status: number;
  constructor(message: string, status: number) {
    super(message);
    this.status = status;
  }
}

type Params = Record<string, string | number | undefined | null>;

export function buildUrl(path: string, params: Params = {}): string {
  const query = Object.entries(params)
    .filter(([, v]) => v !== undefined && v !== null && v !== "")
    .map(([k, v]) => `${encodeURIComponent(k)}=${encodeURIComponent(String(v))}`)
    .join("&");
  return `${API_BASE}${path}${query ? `?${query}` : ""}`;
}

export async function getJson<T>(path: string, params: Params = {}, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(buildUrl(path, params), init);
  } catch {
    throw new ApiRequestError(
      "Impossible de joindre l'API. Vérifiez que le backend Flask est lancé (make backend).",
      0,
    );
  }
  let body: unknown = null;
  try {
    body = await response.json();
  } catch {
    body = null;
  }
  if (!response.ok) {
    const message =
      body && typeof body === "object" && "error" in body
        ? String((body as { error: unknown }).error)
        : `Erreur HTTP ${response.status}`;
    throw new ApiRequestError(message, response.status);
  }
  if (body === null) throw new ApiRequestError("Réponse vide ou invalide de l'API.", response.status);
  return body as T;
}

// Every endpoint used by the pages. tests/test_frontend_integration.py checks that each path
// listed here is served by the Flask backend with real artifacts.
export const api = {
  health: (init?: RequestInit) => getJson<Health>("/health", {}, init),
  datasetInfo: (init?: RequestInit) => getJson<DatasetInfo>("/dataset/info", {}, init),
  quality: (init?: RequestInit) => getJson<Quality>("/dataset/quality", {}, init),
  history: (p: { start?: string; end?: string; resolution?: string } = {}, init?: RequestInit) =>
    getJson<History>("/consumption/history", p, init),
  seasonality: (init?: RequestInit) => getJson<Seasonality>("/analysis/seasonality", {}, init),
  stationarity: (init?: RequestInit) => getJson<Stationarity>("/analysis/stationarity", {}, init),
  decomposition: (init?: RequestInit) => getJson<Decomposition>("/analysis/decomposition", {}, init),
  acfPacf: (init?: RequestInit) => getJson<AcfPacf>("/analysis/acf-pacf", {}, init),
  models: (init?: RequestInit) => getJson<ModelsResponse>("/models", {}, init),
  comparison: (init?: RequestInit) => getJson<Comparison>("/models/comparison", {}, init),
  diagnostics: (model: ModelId, init?: RequestInit) => getJson<Diagnostics>(`/models/${model}/diagnostics`, {}, init),
  backtest: (p: { origin?: string; models?: string } = {}, init?: RequestInit) =>
    getJson<Backtest>("/models/backtest", p, init),
  forecast: (p: { model: ModelId | "all"; horizon: Horizon; history_hours?: number }, init?: RequestInit) =>
    getJson<ForecastResponse>("/forecast", p, init),
  peaks: (p: { model?: ModelId; horizon: Horizon; percentile?: number; threshold?: number }, init?: RequestInit) =>
    getJson<PeaksResponse>("/peaks", p, init),
};

export const exportForecastUrl = (model: ModelId | "all", horizon: Horizon) =>
  buildUrl("/export/forecast", { model, horizon });
