import type { Horizon, ModelId } from "../types/api";

export const MODEL_OPTIONS: { value: ModelId; label: string }[] = [
  { value: "xgboost", label: "XGBoost" },
  { value: "random_forest", label: "Random Forest" },
  { value: "sarima", label: "SARIMA" },
  { value: "holt_winters", label: "Holt-Winters" },
  { value: "seasonal_naive_168", label: "Naïf saisonnier (168 h)" },
  { value: "seasonal_naive_24", label: "Naïf saisonnier (24 h)" },
  { value: "naive", label: "Naïf (dernière valeur)" },
];

export const HORIZON_OPTIONS: { value: Horizon; label: string }[] = [
  { value: 24, label: "24 h" },
  { value: 48, label: "48 h" },
  { value: 168, label: "168 h" },
];
