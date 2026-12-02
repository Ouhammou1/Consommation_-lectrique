// Types mirroring the Flask API responses (backend/routes).

export type ModelId =
  | "naive"
  | "seasonal_naive_24"
  | "seasonal_naive_168"
  | "holt_winters"
  | "sarima"
  | "random_forest"
  | "xgboost";

export type Horizon = 24 | 48 | 168;

export interface Health {
  status: "ok" | "incomplete";
  artifacts: Record<string, boolean>;
  evaluation_mode: string | null;
  configured_mode: string;
}

export interface DatasetInfo {
  metadata: {
    title: string;
    source_page: string;
    download_url: string;
    license: string;
    original_source: string;
    unit: string;
    frequency: string;
    timezone: string;
    doi: string;
  };
  summary: {
    n_observations: number;
    start: string;
    end: string;
    end_local: string;
    last_value_mw: number;
    mean_mw: number;
    std_mw: number;
    min_mw: number;
    min_timestamp: string;
    max_mw: number;
    max_timestamp: string;
  };
}

export interface Segment {
  start: string;
  end: string;
  n_obs: number;
}

export interface Quality {
  n_observations: number;
  start: string;
  end: string;
  raw_missing_values: number;
  n_duplicates: number;
  n_irregular_intervals: number;
  n_missing_timestamps: number;
  n_missing_values: number;
  n_data_errors: number;
  n_imputed: number;
  extreme_values_iqr: { rule: string; n_high: number; n_low: number };
  descriptive_statistics: Record<string, number | string>;
  splits: { train: Segment; validation: Segment; test: Segment };
  operations: string[];
}

export interface History {
  resolution: "hourly" | "daily" | "weekly";
  start: string;
  end: string;
  timestamps: string[];
  values: (number | null)[];
  stats: { mean: number; min: number; max: number; std: number; n_hours: number };
  available: { start: string; end: string };
}

export interface Seasonality {
  hourly_profile: { hours: number[]; weekday: number[]; weekend: number[] };
  weekday_profile: { days: string[]; mean: number[] };
  weekday_vs_weekend: { weekday_mean: number; weekend_mean: number };
  monthly_profile: { months: string[]; mean: number[] };
  annual: { years: number[]; mean: number[]; max: number[]; n_hours: number[] };
  heatmap: { days: string[]; hours: number[]; values: number[][] };
  averages: Record<"daily" | "weekly" | "monthly", { timestamps: string[]; values: number[] }>;
  rolling: { window_hours: number; timestamps: string[]; mean: (number | null)[]; std: (number | null)[]; explanation: string };
  explanation: string;
}

export interface Decomposition {
  hourly_mstl: {
    timestamps: string[];
    observed: number[];
    trend: number[];
    seasonal_24: number[];
    seasonal_168: number[];
    resid: number[];
    strength_daily: number;
    strength_weekly: number;
  };
  daily_stl: { timestamps: string[]; observed: number[]; trend: number[]; seasonal_7: number[]; resid: number[] };
  explanation: string;
}

export interface TestResult {
  statistic: number;
  p_value: number;
  lags: number;
  critical_values: Record<string, number>;
  stationary: boolean;
}

export interface Stationarity {
  sample: Segment;
  tests: { key: string; label: string; n_obs: number; adf: TestResult; kpss: TestResult; verdict: string; interpretation: string }[];
  explanation: string;
  conclusion: string;
}

export interface AcfPacf {
  series: { key: string; label: string; acf: number[]; pacf: number[]; conf: number }[];
  explanation: string;
}

export interface Metric {
  mae: number;
  rmse: number;
  mape: number;
  smape: number;
  n: number;
}

export type HorizonMetrics = Record<string, Metric>;

export interface Comparison {
  mode: string;
  generated_at: string;
  splits: { train: Segment; validation: Segment; test: Segment };
  training_windows: Record<string, { start: string; end: string; hours: number }>;
  n_origins: Record<string, number>;
  horizons: number[];
  metrics: Record<ModelId, { validation: HorizonMetrics; test: HorizonMetrics }>;
  selection: {
    criterion: string;
    best_model: ModelId;
    best_label: string;
    validation_ranking: { model: ModelId; label: string; mean_mae: number }[];
    test_ranking: { model: ModelId; label: string; mean_mae: number }[];
    best_per_horizon_validation: Record<string, ModelId>;
    best_baseline: ModelId;
    improvement_vs_best_baseline: number;
    justification: string;
  };
  interval_level: number;
  intervals: Record<
    ModelId,
    {
      type: "native" | "empirical";
      test_coverage_empirical: Record<string, { coverage: number; mean_width: number }>;
      test_coverage_native: Record<string, { coverage: number; mean_width: number }> | null;
    }
  >;
  models: Record<
    ModelId,
    { label: string; family: string; fit_seconds: Record<string, number>; predict_seconds_per_origin: Record<string, number> }
  >;
}

export interface ModelInfo {
  id: ModelId;
  label: string;
  family: string;
  is_best: boolean;
  hyperparameters: Record<string, unknown>;
  selection: Record<string, unknown> | null;
  native_intervals: boolean;
  fit_seconds: Record<string, number>;
  search_seconds: number;
  predict_seconds_per_origin: Record<string, number>;
}

export interface ModelsResponse {
  models: ModelInfo[];
  best_model: ModelId;
  mode: string;
  training_windows: Record<string, { start: string; end: string; hours: number }>;
}

export interface Histogram {
  centers: number[];
  counts: number[];
}

export interface Diagnostics {
  model: ModelId;
  label: string;
  fitted_residuals: {
    n: number;
    mean: number;
    std: number;
    skewness: number;
    excess_kurtosis: number;
    series: { timestamps: string[]; values: number[] };
    histogram: Histogram;
    acf: number[];
    acf_conf: number;
    ljung_box: { lag: number; statistic: number; p_value: number }[];
    note: string | null;
  };
  forecast_errors: {
    n: number;
    mean: number;
    std: number;
    share_underestimation: number;
    bias_by_horizon: Record<string, number>;
    bias_by_step: number[];
    bias_by_hour: { hours: number[]; values: number[] };
    bias_by_weekday: { days: string[]; values: number[] };
    histogram: Histogram;
  };
  interpretation: string[];
}

export interface BacktestSeries {
  model: ModelId;
  label: string;
  forecast: (number | null)[];
  lower: (number | null)[];
  upper: (number | null)[];
  interval_type: "native" | "empirical";
}

export interface Backtest {
  origin: string;
  origins: string[];
  timestamps: string[];
  actual: (number | null)[];
  series: BacktestSeries[];
}

export interface ForecastBlock {
  model: ModelId;
  label: string;
  timestamps: string[];
  forecast: number[];
  lower: number[];
  upper: number[];
  interval_type: "native" | "empirical";
  max_mw: number;
  max_timestamp: string;
  min_mw: number;
  min_timestamp: string;
}

export interface ForecastResponse {
  last_observation: string;
  last_observation_local: string;
  horizon: Horizon;
  interval_level: number;
  best_model: ModelId;
  history: { timestamps: string[]; values: (number | null)[] };
  forecasts: ForecastBlock[];
  disclaimer: string;
  interval_note: string;
}

export interface PeakEvaluation {
  observed_peak_hours: number;
  predicted_peak_hours: number;
  true_positives: number;
  false_alerts: number;
  missed_peaks: number;
  precision: number | null;
  recall: number | null;
  f1: number | null;
  windows_with_observed_peak: number;
  windows_with_predicted_peak: number;
  windows_correctly_flagged: number;
  peak_magnitude_bias_mw: number;
  peak_magnitude_mae_mw: number;
  peak_timing_mae_hours: number;
  daily_peak_magnitude_mae_mw: number;
  daily_peak_timing_mae_hours: number;
  n_windows: number;
}

export interface PeaksResponse {
  model: ModelId;
  label: string;
  horizon: Horizon;
  threshold_mw: number;
  threshold_source: string;
  percentile: number | null;
  share_of_training_hours_above: number;
  forecast: ForecastBlock;
  summary: {
    max_mw: number;
    max_timestamp: string;
    min_mw: number;
    threshold_mw: number;
    peak_periods: { start: string; end: string; max_mw: number }[];
    level: "normal" | "vigilance" | "alerte";
    label: string;
    message: string;
    n_peak_hours: number;
  };
  history: { timestamps: string[]; values: (number | null)[] };
  historical_evaluation: {
    by_model: Record<ModelId, PeakEvaluation>;
    labels: Record<ModelId, string>;
    n_origins: number;
    period: Segment;
  };
  note: string;
}
