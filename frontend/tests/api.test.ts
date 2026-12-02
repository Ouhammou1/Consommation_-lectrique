import { afterEach, describe, expect, it, vi } from "vitest";
import { ApiRequestError, api, buildUrl, exportForecastUrl, getJson } from "../src/services/api";
import { fmtMW, fmtPct, toLocalAxis } from "../src/services/format";

afterEach(() => vi.unstubAllGlobals());

describe("buildUrl", () => {
  it("encodes parameters and drops empty values", () => {
    expect(buildUrl("/forecast", { model: "xgboost", horizon: 24, empty: "", none: undefined })).toBe(
      "/api/forecast?model=xgboost&horizon=24",
    );
    expect(exportForecastUrl("all", 168)).toBe("/api/export/forecast?model=all&horizon=168");
  });
});

describe("getJson", () => {
  it("returns the parsed body on success", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => new Response(JSON.stringify({ status: "ok" }), { status: 200 })));
    await expect(api.health()).resolves.toEqual({ status: "ok" });
  });

  it("surfaces the backend JSON error message and status", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async () => new Response(JSON.stringify({ error: "Horizon 12 non supporté." }), { status: 400 })),
    );
    const err = (await getJson("/forecast", { horizon: 12 }).catch((e: unknown) => e)) as ApiRequestError;
    expect(err).toBeInstanceOf(ApiRequestError);
    expect(err.message).toBe("Horizon 12 non supporté.");
    expect(err.status).toBe(400);
  });

  it("reports an unreachable backend clearly", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => { throw new TypeError("network"); }));
    const err = (await api.models().catch((e: unknown) => e)) as ApiRequestError;
    expect(err.status).toBe(0);
    expect(err.message).toContain("make backend");
  });

  it("calls the expected endpoint for each page query", async () => {
    const fetchMock = vi.fn(async () => new Response("{}", { status: 200 }));
    vi.stubGlobal("fetch", fetchMock);
    await api.forecast({ model: "sarima", horizon: 48 });
    await api.peaks({ horizon: 168, percentile: 90 });
    await api.diagnostics("xgboost");
    const urls = fetchMock.mock.calls.map((c) => (c as unknown as [string])[0]);
    expect(urls).toEqual([
      "/api/forecast?model=sarima&horizon=48",
      "/api/peaks?horizon=168&percentile=90",
      "/api/models/xgboost/diagnostics",
    ]);
  });
});

describe("format", () => {
  it("formats values in French", () => {
    expect(fmtMW(71234.4).replace(/\s/g, " ")).toBe("71 234 MW");
    expect(fmtPct(0.905)).toMatch(/90,5/);
    expect(fmtMW(null)).toBe("—");
  });

  it("converts UTC timestamps to Berlin local time with DST", () => {
    expect(toLocalAxis("2020-01-15T11:00:00+00:00")).toBe("2020-01-15 12:00");
    expect(toLocalAxis("2020-07-15T11:00:00+00:00")).toBe("2020-07-15 13:00");
  });
});
