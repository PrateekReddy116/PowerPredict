import { useCallback, useEffect, useMemo, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

import { apiGet, AuthError, withQuery } from "../api/client";
import type { Forecast, ForecastErrorHeatmap, ModelPerformance } from "../api/types";
import { useAuth } from "../auth/AuthContext";
import { ChartPanel } from "../components/ChartPanel";
import { DeskTooltip } from "../components/DeskTooltip";
import { EmptyState } from "../components/EmptyState";
import { ErrorBanner } from "../components/ErrorBanner";
import { KpiTile } from "../components/KpiTile";
import { PageHeader } from "../components/PageHeader";
import { SelectField } from "../components/SelectField";
import { ChartSkeleton } from "../components/Skeleton";
import { useBuildings } from "../hooks/useBuildings";
import { useSelectedBuilding } from "../hooks/useSelectedBuilding";
import { MODEL_SELECT_OPTIONS, useSelectedModel } from "../hooks/useSelectedModel";
import { SERIES } from "../lib/colors";
import { downsample } from "../lib/aggregate";
import { formatMetric, formatNumber, formatTsShort } from "../lib/format";
import { modelLabel } from "../lib/models";

const RESIDUAL_OVER = "#c45c4a";
const RESIDUAL_OK = "#5b8fb8";
const DOW_LABELS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"];

function maeColor(mae: number, minMae: number, maxMae: number): string {
  if (maxMae <= minMae) return "rgb(91, 160, 110)";
  const t = Math.min(1, Math.max(0, (mae - minMae) / (maxMae - minMae)));
  // green → amber → red
  const r = Math.round(70 + t * 150);
  const g = Math.round(160 - t * 110);
  const b = Math.round(90 - t * 40);
  return `rgb(${r}, ${g}, ${b})`;
}

export function ForecastPage() {
  const { token, logout } = useAuth();
  const { buildings, loading: buildingsLoading, error: buildingsError, retry: retryBuildings } =
    useBuildings();
  const { buildingId, setBuildingId } = useSelectedBuilding(buildings.map((b) => b.id));
  const { model, setModel } = useSelectedModel();

  const [series, setSeries] = useState<Forecast[] | null>(null);
  const [heatmap, setHeatmap] = useState<ForecastErrorHeatmap | null>(null);
  const [performance, setPerformance] = useState<ModelPerformance[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [heatmapError, setHeatmapError] = useState<string | null>(null);
  const [perfError, setPerfError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [nonce, setNonce] = useState(0);
  const retry = useCallback(() => setNonce((n) => n + 1), []);

  useEffect(() => {
    if (!token) return;
    const ac = new AbortController();
    setError(null);
    setPerfError(null);
    apiGet<ModelPerformance[]>("/api/model-performance", token, { signal: ac.signal })
      .then(setPerformance)
      .catch((err: unknown) => {
        if (ac.signal.aborted) return;
        if (err instanceof AuthError) logout();
        else {
          setPerformance([]);
          setPerfError(err instanceof Error ? err.message : "Could not load model performance");
        }
      });
    return () => ac.abort();
  }, [token, logout, nonce]);

  useEffect(() => {
    if (!token || !buildingId) {
      setSeries([]);
      setHeatmap(null);
      return;
    }
    const ac = new AbortController();
    setLoading(true);
    setError(null);
    setHeatmapError(null);
    setSeries(null);
    setHeatmap(null);
    apiGet<Forecast[]>(
      withQuery("/api/forecast", { building_id: buildingId, model }),
      token,
      { signal: ac.signal },
    )
      .then(setSeries)
      .catch((err: unknown) => {
        if (ac.signal.aborted) return;
        if (err instanceof AuthError) logout();
        else setError(err instanceof Error ? err.message : "Could not load forecasts");
      })
      .finally(() => {
        if (!ac.signal.aborted) setLoading(false);
      });

    apiGet<ForecastErrorHeatmap>(
      withQuery("/api/forecast/error-heatmap", { building_id: buildingId, model }),
      token,
      { signal: ac.signal },
    )
      .then(setHeatmap)
      .catch((err: unknown) => {
        if (ac.signal.aborted) return;
        if (err instanceof AuthError) logout();
        else {
          setHeatmap(null);
          setHeatmapError(err instanceof Error ? err.message : "Could not load error heatmap");
        }
      });

    return () => ac.abort();
  }, [token, buildingId, model, logout, nonce]);

  const metrics = useMemo(() => {
    if (!performance) return null;
    const matches = performance.filter((row) => row.model_name === model);
    if (matches.length === 0) return null;
    return matches.sort((a, b) => (b.created_at ?? "").localeCompare(a.created_at ?? ""))[0] ?? null;
  }, [performance, model]);

  const chartData = useMemo(() => {
    if (!series) return [];
    const mapped = series.map((row) => ({
      ts: formatTsShort(row.target_ts),
      actual: row.y_true,
      predicted: row.y_pred,
    }));
    return downsample(mapped, 2500).items;
  }, [series]);

  const residualView = useMemo(() => {
    if (!series) return { bars: [] as { ts: string; residual: number; over: boolean }[], sigma: null as number | null };
    const residuals = series
      .filter((row) => row.y_true !== null && Number.isFinite(row.y_true))
      .map((row) => ({
        ts: formatTsShort(row.target_ts),
        residual: (row.y_true as number) - row.y_pred,
      }));
    if (residuals.length === 0) return { bars: [], sigma: null };
    const mean = residuals.reduce((s, r) => s + r.residual, 0) / residuals.length;
    const variance =
      residuals.reduce((s, r) => s + (r.residual - mean) ** 2, 0) / residuals.length;
    const sigma = Math.sqrt(variance);
    const down = downsample(
      residuals.map((row) => ({
        ...row,
        over: sigma > 0 && Math.abs(row.residual) > sigma,
      })),
      800,
    ).items;
    return { bars: down, sigma };
  }, [series]);

  const heatmapStats = useMemo(() => {
    if (!heatmap) return null;
    const withMae = heatmap.cells.filter((c) => c.mae !== null && c.n > 0) as Array<
      ForecastErrorHeatmap["cells"][number] & { mae: number }
    >;
    if (withMae.length === 0) return { min: 0, max: 0, hasData: false };
    let min = withMae[0]!.mae;
    let max = withMae[0]!.mae;
    for (const cell of withMae) {
      if (cell.mae < min) min = cell.mae;
      if (cell.mae > max) max = cell.mae;
    }
    return { min, max, hasData: true };
  }, [heatmap]);

  const buildingOptions = buildings.map((b) => ({
    value: b.id,
    label: b.primary_use ? `${b.id} · ${b.primary_use}` : b.id,
  }));

  if (!buildingsLoading && buildings.length === 0 && !buildingsError) {
    return (
      <section>
        <PageHeader
          kicker="Forecasting"
          title="Actual vs predicted"
          description="Next-hour electricity. Plots stored y_true / y_pred only."
        />
        <div className="mt-6">
          <EmptyState
            title="No buildings in catalog"
            body="Forecasts are keyed by building_id. Ingest BDG2 before this page can plot a series."
          />
        </div>
      </section>
    );
  }

  return (
    <section>
      <PageHeader
        kicker="Forecasting"
        title="Actual vs predicted"
        description="Stored next-hour y_pred from offline training. Residuals and the hour×weekday error heatmap use the same stored forecasts — nothing is invented."
        actions={
          <>
            <SelectField
              id="forecast-building"
              label="Building"
              value={buildingId ?? ""}
              onChange={setBuildingId}
              options={buildingOptions}
              disabled={buildingsLoading}
            />
            <SelectField
              id="forecast-model"
              label="Model"
              value={model}
              onChange={setModel}
              options={MODEL_SELECT_OPTIONS}
            />
          </>
        }
      />
      {buildingsError ? <ErrorBanner message={buildingsError} onRetry={retryBuildings} /> : null}
      {perfError ? <ErrorBanner message={perfError} onRetry={retry} /> : null}
      {error ? <ErrorBanner message={error} onRetry={retry} /> : null}
      {heatmapError ? <ErrorBanner message={heatmapError} onRetry={retry} /> : null}

      <div className="mt-5 grid grid-cols-2 gap-px bg-hair sm:grid-cols-4">
        <KpiTile label="MAE" value={formatMetric(metrics?.mae)} hint={metrics ? `Source: ${metrics.source}` : "No row for this model"} loading={!performance} />
        <KpiTile label="RMSE" value={formatMetric(metrics?.rmse)} hint={metrics?.smoke ? "API labeled this a smoke run" : "From /api/model-performance"} loading={!performance} />
        <KpiTile label="R²" value={formatMetric(metrics?.r2)} loading={!performance} />
        <KpiTile label="MAPE" value={metrics?.mape === null || metrics?.mape === undefined ? "—" : formatMetric(metrics.mape)} loading={!performance} />
      </div>
      {metrics?.smoke ? (
        <p className="mt-3 text-sm text-sim">This performance row is labeled smoke by the API — not a BDG2 evaluation.</p>
      ) : null}

      <div className="mt-6">
        {loading && !series ? (
          <ChartSkeleton height={320} />
        ) : (
          <ChartPanel
            height={320}
            empty={!series || series.length === 0 ? `No stored forecasts for ${modelLabel(model)}` : null}
            caption={`${modelLabel(model)} · ${series?.length ?? 0} points from /api/forecast. X-axis is the feature timestamp t (target is the following hour). Training is an offline CLI.`}
          >
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={chartData} margin={{ top: 12, right: 16, left: 8, bottom: 8 }}>
                <CartesianGrid stroke={SERIES.grid} strokeDasharray="3 6" vertical={false} />
                <XAxis dataKey="ts" tick={{ fill: "#8aa0b0", fontSize: 11 }} tickLine={false} axisLine={false} />
                <YAxis tick={{ fill: "#8aa0b0", fontSize: 11 }} tickLine={false} axisLine={false} width={48} />
                <Tooltip content={<DeskTooltip valueSuffix="kWh" />} />
                <Legend wrapperStyle={{ fontSize: 12, color: "#8aa0b0" }} />
                <Line
                  type="monotone"
                  dataKey="actual"
                  name="Actual"
                  stroke={SERIES.actual}
                  dot={false}
                  strokeWidth={1.6}
                  connectNulls={false}
                  isAnimationActive={false}
                />
                <Line
                  type="monotone"
                  dataKey="predicted"
                  name="Predicted"
                  stroke={SERIES.predicted}
                  dot={false}
                  strokeWidth={1.6}
                  isAnimationActive={false}
                />
              </LineChart>
            </ResponsiveContainer>
          </ChartPanel>
        )}
      </div>

      <h3 className="mt-8 font-display text-lg font-bold">Residuals (y_true − y_pred)</h3>
      <div className="mt-3">
        {loading && !series ? (
          <ChartSkeleton height={240} />
        ) : (
          <ChartPanel
            height={240}
            empty={residualView.bars.length === 0 ? "No y_true on stored forecasts — residuals need paired actuals" : null}
            caption={
              residualView.sigma === null
                ? "Bars are actual minus predicted for rows that include y_true."
                : `Red bars exceed ±1σ (σ = ${formatNumber(residualView.sigma, 2)} kWh). Zero line = unbiased prediction.`
            }
          >
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={residualView.bars} margin={{ top: 12, right: 16, left: 8, bottom: 8 }}>
                <CartesianGrid stroke={SERIES.grid} strokeDasharray="3 6" vertical={false} />
                <XAxis dataKey="ts" tick={{ fill: "#8aa0b0", fontSize: 10 }} tickLine={false} axisLine={false} interval="preserveStartEnd" />
                <YAxis tick={{ fill: "#8aa0b0", fontSize: 11 }} tickLine={false} axisLine={false} width={48} />
                <Tooltip content={<DeskTooltip valueSuffix="kWh" />} />
                <ReferenceLine y={0} stroke="#8aa0b0" strokeDasharray="4 4" />
                <Bar dataKey="residual" name="Residual" maxBarSize={6} isAnimationActive={false}>
                  {residualView.bars.map((row, index) => (
                    <Cell key={`${row.ts}-${index}`} fill={row.over ? RESIDUAL_OVER : RESIDUAL_OK} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </ChartPanel>
        )}
      </div>

      <h3 className="mt-8 font-display text-lg font-bold">Forecast error heatmap (hour × weekday)</h3>
      <p className="mt-1 text-sm text-mute">
        Mean absolute error by UTC hour and weekday. Green = lower MAE, red = higher. Empty cells had no paired y_true.
      </p>
      <div className="mt-3">
        {loading && !heatmap ? (
          <ChartSkeleton height={220} />
        ) : !heatmap || !heatmapStats?.hasData ? (
          <EmptyState
            title="No heatmap cells yet"
            body={
              heatmap && heatmap.n_used === 0
                ? `Stored forecasts for ${modelLabel(model)} have no y_true pairs to score (${heatmap.n_skipped_no_y_true} skipped).`
                : `Heatmap waits on /api/forecast/error-heatmap for ${modelLabel(model)}.`
            }
          />
        ) : (
          <div className="overflow-x-auto rounded border border-hair bg-console-2/30 p-3">
            <div
              className="inline-grid gap-0.5"
              style={{ gridTemplateColumns: `3.5rem repeat(24, minmax(1.1rem, 1.4rem))` }}
            >
              <div />
              {Array.from({ length: 24 }, (_, hour) => (
                <div key={`h-${hour}`} className="text-center font-mono text-[9px] text-mute">
                  {hour % 3 === 0 ? String(hour).padStart(2, "0") : ""}
                </div>
              ))}
              {DOW_LABELS.map((label, dow) => (
                <div key={`row-${dow}`} className="contents">
                  <div className="flex items-center font-mono text-[10px] text-mute">{label}</div>
                  {Array.from({ length: 24 }, (_, hour) => {
                    const cell = heatmap.cells.find((c) => c.hour === hour && c.dow === dow);
                    const mae = cell?.mae ?? null;
                    const n = cell?.n ?? 0;
                    const title =
                      mae === null
                        ? `${label} ${String(hour).padStart(2, "0")}:00 · no samples`
                        : `${label} ${String(hour).padStart(2, "0")}:00 · MAE ${formatNumber(mae, 2)} kWh · n=${n}`;
                    return (
                      <div
                        key={`${dow}-${hour}`}
                        title={title}
                        className="aspect-square rounded-[2px] border border-black/20"
                        style={{
                          background:
                            mae === null ? "#1a2430" : maeColor(mae, heatmapStats.min, heatmapStats.max),
                        }}
                      />
                    );
                  })}
                </div>
              ))}
            </div>
            <p className="mt-3 font-mono text-[10px] text-mute">
              {heatmap.n_used} scored points · {heatmap.n_skipped_no_y_true} without y_true · MAE range{" "}
              {formatNumber(heatmapStats.min, 2)}–{formatNumber(heatmapStats.max, 2)} kWh
            </p>
          </div>
        )}
      </div>
    </section>
  );
}
