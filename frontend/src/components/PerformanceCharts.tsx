import { useEffect, useState } from "react";
import type { LiveInferenceMetrics, PerformanceHistoryPoint } from "../types";

const WINDOW_MS = 60_000;
const MAX_POINTS = 600;
const WIDTH = 520;
const HEIGHT = 155;
const LEFT = 45;
const RIGHT = WIDTH - 12;
const TOP = 10;
const BOTTOM = HEIGHT - 22;
const format = new Intl.NumberFormat("zh-CN", {
  notation: "compact",
  maximumFractionDigits: 1,
});

type Point = LiveInferenceMetrics & { at: number };
type NumericMetric =
  | "prompt_tokens"
  | "generated_tokens"
  | "total_tokens"
  | "prompt_rate"
  | "decode_rate"
  | "total_rate";
type Series = { key: NumericMetric; name: string; style: string };

const throughput: Series[] = [
  { key: "total_rate", name: "合计", style: "total" },
  { key: "prompt_rate", name: "预填充 · 采样区间", style: "prefill" },
  { key: "decode_rate", name: "生成（含思考）", style: "decode" },
];
const tokens: Series[] = [
  { key: "total_tokens", name: "合计", style: "total" },
  { key: "prompt_tokens", name: "预填充", style: "prefill" },
  { key: "generated_tokens", name: "生成（含思考）", style: "decode" },
];

function Chart({
  title,
  units,
  series,
  points,
  edge,
  relative = false,
  status,
}: {
  title: string;
  units: string;
  series: Series[];
  points: Point[];
  edge: number;
  relative?: boolean;
  status: string;
}) {
  const baselines = new Map(
    series.map(({ key }) => [
      key,
      relative ? (points.find((point) => point[key] != null)?.[key] ?? 0) : 0,
    ]),
  );
  function plotted(point: Point, key: NumericMetric) {
    const value = point[key];
    return value == null ? null : value - (baselines.get(key) ?? 0);
  }
  const values = points.flatMap((point) =>
    series
      .map(({ key }) => plotted(point, key))
      .filter((value) => value != null),
  );
  const ceiling = Math.max(1, ...values);
  const hasValues = values.length > 0;
  const duration = Math.min(
    WINDOW_MS,
    Math.max(5000, edge - (points[0]?.at ?? edge)),
  );
  const lower = edge - duration;
  const x = (at: number) =>
    LEFT + Math.max(0, Math.min(1, (at - lower) / duration)) * (RIGHT - LEFT);
  const y = (value: number) => BOTTOM - (value / ceiling) * (BOTTOM - TOP);
  function path(key: NumericMetric) {
    let start = true;
    let result = "";
    for (const point of points) {
      const value = plotted(point, key);
      if (value == null) {
        start = true;
        continue;
      }
      const coords = `${x(point.at).toFixed(1)},${y(value).toFixed(1)}`;
      result += start ? `M${coords}h.01` : `L${coords}`;
      start = false;
    }
    return result;
  }
  return (
    <figure className="performance-chart">
      <figcaption>
        <strong>{title}</strong>
        <span>{units}</span>
      </figcaption>
      <div className="chart-plot">
        <svg
          viewBox={`0 0 ${WIDTH} ${HEIGHT}`}
          role="img"
          aria-label={`${title}，最近 ${Math.ceil(duration / 1000)} 秒`}
        >
          {[0, 0.5, 1].map((part) => (
            <g key={part}>
              <line
                x1={LEFT}
                y1={y(ceiling * part)}
                x2={RIGHT}
                y2={y(ceiling * part)}
                className="chart-grid-line"
              />
              <text x={LEFT - 8} y={y(ceiling * part) + 4} textAnchor="end">
                {format.format(ceiling * part)}
              </text>
            </g>
          ))}
          {series.map((line) => {
            const last = points.at(-1);
            const value = last ? plotted(last, line.key) : null;
            return (
              <g key={line.key}>
                <path
                  className={`chart-line ${line.style}`}
                  d={path(line.key)}
                />
                {last && value != null && (
                  <circle
                    className={`chart-marker chart-line ${line.style}`}
                    cx={x(last.at)}
                    cy={y(value)}
                    r={2.5}
                  />
                )}
              </g>
            );
          })}
          <text x={LEFT} y={HEIGHT - 3}>
            −{Math.ceil(duration / 1000)} 秒
          </text>
          <text x={RIGHT} y={HEIGHT - 3} textAnchor="end">
            现在
          </text>
        </svg>
        {!hasValues && <p className="muted chart-empty">{status}</p>}
      </div>
      <div className="chart-legend">
        {series.map((line) => (
          <span key={line.key}>
            <i className={`chart-line ${line.style}`} />
            {line.name}
          </span>
        ))}
      </div>
    </figure>
  );
}

function unpackHistory(point: PerformanceHistoryPoint): Point {
  const [at, prompt, generated, prefillRate, decodeRate, totalRate] = point;
  return {
    at,
    prompt_tokens: prompt,
    generated_tokens: generated,
    total_tokens: prompt + generated,
    prompt_rate: prefillRate,
    decode_rate: decodeRate,
    total_rate: totalRate,
  };
}

export function PerformanceCharts({
  live,
  seed,
  state,
}: {
  live: LiveInferenceMetrics | null | undefined;
  seed?: PerformanceHistoryPoint[];
  state: "connecting" | "stream" | "bridge" | "offline";
}) {
  const [history, setHistory] = useState<Point[]>([]);
  useEffect(() => {
    if (!live) return;
    const time = Date.parse(live.sampled_at ?? "");
    const at = Number.isFinite(time) ? time : Date.now();
    setHistory((points) => {
      if (points.at(-1)?.at === at) return points;
      const recent = points.filter((point) => point.at >= at - WINDOW_MS);
      return [...recent.slice(-(MAX_POINTS - 1)), { ...live, at }];
    });
  }, [live]);
  const initial = seed?.map(unpackHistory) ?? [];
  // A fresh native/bridge history supersedes equivalent browser samples.
  const latestSeed = initial.at(-1)?.at ?? -Infinity;
  const combined = [
    ...initial,
    ...history.filter((point) => point.at > latestSeed + 100),
  ];
  const edge = combined.at(-1)?.at ?? Date.now();
  const points = combined.filter((point) => point.at >= edge - WINDOW_MS);
  const rate = live?.total_rate;
  const status =
    state === "offline"
      ? "未连接实时采样"
      : rate == null
        ? "等待引擎采样"
        : rate === 0
          ? "空闲 · 0 tok/s"
          : `更新中 · ${format.format(rate)} tok/s`;
  return (
    <div className="performance-charts">
      <Chart
        title="实时吞吐 · 按采样间隔"
        units={status}
        series={throughput}
        points={points}
        edge={edge}
        status={status}
      />
      <Chart
        title="窗口内新增 token"
        units="token"
        relative
        series={tokens}
        points={points}
        edge={edge}
        status={status}
      />
    </div>
  );
}
