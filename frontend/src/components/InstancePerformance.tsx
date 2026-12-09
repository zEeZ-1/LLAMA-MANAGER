import type { Instance } from "../types";

const whole = new Intl.NumberFormat("zh-CN");
const decimal = new Intl.NumberFormat("zh-CN", { maximumFractionDigits: 1 });

function count(value: number | null | undefined) {
  return value == null ? "—" : whole.format(value);
}

function rate(value: number | null | undefined) {
  return value == null ? "—" : `${decimal.format(value)} tok/s`;
}

export function InstancePerformance({
  instance,
  compact = false,
}: {
  instance: Instance;
  compact?: boolean;
}) {
  const data = instance.performance;
  const live = data?.live;
  const decodeRate = live?.decode_rate ?? data?.generation_tokens_per_second;
  const promptRate = live?.prompt_rate ?? data?.prompt_tokens_per_second;
  const totalRate = live?.total_rate;
  const engine = live?.source === "engine";
  const running = live?.running_requests ?? data?.running_requests;
  const sampledAt =
    live?.sampled_at ?? (live?.total_rate == null ? data?.sampled_at : null);
  const entries = compact
    ? [
        [
          engine ? "请求 · 处理中 / 已观测" : "请求 · 在途 / 累计",
          engine
            ? `${count(running)} / ${count(live.requests_observed)}`
            : data
              ? `${count(data.requests_in_flight)} / ${count(data.requests_total)}`
              : "—",
        ],
        ["合计吞吐", rate(totalRate)],
        ["生成吞吐", rate(decodeRate)],
        ["已回报 token", count(live?.total_tokens ?? data?.processed_tokens)],
      ]
    : [
        ["累计请求 · AscInferNet", count(data?.requests_total)],
        ["在途请求 · AscInferNet", count(data?.requests_in_flight)],
        ["运行中 · 引擎", count(running)],
        ["已观测请求 · 引擎", count(live?.requests_observed)],
        ["排队中 · 引擎", count(data?.queued_requests)],
        [engine ? "当前合计吞吐" : "近 1 秒合计吞吐", rate(totalRate)],
        ["生成吞吐", rate(decodeRate)],
        ["预填充 · 采样吞吐", rate(promptRate)],
        [
          data?.prefill_engine_rate != null
            ? "预填充 · 最近引擎计时"
            : "预填充 · 引擎累计均速",
          rate(data?.prefill_engine_rate ?? data?.prefill_engine_average),
        ],
        [engine ? "已处理 token" : "已回报 token", count(live?.total_tokens)],
        ["引擎累计 token", count(data?.processed_tokens)],
        ["预填充 token", count(live?.prompt_tokens ?? data?.prompt_tokens)],
        [
          "生成 token（含思考）",
          count(live?.generated_tokens ?? data?.generated_tokens),
        ],
        ["缓存复用 token", count(data?.cached_prompt_tokens)],
      ];
  return (
    <div
      className="instance-performance"
      title={compact ? (data?.reason ?? undefined) : undefined}
    >
      <dl className={`performance-stat-grid ${compact ? "compact" : ""}`}>
        {entries.map(([label, value]) => (
          <div key={label}>
            <dt>{label}</dt>
            <dd>{value}</dd>
          </div>
        ))}
      </dl>
      {!compact && (
        <p className="muted performance-source">
          {engine
            ? "引擎采样覆盖直连和网关请求 · 生成含思考 · 合计为预填充加生成"
            : live?.total_rate != null
              ? "按 llama-server 流式计数更新 · 生成含思考 · 合计为预填充加生成"
              : data?.stale
                ? "显示最后累计值"
                : data?.sampled_at
                  ? "引擎指标按采样窗口更新"
                  : "等待引擎指标"}
          {sampledAt && ` · ${new Date(sampledAt).toLocaleTimeString()}`}
          {data?.reason && ` · ${data.reason}`}
        </p>
      )}
    </div>
  );
}
