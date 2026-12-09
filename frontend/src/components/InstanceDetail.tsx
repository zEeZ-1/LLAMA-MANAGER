import { createPortal } from "react-dom";
import { useQuery } from "@tanstack/react-query";
import { X } from "lucide-react";
import { api, bytes, errorText, useModels, useNodes } from "../services/api";
import { Status } from "./Status";
import { PerformanceCharts } from "./PerformanceCharts";
import { NodeLoad } from "./NodeLoad";
import { InstancePerformance } from "./InstancePerformance";
import { InstanceFailure } from "./InstanceFailure";
import type { Instance, PerformanceHistoryPoint } from "../types";
export function InstanceDetail({
  instance,
  monitorState,
  bridgeHistory,
  onClose,
}: {
  instance: Instance;
  monitorState: "connecting" | "stream" | "bridge" | "offline";
  bridgeHistory?: PerformanceHistoryPoint[];
  onClose: () => void;
}) {
  const logs = useQuery({
    queryKey: ["logs", instance.id],
    queryFn: () => api<{ text: string }>(`/instances/${instance.id}/logs`),
    refetchInterval: 3000,
  });
  const history = useQuery({
    queryKey: ["performance-history", instance.id],
    queryFn: () =>
      api<{ points: PerformanceHistoryPoint[] }>(
        `/instances/${instance.id}/performance/history`,
      ),
    enabled: monitorState === "stream",
    refetchOnMount: "always",
  });
  const nodes = useNodes(false);
  const models = useModels(false);
  const config = instance.config;
  const assets = instance.runtime.assets;
  const model = models.data?.models.find(
    (item) => item.id === instance.model_id,
  );
  const variant = model?.variants.find(
    (item) => item.id === (assets?.variant_id ?? config.variant_id),
  );
  const workers = new Set(
    instance.runtime.placement?.worker_ids ??
      config.placement?.devices.flatMap((device) =>
        device.worker_id ? [device.worker_id] : [],
      ),
  );
  const relevantNodes = nodes.data?.nodes.filter(
    (node) =>
      node.id === instance.node_id ||
      node.rpc_workers?.some((worker) => workers.has(worker.id)),
  );
  const missingWorkers = [...workers].some(
    (id) =>
      !relevantNodes?.some((node) =>
        node.rpc_workers?.some((worker) => worker.id === id),
      ),
  );
  return createPortal(
    <div className="modal-backdrop">
      <section
        className="modal wide instance-detail"
        role="dialog"
        aria-modal="true"
        aria-labelledby="detail-title"
      >
        <div className="section-heading">
          <h2 id="detail-title">{instance.name}</h2>
          <button className="icon" aria-label="关闭详情" onClick={onClose}>
            <X />
          </button>
        </div>
        <Status instance={instance} />
        <section className="instance-detail-section">
          <h3>运行指标</h3>
          {monitorState === "offline" && (
            <p className="notice" role="status">
              实时数据暂不可用，当前显示最近一次采样。
            </p>
          )}
          {monitorState === "bridge" && (
            <p className="muted performance-source">实时采样 · 兼容模式</p>
          )}
          <InstancePerformance instance={instance} />
          <PerformanceCharts
            key={instance.id}
            live={instance.performance?.live}
            seed={bridgeHistory ?? history.data?.points}
            state={monitorState}
          />
        </section>
        <div className="instance-detail-body">
          <section className="instance-detail-section">
            <h3>模型与配置</h3>
            <dl className="details">
              <dt>Instance ID</dt>
              <dd className="mono">{instance.id}</dd>
              <dt>模型</dt>
              <dd>{instance.model_name}</dd>
              <dt>变体 / 架构</dt>
              <dd>
                {assets?.relative_path ??
                  variant?.name ??
                  config.variant_id ??
                  "—"}{" "}
                · {assets?.architecture ?? model?.architecture ?? "未识别"}
              </dd>
              <dt>变体大小</dt>
              <dd>{bytes(assets?.size_bytes)}</dd>
              <dt>节点 / 后端</dt>
              <dd>
                {instance.node_id} / {instance.runtime_type}
              </dd>
              <dt>创建时间</dt>
              <dd>{new Date(instance.created_at).toLocaleString()}</dd>
              <dt>启动时间</dt>
              <dd>
                {instance.started_at
                  ? new Date(instance.started_at).toLocaleString()
                  : "尚未就绪"}
              </dd>
              <dt>PID</dt>
              <dd>{instance.runtime.pid || "—"}</dd>
              <dt>Context / Parallel</dt>
              <dd>
                {instance.config.context_size} / {instance.config.parallel}
              </dd>
              <dt>GPU layers / Threads</dt>
              <dd>
                {instance.config.n_gpu_layers} / {instance.config.threads}
              </dd>
              <dt>批次 / 微批次</dt>
              <dd>
                {config.batch_size} / {config.ubatch_size}
              </dd>
              <dt>KV 缓存 K / V</dt>
              <dd>
                {config.cache_type_k} / {config.cache_type_v}
              </dd>
              <dt>Flash Attention</dt>
              <dd>{config.extra_options.flash_attn ? "开启" : "关闭"}</dd>
              <dt>输入类型</dt>
              <dd>{config.modality === "image_text" ? "图文" : "文本"}</dd>
              {config.modality === "image_text" && (
                <>
                  <dt>视觉编码 / 图像 token 上限</dt>
                  <dd>
                    {config.vision_device_id ?? "cpu"} /{" "}
                    {config.image_max_tokens ?? "—"}
                  </dd>
                </>
              )}
              <dt>设备分片</dt>
              <dd>
                {instance.runtime.placement?.device_names
                  .map(
                    (name, index) =>
                      `${name} × ${instance.runtime.placement?.tensor_split[index] ?? "—"}`,
                  )
                  .join(" · ") || "本机"}
              </dd>
            </dl>
          </section>
          <section className="instance-detail-section">
            <h3>节点与硬件负载</h3>
            {nodes.error && <p className="muted">{errorText(nodes.error)}</p>}
            {nodes.isPending && <p className="muted">正在读取节点负载…</p>}
            {!nodes.isPending && missingWorkers && (
              <p className="muted">部分 RPC 节点资料不可用</p>
            )}
            <div className="instance-node-loads">
              {relevantNodes?.map((node) => (
                <div key={node.id} className="instance-node-load">
                  <strong>{node.name}</strong>
                  <NodeLoad node={node} />
                </div>
              ))}
            </div>
          </section>
        </div>
        <InstanceFailure instance={instance} />
        <h3>
          运行日志 <span className="muted">最近 32 KiB</span>
        </h3>
        <pre className="log">
          {logs.error ? errorText(logs.error) : logs.data?.text || "读取中…"}
        </pre>
      </section>
    </div>,
    document.body,
  );
}
