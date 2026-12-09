import { bytes, gpuMemory, percent } from "../services/api";
import type { Device, Node } from "../types";

function fresh(node: Node, value: number | null | undefined) {
  return node.status === "online" && !node.telemetry_stale ? value : null;
}

function Meter({ label, value }: { label: string; value?: number | null }) {
  return (
    <div className="load-meter">
      <div>
        <span title={label}>{label}</span>
        <strong>{percent(value)}</strong>
      </div>
      {value != null && (
        <progress
          aria-label={label}
          max={100}
          value={Math.max(0, Math.min(100, value))}
        />
      )}
    </div>
  );
}

function dedicatedUsage(device: Device) {
  return device.memory_kind === "dedicated" &&
    device.memory_total &&
    device.memory_free != null
    ? (1 - device.memory_free / device.memory_total) * 100
    : null;
}

export function NodeLoad({
  node,
  compact = false,
}: {
  node: Node;
  compact?: boolean;
}) {
  const stale = node.telemetry_stale || node.status !== "online";
  return (
    <div className={`node-load ${compact ? "compact" : ""}`}>
      {!compact && (
        <p className="muted load-sample">
          {node.status !== "online"
            ? "节点离线"
            : node.telemetry_stale
              ? "数据已过期"
              : "节点整体负载"}
          {node.sampled_at &&
            ` · ${new Date(node.sampled_at).toLocaleTimeString()}`}
        </p>
      )}
      {compact && stale && (
        <small className="load-sample">
          {node.status !== "online" ? "节点离线" : "数据已过期"}
        </small>
      )}
      <Meter label="CPU" value={fresh(node, node.cpu_info.usage_percent)} />
      {!compact && node.cpu_info.load_average_1m != null && !stale && (
        <p className="muted load-context">
          1 分钟系统负载 {node.cpu_info.load_average_1m.toFixed(2)}
        </p>
      )}
      <Meter
        label="系统内存"
        value={fresh(node, node.memory_info.usage_percent)}
      />
      {!compact && !stale && (
        <p className="muted load-context">
          可用 {bytes(node.memory_info.available)} /{" "}
          {bytes(node.memory_info.total)}
        </p>
      )}
      {node.devices.map((device) => (
        <div className="device-load" key={device.id}>
          <Meter
            label={compact ? `GPU ${device.backend_index}` : device.name}
            value={fresh(node, device.properties.utilization_percent)}
          />
          {!compact && (
            <>
              {dedicatedUsage(device) != null && (
                <Meter
                  label="独立显存"
                  value={fresh(node, dedicatedUsage(device))}
                />
              )}
              {(device.memory_kind === "shared" || !stale) && (
                <p className="muted load-context">{gpuMemory(device)}</p>
              )}
            </>
          )}
        </div>
      ))}
    </div>
  );
}
