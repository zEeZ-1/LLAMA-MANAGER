import { useState } from "react";
import { useMutation, useQueryClient } from "@tanstack/react-query";
import { X, Play, AlertCircle } from "lucide-react";
import {
  api,
  useModels,
  useNodes,
  useBackends,
  bytes,
  errorText,
} from "../services/api";
import { useUI } from "../services/ui";
import type {
  InferenceBackend,
  Instance,
  InstanceConfig,
  InstanceRecommendation,
  PlacementDevice,
} from "../types";

const contextLimits = {
  "llama.cpp": 1048576,
  myllama_v4: 16640,
  myllama_v5: 33024,
};

function myllamaContextStep(parallel: number) {
  return 256 * Math.max(1, Math.min(32, Math.trunc(parallel)));
}

function minMyllamaContext(parallel: number) {
  const step = myllamaContextStep(parallel);
  return Math.ceil(1024 / step) * step;
}

export function CreateInstance() {
  const { createModel, closeCreate } = useUI();
  const models = useModels(false),
    nodes = useNodes(false);
  const client = useQueryClient();
  const [modelId, setModelId] = useState(createModel || "");
  const backends = useBackends();
  const [backendChoice, setBackend] = useState<InferenceBackend>();
  const backend = backendChoice ?? backends.data?.default ?? "llama.cpp";
  const selectedBackend = backends.data?.backends.find(
    (item) => item.id === backend,
  );
  const myllama = backend !== "llama.cpp";
  const maxContext = contextLimits[backend];
  const nodeId = "local";
  const [name, setName] = useState("");
  type CommonConfig = Pick<
    InstanceConfig,
    | "context_size"
    | "parallel"
    | "n_gpu_layers"
    | "placement"
    | "variant_id"
    | "modality"
  >;
  const [config, setConfig] = useState<CommonConfig>({
    context_size: 4096,
    parallel: 1,
    n_gpu_layers: 0,
    placement: { mode: "local", devices: [] },
  });
  function chooseModel(id: string) {
    setModelId(id);
    setConfig((current) => ({
      ...current,
      variant_id: undefined,
      modality: undefined,
    }));
  }
  const selectedModel = models.data?.models.find((m) => m.id === modelId);
  const placement = config.placement ?? { mode: "local", devices: [] };
  const effectivePlacement =
    myllama && placement.mode === "local"
      ? { mode: "rpc" as const, devices: [] }
      : placement;
  const payload = {
    model_id: modelId,
    backend,
    config: {
      ...config,
      placement: effectivePlacement,
      n_gpu_layers: myllama ? 999 : config.n_gpu_layers,
      model_revision: selectedModel?.revision,
      modality: myllama
        ? "text"
        : (config.modality ??
          (selectedModel?.kind === "image_text" ? "image_text" : "text")),
    },
  };
  const recommendationKey = JSON.stringify({
    ...payload,
    config: {
      ...payload.config,
      context_size: myllama
        ? minMyllamaContext(config.parallel)
        : Math.max(config.parallel * 128, 4096),
    },
  });
  const recommendation = useMutation({
    mutationFn: (body: string) =>
      api<InstanceRecommendation>("/instances/recommend", {
        method: "POST",
        body,
      }),
  });
  const advice =
    recommendation.variables === recommendationKey
      ? recommendation.data
      : undefined;

  const mutation = useMutation({
    onMutate: () => {
      useUI.setState({ createPending: true });
    },
    onSettled: () => {
      useUI.setState({ createPending: false });
    },
    mutationFn: () =>
      api<Instance>("/instances", {
        method: "POST",
        body: JSON.stringify({
          name:
            name.trim() ||
            models.data?.models.find((m) => m.id === modelId)?.name,
          node_id: nodeId,
          ...payload,
        }),
      }),
    onSuccess: () => {
      client.invalidateQueries({ queryKey: ["instances"] });
      closeCreate();
    },
  });
  const options = (nodes.data?.nodes || []).flatMap((node) =>
    node.devices.flatMap((device) => {
      if (device.backend !== "cuda") return [];
      if (node.id === "local") {
        if (myllama && device.id !== "local:cuda:0") return [];
        return [
          {
            device_id: device.id,
            worker_id: null as string | null,
            label: `${node.name} · ${device.name}`,
          },
        ];
      }
      const occupied = node.rpc_workers?.some(
        (w) => (w.claim || w.client_count) && w.device_ids.includes(device.id),
      );
      return occupied
        ? []
        : (node.rpc_workers || [])
            .filter(
              (w) =>
                w.management_mode === "managed" &&
                w.state === "ready" &&
                !w.claim &&
                w.device_ids.includes(device.id),
            )
            .map((worker) => ({
              device_id: device.id,
              worker_id: worker.id,
              label: `${node.name} · RPC ${worker.endpoint.port} · ${device.name}`,
            }));
    }),
  );
  function setPlacement(devices: PlacementDevice[]) {
    setConfig({ ...config, placement: { mode: "rpc", devices } });
  }
  const compatibleModel =
    selectedModel?.availability === "available" &&
    (!myllama || selectedModel.architecture === "qwen35moe");
  const validPlacement = myllama
    ? effectivePlacement.mode === "rpc" &&
      effectivePlacement.devices.length === 3 &&
      !!effectivePlacement.devices[0].worker_id &&
      !effectivePlacement.devices[1].worker_id &&
      effectivePlacement.devices[1].device_id === "local:cuda:0" &&
      !!effectivePlacement.devices[2].worker_id &&
      effectivePlacement.devices[0].worker_id !==
        effectivePlacement.devices[2].worker_id
    : effectivePlacement.mode === "local" ||
      (config.n_gpu_layers > 0 &&
        effectivePlacement.devices.some((d) => d.worker_id));
  const contextStep = myllama ? myllamaContextStep(config.parallel) : 1;
  const minContext = myllama ? minMyllamaContext(config.parallel) : 128;
  const validParallel =
    Number.isInteger(config.parallel) &&
    config.parallel >= 1 &&
    config.parallel <= 32;
  const validContext = myllama
    ? config.context_size >= 1024 &&
      config.context_size <= maxContext &&
      config.context_size % contextStep === 0
    : config.context_size >= config.parallel * 128 &&
      config.context_size <= maxContext;
  const canRecommend =
    !!selectedBackend?.available &&
    compatibleModel &&
    validPlacement &&
    validParallel;
  const canSubmit = canRecommend && validContext;
  const fields = [
    ["context_size", "上下文长度", minContext, maxContext, contextStep],
    ["parallel", "并行 slot 数", 1, 32, 1],
    ...(!myllama ? [["n_gpu_layers", "GPU 层数", 0, 999, 1] as const] : []),
  ] as const;
  return (
    <div className="inline-create-wrap">
      <section
        className="create-inline"
        role="region"
        aria-labelledby="create-title"
      >
        <div className="section-heading">
          <div>
            <h2 id="create-title">创建推理实例</h2>
          </div>
          <button
            className="icon"
            aria-label="取消创建实例"
            onClick={closeCreate}
            disabled={mutation.isPending}
          >
            <X />
          </button>
        </div>
        <form
          onSubmit={(e) => {
            e.preventDefault();
            if (canSubmit && !mutation.isPending) mutation.mutate();
          }}
        >
          <fieldset disabled={mutation.isPending}>
            <div className="form-grid">
              <label>
                推理后端
                <select
                  aria-label="推理后端"
                  value={backend}
                  onChange={(e) => {
                    const selected = e.target.value as InferenceBackend;
                    setBackend(selected);
                    if (selected !== "llama.cpp") {
                      const selectedMaxContext = contextLimits[selected];
                      setConfig((current) => ({
                        ...current,
                        modality: "text",
                        n_gpu_layers: 999,
                        context_size: Math.max(
                          minMyllamaContext(current.parallel),
                          Math.floor(
                            Math.min(selectedMaxContext, current.context_size) /
                              myllamaContextStep(current.parallel),
                          ) * myllamaContextStep(current.parallel),
                        ),
                        placement:
                          current.placement?.mode === "rpc"
                            ? current.placement
                            : { mode: "rpc", devices: [] },
                      }));
                    }
                  }}
                >
                  {backends.data?.backends.map((item) => (
                    <option key={item.id} value={item.id}>
                      {item.label}
                      {item.available ? "" : "（未就绪）"}
                    </option>
                  ))}
                </select>
              </label>
              <label>
                模型
                <select
                  aria-label="模型"
                  required
                  value={modelId}
                  onChange={(e) => chooseModel(e.target.value)}
                >
                  <option value="">选择已发现的 GGUF</option>
                  {models.data?.models
                    .filter(
                      (m) =>
                        m.node_id === nodeId && m.availability === "available",
                    )
                    .map((m) => (
                      <option key={m.id} value={m.id}>
                        {m.name}
                      </option>
                    ))}
                </select>
              </label>
            </div>
            {backends.error && (
              <div className="error" role="alert">
                {errorText(backends.error)}
              </div>
            )}
            {selectedBackend?.reason && (
              <div className="notice">{selectedBackend.reason}</div>
            )}
            {myllama && (
              <p className="muted">
                Qwen3.5 MoE 文本。按远端 RPC、本机 CUDA、远端 RPC
                的顺序选择设备。
              </p>
            )}
            {myllama && selectedModel && !compatibleModel && (
              <div className="notice">
                请选择 Qwen3.5 MoE 模型。其他模型可使用 llama.cpp。
              </div>
            )}
            {selectedModel && (
              <div className="form-grid">
                <label>
                  模型变体
                  <select
                    aria-label="模型变体"
                    required
                    value={
                      config.variant_id ||
                      selectedModel.default_variant_id ||
                      ""
                    }
                    onChange={(e) =>
                      setConfig({
                        ...config,
                        variant_id: e.target.value,
                      })
                    }
                  >
                    <option value="">选择量化变体</option>
                    {selectedModel.variants.map((v) => (
                      <option value={v.id} key={v.id}>
                        {v.name}
                      </option>
                    ))}
                  </select>
                </label>
                {!myllama && selectedModel.kind === "image_text" && (
                  <label>
                    输入类型
                    <select
                      aria-label="输入类型"
                      value={payload.config.modality}
                      onChange={(e) =>
                        setConfig({
                          ...config,
                          modality: e.target.value as "text" | "image_text",
                        })
                      }
                    >
                      <option value="text">仅文本</option>
                      <option value="image_text">图片 + 文本</option>
                    </select>
                  </label>
                )}
              </div>
            )}
            {!models.data?.models.length && (
              <div className="notice">
                将每个模型放入独立文件夹，主权重和投影放在同一模型包内。
              </div>
            )}
            <label>
              推理方式
              <select
                aria-label="推理方式"
                value={effectivePlacement.mode}
                onChange={(e) =>
                  setConfig({
                    ...config,
                    n_gpu_layers:
                      e.target.value === "rpc" && config.n_gpu_layers === 0
                        ? 99
                        : config.n_gpu_layers,
                    placement: {
                      mode: e.target.value as "local" | "rpc",
                      devices: [],
                    },
                  })
                }
              >
                {!myllama && <option value="local">单机</option>}
                <option value="rpc">多机 RPC</option>
              </select>
            </label>
            {effectivePlacement.mode === "rpc" && (
              <div className="placement-panel">
                <p className="muted">
                  选择空闲的已验证 worker；设备按选中顺序分配，权重为相对比例。
                </p>
                {options.map((option) => {
                  const selected = effectivePlacement.devices.find(
                    (d) =>
                      d.device_id === option.device_id &&
                      d.worker_id === option.worker_id,
                  );
                  return (
                    <div
                      className="placement-option"
                      key={`${option.device_id}:${option.worker_id || "local"}`}
                    >
                      <label className="check">
                        <input
                          type="checkbox"
                          checked={!!selected}
                          onChange={(e) =>
                            setPlacement(
                              e.target.checked
                                ? [
                                    ...effectivePlacement.devices.filter(
                                      (d) => d.device_id !== option.device_id,
                                    ),
                                    {
                                      device_id: option.device_id,
                                      worker_id: option.worker_id,
                                      weight: 1,
                                    },
                                  ]
                                : effectivePlacement.devices.filter(
                                    (d) => d.device_id !== option.device_id,
                                  ),
                            )
                          }
                        />
                        {option.label}
                      </label>
                    </div>
                  );
                })}
                {!options.some((o) => o.worker_id) && (
                  <div className="notice">
                    暂无空闲且已验证的远端 RPC。请先在节点页面完成部署。
                  </div>
                )}
                {effectivePlacement.devices.map((item, index) => (
                  <div className="placement-option" key={item.device_id}>
                    <span>
                      {index + 1}.{" "}
                      {
                        options.find(
                          (o) =>
                            o.device_id === item.device_id &&
                            o.worker_id === item.worker_id,
                        )?.label
                      }
                    </span>
                    <input
                      aria-label={`设备 ${index + 1} 分配权重`}
                      type="number"
                      min={0.001}
                      max={100000}
                      step="any"
                      required
                      value={item.weight}
                      onChange={(e) =>
                        setPlacement(
                          effectivePlacement.devices.map((d) =>
                            d.device_id === item.device_id
                              ? { ...d, weight: Number(e.target.value) }
                              : d,
                          ),
                        )
                      }
                    />
                    {index > 0 && (
                      <button
                        type="button"
                        className="small"
                        onClick={() => {
                          const ordered = [...effectivePlacement.devices];
                          [ordered[index - 1], ordered[index]] = [
                            ordered[index],
                            ordered[index - 1],
                          ];
                          setPlacement(ordered);
                        }}
                      >
                        前移
                      </button>
                    )}
                  </div>
                ))}
              </div>
            )}
            <label>
              实例名称
              <input
                aria-label="实例名称"
                maxLength={100}
                value={name}
                onChange={(e) => setName(e.target.value)}
                placeholder="默认使用模型名称"
              />
            </label>
            <div className="form-grid">
              {fields.map(([key, label, min, max, step]) => (
                <label key={key}>
                  {label}
                  <input
                    aria-label={label}
                    type="number"
                    required
                    min={min}
                    max={max}
                    step={step}
                    value={payload.config[key]}
                    onChange={(e) =>
                      setConfig({ ...config, [key]: Number(e.target.value) })
                    }
                  />
                </label>
              ))}
            </div>
            {myllama && (
              <p className="muted">
                总上下文分给各 slot，须为 {contextStep} 的倍数。
                {!validContext &&
                  validParallel &&
                  " 请调整总上下文或 slot 数。"}
              </p>
            )}
            <div className="memory-recommendation">
              <button
                type="button"
                className="small"
                disabled={
                  !canRecommend ||
                  recommendation.isPending ||
                  mutation.isPending
                }
                onClick={() => recommendation.mutate(recommendationKey)}
              >
                {recommendation.isPending ? "正在估算…" : "根据内存推荐"}
              </button>
              {recommendation.error &&
                recommendation.variables === recommendationKey && (
                  <p className="error" role="alert">
                    {errorText(recommendation.error)}
                  </p>
                )}
              {advice && (
                <div className="recommendation-result" aria-live="polite">
                  <p className="muted">{advice.message}</p>
                  {advice.config && (
                    <p>
                      建议上下文 {advice.config.context_size.toLocaleString()} ·{" "}
                      {advice.config.parallel} 个 slot
                    </p>
                  )}
                  <ul>
                    {advice.memory.map((item, index) => (
                      <li key={index}>
                        {item.label} · 预计 {bytes(item.estimated_bytes)} / 预算{" "}
                        {bytes(item.budget_bytes)}（可用{" "}
                        {bytes(item.available_bytes)}）
                      </li>
                    ))}
                  </ul>
                  {advice.config && (
                    <button
                      type="button"
                      className="small"
                      disabled={mutation.isPending}
                      onClick={() =>
                        setConfig((current) => ({
                          ...current,
                          ...advice.config,
                        }))
                      }
                    >
                      应用推荐
                    </button>
                  )}
                </div>
              )}
            </div>
          </fieldset>
          {mutation.error && (
            <div className="error" role="alert">
              <AlertCircle size={16} />
              {errorText(mutation.error)}
            </div>
          )}
          <div className="modal-actions">
            <button
              type="button"
              onClick={closeCreate}
              disabled={mutation.isPending}
            >
              取消
            </button>
            <button
              className="primary"
              disabled={!canSubmit || mutation.isPending}
            >
              <Play size={16} />
              {mutation.isPending ? "正在创建…" : "创建并启动"}
            </button>
          </div>
        </form>
      </section>
    </div>
  );
}
