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

const minicpmArch = "minicpm5_moe";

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
    nodes = useNodes();
  const client = useQueryClient();
  const [modelId, setModelId] = useState(createModel || "");
  const backends = useBackends();
  const [backendChoice, setBackend] = useState<InferenceBackend>();
  const selectedModel = models.data?.models.find((m) => m.id === modelId);
  const minicpmModel = selectedModel?.architecture === minicpmArch;
  const backend =
    backendChoice ??
    (minicpmModel ? "myllama_v5" : (backends.data?.default ?? "llama.cpp"));
  const selectedBackend = backends.data?.backends.find(
    (item) => item.id === backend,
  );
  const myllama = backend !== "llama.cpp";
  const minicpm = minicpmModel && backend === "myllama_v5";
  const threeRankBackend = myllama && !minicpm;
  const minicpmSupport = minicpm
    ? selectedBackend?.model_support?.[minicpmArch]
    : undefined;
  const maxContext = minicpmSupport?.max_context ?? contextLimits[backend];
  const nodeId = "local";
  const [name, setName] = useState("");
  const [nodeCount, setNodeCount] = useState(0);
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
  });
  function chooseModel(id: string) {
    setModelId(id);
    if (
      models.data?.models.find((model) => model.id === id)?.architecture ===
      minicpmArch
    ) {
      setBackend("myllama_v5");
    }
    setConfig((current) => ({
      ...current,
      variant_id: undefined,
      modality: undefined,
    }));
  }
  const placement = config.placement ?? {
    mode: myllama ? ("rpc" as const) : ("local" as const),
    devices: [],
  };
  const options = (nodes.data?.nodes || []).flatMap((node) =>
    node.devices.flatMap((device) => {
      if (device.backend !== "cuda") return [];
      if (node.id === "local") {
        if (threeRankBackend && device.id !== "local:cuda:0") return [];
        return [
          {
            node_id: node.id,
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
              node_id: node.id,
              device_id: device.id,
              worker_id: worker.id,
              label: `${node.name} · RPC ${worker.endpoint.port} · ${device.name}`,
            }));
    }),
  );
  const effectivePlacement =
    threeRankBackend && placement.mode === "local"
      ? { mode: "rpc" as const, devices: [] }
      : placement;
  const canSelectNodeCount = minicpm && effectivePlacement.mode === "rpc";
  const selectedOptions = effectivePlacement.devices.map((device) =>
    options.find(
      (option) =>
        option.device_id === device.device_id &&
        option.worker_id === device.worker_id,
    ),
  );
  const selectedNodes = new Set(
    selectedOptions.flatMap((option) => (option ? [option.node_id] : [])),
  );
  const availableNodeCount = new Set(options.map((option) => option.node_id))
    .size;
  const matchesNodeCount =
    !canSelectNodeCount || !nodeCount || selectedNodes.size === nodeCount;
  const payload = {
    model_id: modelId,
    backend,
    config: {
      ...config,
      placement: effectivePlacement,
      n_gpu_layers:
        myllama && effectivePlacement.mode === "rpc"
          ? 999
          : config.n_gpu_layers,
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
  function setPlacement(devices: PlacementDevice[]) {
    setConfig({ ...config, placement: { mode: "rpc", devices } });
  }
  const compatibleModel =
    selectedModel?.availability === "available" &&
    (!myllama ||
      selectedModel.architecture === "qwen35moe" ||
      (!!minicpmSupport && !minicpmSupport.reason));
  const validPlacement = threeRankBackend
    ? effectivePlacement.mode === "rpc" &&
      effectivePlacement.devices.length === 3 &&
      !!effectivePlacement.devices[0].worker_id &&
      !effectivePlacement.devices[1].worker_id &&
      effectivePlacement.devices[1].device_id === "local:cuda:0" &&
      !!effectivePlacement.devices[2].worker_id &&
      effectivePlacement.devices[0].worker_id !==
        effectivePlacement.devices[2].worker_id
    : effectivePlacement.mode === "local" ||
      (payload.config.n_gpu_layers > 0 &&
        effectivePlacement.devices.some((d) => d.worker_id));
  const { context_size: contextSize, parallel } = payload.config;
  const contextStep = myllama ? myllamaContextStep(parallel) : 1;
  const minContext = myllama ? minMyllamaContext(parallel) : 128;
  const validParallel =
    Number.isInteger(parallel) && parallel >= 1 && parallel <= 32;
  const validContext = myllama
    ? contextSize >= 1024 &&
      contextSize <= maxContext &&
      contextSize % contextStep === 0
    : contextSize >= parallel * 128 && contextSize <= maxContext;
  const canRecommend =
    !!selectedBackend?.available &&
    compatibleModel &&
    validPlacement &&
    selectedOptions.every(Boolean) &&
    matchesNodeCount &&
    validParallel;
  const canSubmit = canRecommend && validContext;
  const fields = [
    ["context_size", "上下文长度", minContext, maxContext, contextStep],
    ["parallel", "并行 slot 数", 1, 32, 1],
    ...(!myllama || (minicpm && effectivePlacement.mode === "local")
      ? [["n_gpu_layers", "GPU 层数", 0, 999, 1] as const]
      : []),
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
                      const selectedMaxContext =
                        selected === "myllama_v5" && minicpmModel
                          ? (backends.data?.backends.find(
                              (item) => item.id === selected,
                            )?.model_support?.[minicpmArch]?.max_context ??
                            contextLimits[selected])
                          : contextLimits[selected];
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
            {myllama && !minicpm && (
              <p className="muted">
                按远端 RPC、本机 CUDA、远端 RPC 的顺序选择设备。
              </p>
            )}
            {minicpmSupport?.reason && (
              <div className="notice" role="alert">
                {minicpmSupport.reason}
              </div>
            )}
            {minicpm && !minicpmSupport && selectedBackend && (
              <div className="notice">当前管理后端未提供 MiniCPM5 支持。</div>
            )}
            {myllama && !minicpm && selectedModel && !compatibleModel && (
              <div className="notice">
                {minicpmModel
                  ? "请选择 myllama v5 运行已标定的 MiniCPM5。"
                  : "请选择 Qwen3.5 MoE 模型，或切换推理后端。"}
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
                {!threeRankBackend && (
                  <option value="local">
                    {minicpm ? "本机单节点" : "单机"}
                  </option>
                )}
                <option value="rpc">{minicpm ? "RPC 分片" : "多机 RPC"}</option>
              </select>
            </label>
            {effectivePlacement.mode === "rpc" && (
              <div className="placement-panel">
                {canSelectNodeCount && (
                  <label>
                    计算节点数
                    <select
                      aria-label="计算节点数"
                      value={nodeCount}
                      onChange={(e) => setNodeCount(Number(e.target.value))}
                    >
                      <option value={0}>按勾选节点计算</option>
                      {Array.from(
                        { length: Math.max(availableNodeCount, nodeCount) },
                        (_, index) => index + 1,
                      ).map((count) => (
                        <option
                          key={count}
                          value={count}
                          disabled={count > availableNodeCount}
                        >
                          {count} 台
                        </option>
                      ))}
                    </select>
                  </label>
                )}
                {canSelectNodeCount && (
                  <p className="muted" role="status">
                    已选 {selectedNodes.size}
                    {nodeCount ? ` / ${nodeCount}` : ""} 台计算节点
                    {!matchesNodeCount && "，请调整勾选。"}
                  </p>
                )}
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
                          disabled={
                            canSelectNodeCount &&
                            nodeCount > 0 &&
                            !selectedNodes.has(option.node_id) &&
                            selectedNodes.size >= nodeCount
                          }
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
                      {selectedOptions[index]?.label ?? item.device_id}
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
                    {!selectedOptions[index] && (
                      <button
                        type="button"
                        className="small"
                        onClick={() =>
                          setPlacement(
                            effectivePlacement.devices.filter(
                              (device) => device.device_id !== item.device_id,
                            ),
                          )
                        }
                      >
                        移除不可用设备
                      </button>
                    )}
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
                {validContext &&
                  validParallel &&
                  ` 每个 slot ${(contextSize / parallel).toLocaleString()} tokens。`}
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
