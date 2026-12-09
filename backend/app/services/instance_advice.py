"""Estimate a starting configuration from file sizes and current memory samples."""

import math
from pathlib import Path

from ..runtime.myllama_v4 import MAX_CONTEXT, MIN_CONTEXT
from ..runtime.myllama_v5 import MINICPM_ARCH, MINICPM_MAX_CONTEXT, V5_MAX_CONTEXT

MIB = 1024**2


def positive(value, default):
    return value if type(value) is int and value > 0 else default


def cache_bytes_per_token(metadata, cache_k, cache_v):
    arch = metadata.get("general.architecture", "")
    layers = positive(metadata.get(f"{arch}.block_count"), 64)
    embedding = positive(metadata.get(f"{arch}.embedding_length"), 8192)
    heads = positive(metadata.get(f"{arch}.attention.head_count"), 0)
    kv_heads = positive(metadata.get(f"{arch}.attention.head_count_kv"), heads)
    interval = positive(metadata.get(f"{arch}.full_attention_interval"), 1)
    if arch in {"qwen35", "qwen35moe"} and interval > 1:
        layers = math.ceil(layers / interval)
    if heads and kv_heads:
        width = math.ceil(embedding / heads)
        k = kv_heads * positive(metadata.get(f"{arch}.attention.key_length"), width)
        v = kv_heads * positive(metadata.get(f"{arch}.attention.value_length"), width)
    else:
        k = v = embedding
    precision = {"f32": 4, "f16": 2, "bf16": 2, "q8_0": 34 / 32}
    return math.ceil(
        layers * (k * precision.get(cache_k, 2) + v * precision.get(cache_v, 2))
    )


def recommend(backend, config, model, nodes):
    memory = {}
    max_context = {"myllama_v4": MAX_CONTEXT, "myllama_v5": V5_MAX_CONTEXT}.get(backend)
    if backend == "myllama_v5" and model["architecture"] == MINICPM_ARCH:
        max_context = MINICPM_MAX_CONTEXT
    context_limit = max_context or 8192

    def budget(node, device=None):
        if node.get("telemetry_stale") or node.get("status") == "offline":
            raise ValueError(f"{node['name']} 的内存采样已过期或节点离线")
        dedicated = device and device["memory_kind"] == "dedicated"
        pool = device["id"] if dedicated else f"{node['id']}:system"
        if device and device["memory_kind"] == "unknown":
            raise ValueError(f"{device['name']} 缺少可用显存数据")
        if pool not in memory:
            available = (
                device["memory_free"] if dedicated else node["memory_info"]["available"]
            )
            if available is None:
                raise ValueError(f"{node['name']} 缺少可用内存数据")
            reserve = max(256 * MIB, math.ceil(available * 0.06))
            memory[pool] = {
                "label": f"{node['name']} · {device['name']}"
                if dedicated
                else node["name"],
                "available_bytes": available,
                "budget_bytes": max(0, available - reserve),
                "fixed_bytes": 0,
                "estimated_bytes": 0,
            }
        return pool

    local = nodes["local"]
    host = budget(local)
    memory[host]["fixed_bytes"] += 256 * MIB
    if model.get("projector_path"):
        vision = next(
            (d for d in local["devices"] if d["id"] == config.vision_device_id), None
        )
        if not vision and config.vision_device_id != "cpu":
            raise ValueError("所选视觉编码设备不可用")
        memory[budget(local, vision)]["fixed_bytes"] += (
            Path(model["projector_path"]).stat().st_size + 256 * MIB
        )
    devices = {d["id"]: (n, d) for n in nodes.values() for d in n["devices"]}
    pools = []
    placement = config.placement
    gpu_layers = config.n_gpu_layers
    if placement.mode == "rpc":
        for item in placement.devices:
            node, device = devices[item.device_id]
            pools.append(budget(node, device))
        # Estimation assumes full offload. Partial offload has a separate CPU
        # allocation and does not follow the same layer distribution.
        gpu_layers = 999
    elif gpu_layers:
        cuda = [d for d in local["devices"] if d["backend"] == "cuda"]
        if not cuda:
            raise ValueError("未发现本机 CUDA 设备，可改用 CPU 或多机 RPC")
        if len(cuda) > 1:
            raise ValueError(
                "本机多 GPU 的自动分片不可估算，请选择 CPU 或显式 RPC 分片"
            )
        pools.append(budget(local, cuda[0]))
        gpu_layers = 999
    else:
        pools.append(host)

    workspace = (384 if max_context is not None else 256) * MIB
    for pool in pools:
        memory[pool]["fixed_bytes"] += workspace

    metadata = model["metadata"]
    weight_bytes = math.ceil(model["size_bytes"] * 1.04)
    per_token = cache_bytes_per_token(
        metadata, config.cache_type_k, config.cache_type_v
    )
    train = positive(metadata.get(f"{model['architecture']}.context_length"), 4096)
    minimum = MIN_CONTEXT if max_context is not None else 256
    if model.get("projector_path"):
        minimum = max(minimum, math.ceil((config.image_max_tokens + 256) / 256) * 256)
    capacities = {
        pool: max(0, memory[pool]["budget_bytes"] - memory[pool]["fixed_bytes"])
        for pool in pools
    }
    total = sum(capacities.values())
    # Leave margin for rounding distribution to entire layers and for the
    # embedding/output tensors that don't follow fractional layer weights.
    usable = total * (0.97 if placement.mode == "rpc" else 1)
    affordable = math.floor((usable - weight_bytes) / per_token)
    parallel = config.parallel
    while (
        parallel > 1
        and min(affordable, context_limit, train * parallel)
        < max(minimum, 1024) * parallel
    ):
        parallel -= 1
    maximum = min(train * parallel, context_limit)
    step = 256 * parallel
    context = min(maximum, affordable) // step * step
    fits = (
        context >= minimum * parallel
        and all(capacities.values())
        and all(m["budget_bytes"] >= m["fixed_bytes"] for m in memory.values())
    )
    suggested = {}
    if fits:
        if placement.mode == "rpc":
            counts = {pool: pools.count(pool) for pool in capacities}
            weights = [capacities[pool] / counts[pool] for pool in pools]
            scale = max(weights) / 100
            suggested["placement"] = {
                "mode": "rpc",
                "devices": [
                    {
                        **item.model_dump(),
                        "weight": max(0.001, round(weight / scale, 3)),
                    }
                    for item, weight in zip(placement.devices, weights, strict=True)
                ],
            }
        suggested.update(
            context_size=context, parallel=parallel, n_gpu_layers=gpu_layers
        )
    requested_bytes = weight_bytes + per_token * (context if fits else minimum)
    for pool, capacity in capacities.items():
        memory[pool]["estimated_bytes"] = (
            math.ceil(requested_bytes * capacity / total)
            if total
            else math.ceil(requested_bytes / len(capacities))
        )
    for item in memory.values():
        item["estimated_bytes"] += item.pop("fixed_bytes")
    return {
        "config": suggested or None,
        "memory": list(memory.values()),
        "message": (
            "根据当前可用内存估算。实际占用受整层分配和运行时缓冲影响。"
            if fits
            else "所选资源的可用内存不足以推荐此模型。可换小变体、释放内存或调整设备。"
        ),
    }
