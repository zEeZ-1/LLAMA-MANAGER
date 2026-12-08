# myllama_v5

2026-12-08 · Jetson Orin Nano SM87 · Linux aarch64 · CUDA 13.2

冻结 Phase 8 的 HQPC-H16-Min 选块策略，并采用 Phase 9 服务构建的 Prefill/Decode 路由。以下是三机 Qwen3.5-35B-A3B IQ3_M 的默认配置。

| 项目 | 默认值 |
|---|---|
| Planner | HQPC-H16-Min，Beam8 |
| 后缀 | 对同一模拟状态完整估算 Max 和 DCPP，取较早完成的计划 |
| 时间模型 | Observed DP，Robust M1 |
| P / Q / 最大窗口 | 6 / 2 / 8 |
| context / logical batch / reserve | 16640 / 16384 / 1024 |
| Chunk 候选 | 128–1024，步长 64，按合法序列边界裁剪 |
| 分层 / Rank 顺序 | 12 / 14 / 14，对应 .12 / .13 / .11 |
| KV / MTP / M2 | Q8_0 / 关闭 / 停用 |
| Attention Mask / MMQ | 有界展开，每连接 4 MiB 暂存 / Tile C |

Prefill 和符合条件的混合 Batch 走统一滚动执行器。纯 Decode 走原生合批。P6 降低了图槽上限，实际峰值还取决于上下文、并发和各设备可用内存。

## 启动

在三台设备上解压相同压缩包。模型另存，默认从 `models/` 或 `~/models/Qwen3.5-35B-A3B-IQ3_M/` 加载。可用 `MYLLAMA_MODEL` 指定模型路径。

```bash
# .12
./worker.sh 192.168.50.12

# .11
./worker.sh 192.168.50.11

# .13
./serve.sh
```

```bash
./serve.sh --version
./serve.sh --print-config
./serve.sh --dry-run
./serve.sh --slots 4
./serve.sh --profile profiles/32k.profile --slots 4
sha256sum -c SHA256SUMS
```

通过 `--slots` 调整 P。通过 `--profile` 一起指定上下文、逻辑 Batch 和最大窗口。H16-Min 要求 reserve1024。`profiles/32k.profile` 设置上下文 33024、逻辑 Batch 32768。多服务槽可用 `--parallel`，应选择与槽数对齐的上下文，使实际上下文与 profile 一致。默认 HTTP 监听 `127.0.0.1:18236`。地址、RPC 端口和 CUDA 路径可用发行包已有的 `MYLLAMA_HTTP_HOST`、`MYLLAMA_HTTP_PORT`、`MYLLAMA_RPC_SERVERS`、`MYLLAMA_RPC_PORT`、`MYLLAMA_CUDA_LIB_DIR` 设置。

发布入口默认用调度器的可观测进度重建时间日历。没有接入实验用的远端 GPU 事件流时，未确认启动的图使用保守估计。

## 版本来源

主控使用 Phase 9 的服务角色版二进制，冻结的选块实现源于 Phase 8。两台 worker 沿用 v4 的 RPC Mask 和 Tile C。Phase 8 和 Phase 9 归档对照的资源配置以各自结果为准。发布包使用 P6 完成启动参数核验与 12 个离线状态回放。三机冒烟在 .13 的 CUDA 驱动初始化阶段中止，记录已随包保存。

- [版本及发布参数](manifest.json)
- [主控源码与补丁](source/hqpc/)
- [Phase 8 配对](benchmarks/phase8-paired-summary.json)
- [Phase 9 配对](benchmarks/phase9-paired-summary.json)
- [v5 三机启动冒烟](benchmarks/v5-package-smoke.json)
