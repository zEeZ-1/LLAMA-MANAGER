# myllama_v5

2026-12-18 · Jetson Orin Nano SM87 · Linux aarch64 · CUDA 13.2

冻结当前 **F0 基线**：HQPC 稀疏 19 档候选、H4 全枚举、固定 1024 参考后缀（`phase8-v1 fixed-min 0 1024`）、Observed DP + Robust M1，并沿用 Phase 9 服务构建的 Prefill/Decode 路由。以下是三机 Qwen3.5-35B-A3B IQ3_M 的默认配置。

| 项目 | 默认值 |
|---|---|
| Planner | HQPC-H4-Exact-Fixed1024（F0） |
| 后缀 | Fixed1024；`phase8-v1 fixed-min 0 1024` |
| 候选 | 128,192,256,320,384,448,512,640,768,896,1024,1280,1536,1792,2048,2560,3072,3584,4096（19 档，按序列边界裁剪） |
| 时间模型 | Observed DP，Robust M1 |
| P / Q / 最大窗口 | 6 / 2 / 8 |
| context / logical batch / reserve | 16640 / 16384 / 4096 |
| 分层 / Rank 顺序 | 12 / 14 / 14，对应 .12 / .13 / .11 |
| KV / MTP / M2 | Q8_0 / 关闭 / 停用 |
| Attention Mask / MMQ | 有界展开，每连接 4 MiB 暂存 / Tile C |

Prefill 和符合条件的混合 Batch 走统一滚动执行器。纯 Decode 走原生合批。P6 降低了图槽上限，实际峰值还取决于上下文、并发和各设备可用内存。F0 需要 `reserve 4096` 与 19 档候选网格。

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

`profiles/default.profile` 使用 reserve 4096、context 16640、batch 16384；`profiles/32k.profile` 使用 context 33024、batch 32768。多服务槽可用 `--parallel`，应选择与槽数对齐的上下文，使实际上下文与 profile 一致。默认 HTTP 监听 `127.0.0.1:18236`。地址、RPC 端口和 CUDA 路径可用发行包已有的 `MYLLAMA_HTTP_HOST`、`MYLLAMA_HTTP_PORT`、`MYLLAMA_RPC_SERVERS`、`MYLLAMA_RPC_PORT`、`MYLLAMA_CUDA_LIB_DIR` 设置。

发布入口默认用调度器的可观测进度重建时间日历。没有接入实验用的远端 GPU 事件流时，未确认启动的图使用保守估计。

## 版本来源

主控使用 F0 基线构建：稀疏 19 档候选、H4 全枚举、Fixed1024 参考后缀、Observed/grouped-release 修复与紧凑因果 Mask。两台 worker 沿用 v4 的 RPC Mask 和 Tile C。`source/f0/` 保存冻结源码快照，`source/hqpc/` 保存调度头文件与补丁，`benchmarks/f0-freeze.json` 记录冻结配置与校验摘要。F0 的批次与真实服务对照见 `profiling/v5-minicpm5/m1-long/wide128/sparse-e2e/TOTAL_REPORT.md`。

- [版本及发布参数](manifest.json)
- [F0 冻结记录](benchmarks/f0-freeze.json)
- [主控源码与补丁](source/hqpc/)
- [F0 源码快照](source/f0/)


## 内置 MiniCPM5 扩展

本运行包同时内置 `minicpm5_moe` 扩展，无需单独安装 `myllama_v5_minicpm5` 包：

- 控制器扩展库在 `build/`（`libllama.so.1`、`libggml-base.so.1`、`libllama-server-impl.so`），与 `controller/` 的 F0 基线一致；
- 滚动配置模板：`service.profile`（`rolling-v1 4096 8 8192 8192`，校准行 99.13…）；
- 标定：`results/selected.cost`、`selected.cost.p8`（`phase8-v1 fixed-min 0 1024`）、`selected.cost.m1long`、`validated-m1.json`；
- 源码：`source/minicpm5-moe.cpp`、`source/src/`、`source/upstream-minicpm5.diff`、`source/rolling-kv.patch`；
- 冻结记录：`benchmarks/minicpm5-f0-freeze.json`。

AscInferNet 默认直接使用 `myllama_v5_root` 下的扩展目录；旧的 `runtime.myllama_v5_minicpm_root` 配置仍可作为兼容覆盖项使用。

模型权重仍需另行放入单独目录；`results/validated-m1.json` 仅在模型、节点布局和文件指纹匹配时启用预测调度。
