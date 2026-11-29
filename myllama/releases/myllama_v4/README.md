# myllama_v4

2026-11-28 · Jetson Orin Nano SM87 · Linux aarch64 · CUDA 13.2

这是统一 prefill 执行器的冻结版。整窗与滚动使用相同的主控派发和回收逻辑。已完成计算图、输入和跨段缓冲准备的块进入 rank 0 Ready Queue，入队后固定块边界。独立主控线程派发各 rank 的任务，末段按图槽压力、输出和 batch 结束确认完成，再回收资源。归档含主控与 worker 运行文件、配置、源码补丁及验收记录。GGUF 单独存放。

## 启动

将归档解压到三台设备。主控需要 Python 3、Bash 和 Jetson CUDA 13.2 运行库。也可以使用已经部署的 myllama_v3 RPC worker，其 RPC 二进制和算子来自同一个运行包。

```bash
# .12
./worker.sh 192.168.50.12

# .11
./worker.sh 192.168.50.11

# .13
./serve.sh
```

主控默认监听 `127.0.0.1:18236`，两台 worker 使用 `50236`。默认模型为 Qwen3.5-35B-A3B IQ3_M，可放入 `models/` 或 `~/models/Qwen3.5-35B-A3B-IQ3_M/`。也可用 `MYLLAMA_MODEL` 指定 GGUF。切换 RPC 地址用 `MYLLAMA_RPC_SERVERS`，切换 worker 端口用 `MYLLAMA_RPC_PORT`，切换 HTTP 监听用 `MYLLAMA_HTTP_HOST` 和 `MYLLAMA_HTTP_PORT`。CUDA 库位于其他目录时设置 `MYLLAMA_CUDA_LIB_DIR`。

| 设置 | 默认值 |
|---|---|
| prefill 执行方式 | 统一滚动 |
| H / Q / P / 最大窗口 | 4 / 2 / 7 / 8 |
| context / logical batch / ubatch | 16640 / 16384 / 1024 |
| 分层与节点顺序 | 12 / 14 / 14，.12 / .13 / .11 |
| KV / 推测解码 | Q8_0 / 关闭 |

使用 `--mode window` 切换整窗模式。使用 `--lookahead`、`--ready`、`--slots` 配置 H、Q、P。滚动时 Q 控制已准备的待发块数，P 控制全流水线图槽数。整窗模式每组准备 P 个块再放行，最后不足 P 个块时放行剩余块。上下文、逻辑 batch、ubatch 和最大窗口由同一 profile 一并设定，使用 `--profile` 切换。

```bash
./serve.sh --version
./serve.sh --dry-run
./serve.sh --mode window --slots 7
./serve.sh --profile profiles/32k-512.profile --slots 4
sha256sum -c SHA256SUMS
```

`profiles/32k-512.profile` 保存了图槽扫描所用的 32K 容量。扫描的固定 512 切法来自回放，启动此 profile 时仍由规划器决定块边界。

## 冻结与验证

- 主控加载的是 `controller/` 下经过三机验证的两个原始动态库。远端 worker 使用 `bin/` 中的兼容库。发布与诊断构建的指标分别汇总。[执行器验收](benchmarks/executor-results.json) · [图槽扫描](benchmarks/p-sweep.csv) · [回收与参数对照](benchmarks/slot-decisions.json)
- 同切法的 4096-token prefill，统一滚动为 4.797 s，统一整窗为 4.880 s。用归档的主控入口另行验证了 4096 和 9473 token 的流式 HTTP，并在结束后检查了三机状态。[归档入口验收](benchmarks/package-smoke.json)
- 在 `source/base-commit.txt` 指定的基线运行 `git apply source/myllama_v4.patch`，可复现冻结时的源码改动。补丁路径应指向本包。编译和链接记录保存于 `source/build-metadata.json`，其中路径反映构建机器的本地布局。[源码基线](source/base-commit.txt) · [源码补丁](source/myllama_v4.patch) · [构建记录](source/build-metadata.json)
