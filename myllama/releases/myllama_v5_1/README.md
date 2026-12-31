# myllama v5.1

v5.1 修正了 v5 F0 滚动预填充对主控准备耗时的估计。首次建图或图形状切换偶尔需要较长的准备时间。调度器现在会剔除这类突增和明显离群样本，避免高估后续每个分块的准备耗时，从而减少由这类误判引起的异常大分块。补丁随包放在 `source/hqpc/v5.1-setup-robust.patch`。

## 运行配置

- 默认配置面向三台 Jetson Orin Nano，环境为 Linux aarch64、SM87 和 CUDA 13.2。
- Qwen3.5-35B-A3B IQ3_M 沿用 F0 的 19 档候选、H4 全枚举、固定 1024 参考后缀和 Observed DP / Robust M1。图槽上限为 P6，队列深度为 Q2，窗口为 W8，物理 reserve 为 4096。
- 纯解码使用原生批处理。预填充和符合调度条件的混合批次使用滚动执行器。随包提供 MiniCPM5 的模型加载与因果 KV 滚动扩展。M1 预测调度按模型、节点布局和文件指纹匹配。

## 下载与启动

[运行包和 SHA256](https://github.com/zEeZ-1/LLAMA-MANAGER/releases/tag/myllama_v5_1)

```bash
sha256sum -c myllama_v5_1-runtime.tar.gz.sha256
tar -xzf myllama_v5_1-runtime.tar.gz
cd myllama_v5_1
sha256sum -c SHA256SUMS
./serve.sh --print-config
```

将归档解压到三台设备。两台远端使用包内 `worker.sh`，主控使用 `serve.sh`。启动前按实际网络设置 `MYLLAMA_RPC_SERVERS`，并通过 `MYLLAMA_MODEL` 提供 GGUF 路径。完整参数、源码和默认 profile 位于归档内。GGUF 权重单独准备。

本次发布验证了归档和包内文件的校验值，以及解包后的 `--version` 和 `--dry-run`。
