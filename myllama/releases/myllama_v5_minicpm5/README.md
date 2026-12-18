# myllama v5 MiniCPM5

适用于 Linux aarch64、Jetson Orin（SM87）和 CUDA 13.2。此扩展依赖同仓库的 [myllama v5 基础运行包](https://github.com/zEeZ-1/LLAMA-MANAGER/releases/tag/myllama_v5)，沿用其 `llama-server`、CUDA 算子和对应版本的 RPC worker。

主控库增加 `minicpm5_moe` GGUF 加载和计算图，并将滚动预填充扩展到 MiniCPM5 的因果 KV Cache。本版冻结当前 **F0 基线**：HQPC 稀疏 19 档候选、H4 全枚举、Fixed1024 参考后缀、Observed DP + Robust M1；默认 reserve 4096、P6/Q2/W8。AscInferNet 根据实例的上下文和 batch 生成 profile，支持调整并行数、节点及分片权重。节点布局和内存预算决定实例能否加载。

## 在 AscInferNet 中启用

先按 [基础运行包说明](../../README.md#取得运行包)安装 myllama v5，再从项目根目录下载和校验扩展：

```bash
gh release download myllama_v5_minicpm5 --repo zEeZ-1/LLAMA-MANAGER \
  --pattern 'myllama_v5_minicpm5-runtime.tar.gz*' --dir myllama/releases
(cd myllama/releases && sha256sum -c myllama_v5_minicpm5-runtime.tar.gz.sha256)
tar -xzf myllama/releases/myllama_v5_minicpm5-runtime.tar.gz -C myllama/releases
(cd myllama/releases/myllama_v5_minicpm5 && sha256sum -c SHA256SUMS)
```

在 `config/config.yaml` 的 `runtime` 中配置：

```yaml
runtime:
  myllama_v5_root: ./myllama/releases/myllama_v5
  myllama_v5_minicpm_root: ./myllama/releases/myllama_v5_minicpm5
```

把 MiniCPM5 GGUF 放入 AscInferNet 模型扫描目录下的独立文件夹。创建实例时选择该模型和 myllama v5，再按节点内存选择上下文及设备。包内提供测试所用 Q4_K_M 文件的 SHA256。GGUF 权重由部署者另行提供。

包内 `service.profile` 提供 F0 滚动执行模板（reserve 4096、P6/Q2/W8）。包内附带的 `results/selected.cost`、`.p8`、`.m1long` 与 `validated-m1.json` 仅在模型、节点顺序、分片和文件指纹完全匹配时启用预测调度；不匹配时回退到固定 1024 分块。运行包不包含模型权重和调试会话日志。

## 源码记录

`source/src/` 保存主控库中修改的加载器和上下文实现，模型图在 `source/minicpm5-moe.cpp`。调度头文件同步自 F0 基础包的 `source/hqpc/`（已复制到 `source/src/`）。`source/upstream-minicpm5.diff` 记录上游 MiniCPM5 变更，来自 [llama.cpp PR 32644](https://github.com/ggml-org/llama.cpp/pull/32644)。`source/rolling-kv.patch` 记录历史 MiniCPM 因果 KV 适配，F0 冻结源码见基础包 `source/f0/` 与 `benchmarks/f0-freeze.json`。
