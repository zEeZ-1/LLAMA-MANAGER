# myllama v6.7 预发布

v6.7 是面向三台 Jetson Orin Nano 的 MiniCPM5-15B-A2.5B Q4_K_M 批量推理实验包。它提供运行库、分块规划器、标定表、源码和验收记录。入口 `run67.py` 接收多条请求的 Token ID 数组，依赖既有 v5/v5.1 运行库、模型文件、profiling 集群封装和构建缓存。

## 主要变化

- 每条请求使用独立的 Q8_0 KV 流。单流容量根据最长请求及生成余量按 256 对齐，全部 KV 流的总容量上限为 131,072 token。请求长度差距较大时，短请求也会按同一容量预留。
- 请求按长度稳定降序排列，每个请求的分块连续执行。尾部余量严格小于半块时向前合并，恰好半块时独立执行。合并范围限定在同一请求内。
- MiniCPM5 的连续因果注意力在满足条件且至少有 8 行时使用 SM87 紧凑掩码。较小的块沿用常规掩码。发布配置为三机 10/10/8 层、P4、Q2，默认标称块宽 2048。
- 4096 是可选档。8192 是单条 8192-token 输入、仅生成 1 token、P2 的压力测试档。标定表指纹不匹配时回退到 1024 基准。

## 下载与验证

[运行包和 SHA256](https://github.com/zEeZ-1/LLAMA-MANAGER/releases/tag/myllama_v6_7)

```bash
sha256sum -c myllama_v6_7-runtime.tar.gz.sha256
tar -xzf myllama_v6_7-runtime.tar.gz
cd myllama_v6_7
sha256sum -c SHA256SUMS
python3 -B tests/test_plan.py
python3 -B tests/test_wide.py
```

完整实验的路径、RPC 拓扑和依赖见归档内的 `README.md`。包内记录的三机验收包含同切法同步对照，检查了预填充和后续两步解码的全词表输出。本次发布复核了归档和包内文件的校验值，并通过上述两项规划测试。实验包的入口是批量 Token 测试，AscInferNet 暂无对应的 v6.7 实例配置。
