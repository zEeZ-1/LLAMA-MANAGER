# myllama_v4 简要架构

v4 面向三台 Jetson Orin Nano 的单请求分布式推理，将整窗与滚动预填充统一到同一套主控执行器。源码基线、冻结库及默认配置由 [manifest.json](releases/myllama_v4/manifest.json) 记录。

## 模块与部署

| 模块 | 职责 |
| --- | --- |
| `serve.sh` → `serve.py` | 读取 profile，校验调度参数，清理继承的调度开关，设置库路径和算子覆盖，最后通过 `exec` 进入 `llama-server`。Python 入口不常驻代理请求。 |
| `controller/libllama.so.1` | 冻结的主控上下文与分块规划实现，负责准备计算图、输入和状态，并把准备完成的块发布给执行器。 |
| `controller/libggml-base.so.1` | 冻结的主控执行器实现，包含独立派发线程、设备队列、边界传输和完成确认 / 资源回收。 |
| `bin/`、`kernels/` | 基础运行时、主控 / RPC 程序与定制 CUDA 算子。主控优先加载 `controller/` 的两个库；worker 使用 `bin/` 的兼容库，可复用既有 v3 worker。 |
| `profiles/` | 保存上下文、逻辑 batch、ubatch 上限、最大窗口和规划器成本模型，约束规划与执行使用同一套容量设置。 |

默认设备链为首端 RPC → 主控本机 CUDA → 末端 RPC。worker 负责本机模型分层、状态与图执行，统一调度留在主控的 `llama-server` 进程内。

## 执行流程

```mermaid
flowchart TD
    A[主控：profile 与执行快照] --> B[规划下一块]
    B --> C[准备计算图、输入与跨段缓冲]
    C --> D[rank 0 Ready Queue：块边界固定]
    D --> E[主控：独立派发线程]
    E --> F[首端 RPC worker]
    F --> G[主控本机 CUDA]
    G --> H[末端 RPC worker]
    H --> I[完成确认、输出与图槽回收]
    I -. 资源快照与背压 .-> A
```

准备线程先取得可用图槽，再依据 profile 和执行器快照规划尚未发布的块。块的图、输入和跨段缓冲准备完成后才进入就绪队列，发布后固定边界。

派发线程独立推进各 rank，按顺序消费块并处理跨段数据可见性。末段根据图槽回收压力、输出需求或 batch 收尾发出完成确认；收到确认后才释放对应资源。图提交和设备执行完成分别记账，避免图槽仍被设备使用时就被覆盖。

## 两种模式共用一个执行器

- **滚动模式 `rolling`：** 准备完成的块及时放行，准备与设备执行可以交叠；队列或图槽达到上限时，准备端等待背压解除。
- **整窗模式 `window`：** 每组准备 P 个块后统一放行，最后不足一组的块在收尾时放行。设备派发和完成回收仍使用同一实现。

两种模式改变的是块的放行时机。切换模式保留一致的设备队列、依赖顺序和回收规则。

## 配置职责

| 参数 | 含义 | 默认 |
| --- | --- | --- |
| H / `--lookahead` | 分块规划器的前瞻步数，影响尚未准备的块如何选择。 | 4 |
| Q / `--ready` | 滚动模式已发布、尚未由 rank 0 开始执行的块数上限。 | 2 |
| P / `--slots` | 全流水线可持有的图槽数；整窗模式也用它决定每组放行规模。 | 7 |
| W / profile 最大窗口 | profile 声明的窗口容量上界，P 不能超过它。 | 8 |

profile 同时约定 context、logical batch 与 ubatch 上限。切换 `--profile` 后，启动入口将这些设置一并传给引擎；块边界仍由规划器决定，ubatch 是上限而非固定切法。

v4 发布入口默认关闭推测解码。模型、RPC 地址、监听端口与 CUDA 库路径可由环境变量覆盖；`--dry-run` 用于查看启动命令。详细使用见 [版本 README](releases/myllama_v4/README.md)，统一执行器与规划器代码见 [源码补丁](releases/myllama_v4/source/myllama_v4.patch)。
