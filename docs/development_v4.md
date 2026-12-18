# AscNet v4 后端选择与参数推荐

AscNet 界面版本为 v4，API 和前端包版本为 0.4.0。后端版本 `myllama_v4` 对应独立发布的 Jetson 运行包。

## 实例后端

- **llama.cpp** 使用现有可执行文件配置，支持原有的本机、RPC、文本和图文实例。
- **myllama v4** 从 `runtime.myllama_v4_root` 加载已解压的运行包，默认路径为 `myllama/releases/myllama_v4`。控制端使用包内冻结的两款主控动态库，以及包内 Orin 算子。CUDA 库路径由 `runtime.myllama_v4_cuda_lib_dir` 指定。
- v4 采用发布包的 Qwen3.5 MoE 文本配置。模型放入 AscNet 扫描目录的独立模型包中，权重另行提供。设备顺序为首端 RPC、本机 CUDA0、末端 RPC，两台远端需为匹配基线和协议、由 AscNet 管理的单 GPU worker。v4 与 llama.cpp 都通过 `-np` 设置 1 至 32 个并行 slot，默认 1 个。v4 总上下文范围为 1024 至 16640，须为 `256 × slot 数` 的倍数，以保持执行器 profile 与引擎实际容量一致。实例通过原有 supervisor 管理。

模型和量化变体、输入类型、推理方式、设备分片、上下文、slot 数和 GPU 层数按后端能力在创建表单显示。其他参数使用后端配置。v4 固定使用滚动预填充、H=4、Q=2、P=7、W=8 和原版发布的 profile 系数。创建时根据选定的上下文生成实例 profile，匹配引擎对逻辑 batch 的上下文上限，退出后清理该文件。slot 数属于服务端并发设置，P 属于预填充执行器的图槽上限。滚动预填充是否生效由运行时按批次形态和拓扑判定。老实例及现有 llama.cpp API 输入沿用原格式。

## 根据内存推荐

选择模型及计算设备后，点击 **根据内存推荐**。成功时可以应用推荐的总上下文长度、slot 数、GPU 层数和分片权重。系统内存池按节点去重，Jetson GPU 与 CPU 使用同一个池。独立 GPU 使用可用显存，图文实例按默认 CPU 视觉编码计入投影文件与缓冲空间。

后端根据选定 GGUF 变体（包括分片）的文件大小、KV 元数据、投影大小和运行时预留估算。分片权重依据各设备内存余量给出，预留空间覆盖部分层分布不均和其他缓冲。建议优先保留用户填写的 slot 数，在每 slot 可用上下文不足时减少并发。上下文按总量显示，分给所选 slots。内存不足时展示估算与预算，离线、过期或缺少指标时显示原因。

估算使用采样时刻的资源。实际分配受整层粒度、模型的循环状态、缓存、预填充图和其他进程影响，估算结果只作为创建参数的起点。

`GET /api/v1/backends` 返回后端列表及可用性，`POST /api/v1/instances/recommend` 计算建议且不占用 worker。创建请求用 `backend` 选运行时，省略时沿用 llama.cpp。


## myllama v5 适配

解压 v5 运行包到 `myllama/releases/myllama_v5`，或用 `runtime.myllama_v5_root` 指向现有解压目录。非默认 CUDA 路径由 `runtime.myllama_v5_cuda_lib_dir` 指定。应用版本沿用 0.4.0，实例记录通过 `myllama_v5` 标识所选推理后端。

在创建表单中选择 myllama v5 后，选用 Qwen3.5 MoE 文本模型。设备仍按首端 RPC、本机 CUDA0、末端 RPC 排列。现有 slot、上下文和分片权重表单同样适用。总上下文范围是 1024 至 33024，须按 `256 × slot 数` 对齐。推荐接口按 v5 的容量上限估算，所选模型和节点仍决定实际可用容量。

适配器优先加载三份冻结主控库，包括 v5 的 `libllama-server-impl.so`，并使用运行包的 F0 基线调度（稀疏 19 档候选、H4 全枚举、Fixed1024 参考后缀）、P6 / Q2 / W8、成本模型及 Tile C 配置。纯解码和混合批次的路由由 v5 自身决定。实例 profile 随上下文调整，逻辑 batch 上限为 32768，ubatch 按发布包固定为 4096。远端仍按 AscNet 的已有流程管理，启用 v5 的有界掩码优化需要 worker 声明相应 RPC 能力。

### MiniCPM5-15B-A2.5B

AscNet 将 `minicpm5_moe` 识别为文本模型。MiniCPM5 的扩展主控库（`build/`）、`service.profile`、`results/` M1 标定与源码已合并进 `myllama_v5` 主运行包，无需单独安装扩展；将 GGUF 放入独立模型目录后即可直接选择 myllama v5。旧配置项 `runtime.myllama_v5_minicpm_root` 仅作为兼容覆盖保留。

创建实例时可以选择单机或多机 RPC，填写总上下文、并行 slot 数、设备顺序和分片权重，并根据当前节点内存推荐参数。总上下文按 `256 × slot 数` 对齐。KV 缓存沿用 Q8_0，逻辑 batch 随上下文增大，最高为 131,072。128K 批量输入实验使用了 231,424 总上下文和 8 个 slot，每 slot 的 KV 容量为 28,928 token。

在远端 RPC、本机 CUDA0、远端 RPC 的三设备布局中，AscNet 根据所填参数和 `service.profile` 生成实例的滚动 profile。模型及布局匹配时可复用 `results/selected.cost` 和标定指纹，其他三设备配置使用固定分块的滚动执行。其他布局由 v5 原生路径执行。成本模型用于预测和调度，创建实例只要求相应的运行库及所选节点可用。
