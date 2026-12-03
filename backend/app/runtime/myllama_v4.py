import os
import platform

from .llama_cpp import LlamaCppAdapter

MAX_CONTEXT = 16640
MIN_CONTEXT = 1024
CONTEXT_STEP = 256
BATCH = 16384
UBATCH = 1024
WINDOW = 8
KERNELS = ("moe-mmq-tiles.so", "overlay-hybrid.so", "l2-hint.so", "mmq-fused.so")
BASE_COMMIT = "9214bdb554544c35e4a9e2c2e8b75d8cfee330ab"


class MyLlamaV4Adapter(LlamaCppAdapter):
    @property
    def root(self):
        return self.settings.runtime.myllama_v4_root

    @property
    def binary(self):
        return self.root / "bin/llama-server"

    def availability(self):
        if platform.system() != "Linux" or platform.machine() != "aarch64":
            return "myllama v4 运行包需要 Linux aarch64 Jetson Orin"
        files = [
            self.binary,
            self.root / "controller/libllama.so.1",
            self.root / "controller/libggml-base.so.1",
            self.root / "bin/libggml-cuda.so.1",
            self.root / "profiles/default.profile",
            *(self.root / "kernels" / name for name in KERNELS),
        ]
        if not all(file.is_file() for file in files) or not os.access(
            self.binary, os.X_OK
        ):
            return "myllama v4 运行包缺失，请解压到配置的运行时目录"
        if not self.settings.runtime.myllama_v4_cuda_lib_dir.is_dir():
            return "myllama v4 需要 CUDA 13.2 运行库"
        if self.settings.rpc.expected_commit != BASE_COMMIT:
            return "myllama v4 需要同一上游基线的 RPC worker"
        return None

    def configure(self, config, model):
        devices = config.placement.devices
        if model.get("architecture") != "qwen35moe" or config.modality != "text":
            raise ValueError("myllama v4 发布配置支持 Qwen3.5 MoE 文本推理")
        if (
            config.placement.mode != "rpc"
            or len(devices) != 3
            or not devices[0].worker_id
            or devices[1].worker_id
            or devices[1].device_id != "local:cuda:0"
            or not devices[2].worker_id
            or devices[0].worker_id == devices[2].worker_id
        ):
            raise ValueError(
                "myllama v4 需要按「远端 RPC、本机 CUDA、远端 RPC」顺序选择三个设备"
            )
        if not MIN_CONTEXT <= config.context_size <= MAX_CONTEXT:
            raise ValueError("myllama v4 总上下文须为 1024 至 16640")
        # llama.cpp pads each slot to 256 tokens. Keep the configured total
        # equal to the effective context checked by the rolling profile.
        if config.context_size % (CONTEXT_STEP * config.parallel):
            raise ValueError("myllama v4 总上下文须为 256 × 并行 slot 数的倍数")
        return config.model_copy(
            update={
                "batch_size": min(BATCH, config.context_size),
                "ubatch_size": UBATCH,
                "threads": 4,
                "n_gpu_layers": 999,
                "cache_type_k": "q8_0",
                "cache_type_v": "q8_0",
                "extra_options": {"flash_attn": True},
            }
        )

    def command(self, instance, model):
        first = instance["runtime"]["placement"]["rpc_endpoints"][0]
        return super().command(instance, model) + [
            "--rpc-prefill-schedule",
            "pipeline",
            "--rpc-prefill-window",
            str(WINDOW),
            "--spec-type",
            "none",
            "--load-mode",
            "mmap",
            "--no-host",
            "--no-repack",
            "--cache-ram",
            "0",
            "--ctx-checkpoints",
            "0",
            "--no-context-shift",
            "--no-mmproj",
            "--override-tensor",
            f"^token_embd[.]weight$=RPC0[{first}]",
        ]

    def profile_path(self, instance_id):
        return self.settings.storage.logs / f"{instance_id}.v4.profile"

    def launch_environment(self, profile):
        prefixes = (
            "LLAMA_ARG_",
            "MYLLAMA_ROLL_",
            "MYLLAMA_V4_",
            "MYLLAMA_UNIFIED_",
            "GGML_PIPELINE_",
            "MOE_MMQ_",
            "MYLLAMA_GDN_",
        )
        env = {
            key: value
            for key, value in os.environ.items()
            if not key.startswith(prefixes)
        }
        env.pop("MYLLAMA_PREFILL_GENERAL", None)
        env.update(
            LD_LIBRARY_PATH=os.pathsep.join(
                map(
                    str,
                    (
                        self.root / "controller",
                        self.root / "bin",
                        self.settings.runtime.myllama_v4_cuda_lib_dir,
                    ),
                )
            ),
            LD_PRELOAD=":".join(str(self.root / "kernels" / name) for name in KERNELS),
            MYLLAMA_ROLL_PROFILE=str(profile),
            MYLLAMA_ROLL_H="4",
            MYLLAMA_ROLL_Q="2",
            MYLLAMA_UNIFIED_MODE="rolling",
            MYLLAMA_UNIFIED_P="7",
            GGML_RPC_BUFFER_MAX_MIB="512",
            MOE_MMQ_IQ3_GATE_J="32",
        )
        return env

    async def start(self, instance, model):
        if reason := self.availability():
            raise ValueError(reason)
        placement = instance["runtime"]["placement"]
        if (
            len(placement["rpc_endpoints"]) != 2
            or len(
                {endpoint.rsplit(":", 1)[0] for endpoint in placement["rpc_endpoints"]}
            )
            != 2
            or placement["device_names"] != ["RPC0", "CUDA0", "RPC1"]
            or any(
                version["commit"] != BASE_COMMIT
                or version["protocol"] != self.settings.rpc.protocol_version
                for version in placement["worker_versions"].values()
            )
        ):
            raise ValueError(
                "myllama v4 需要两台单 GPU RPC worker 及控制机 CUDA0，且 RPC 版本须匹配"
            )
        cfg = instance["config"]
        template = (self.root / "profiles/default.profile").read_text()
        header, separator, calibration = template.partition("\n")
        if (
            header.split()
            != ["rolling-v1", str(UBATCH), str(WINDOW), str(MAX_CONTEXT), str(BATCH)]
            or not separator
        ):
            raise ValueError("myllama v4 默认 profile 与发布配置不匹配")
        profile = self.profile_path(instance["id"])
        profile.parent.mkdir(parents=True, exist_ok=True)
        try:
            profile.write_text(
                f"rolling-v1 {UBATCH} {WINDOW} {cfg['context_size']} {cfg['batch_size']}\n{calibration}"
            )
            return await self.supervisor.spawn(
                instance["id"],
                self.command(instance, model),
                env=self.launch_environment(profile),
            )
        except BaseException:
            profile.unlink(missing_ok=True)
            raise

    async def stop(self, instance):
        await super().stop(instance)
        self.profile_path(instance["id"]).unlink(missing_ok=True)

    async def cleanup_exited(self, instance):
        result = await super().cleanup_exited(instance)
        self.profile_path(instance["id"]).unlink(missing_ok=True)
        return result
