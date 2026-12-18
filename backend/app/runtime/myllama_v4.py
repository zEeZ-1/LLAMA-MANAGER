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
    label = "myllama v4"
    text_architectures = frozenset({"qwen35moe"})
    max_context = MAX_CONTEXT
    max_batch = BATCH
    lookahead = 4
    slots = 7
    ubatch = UBATCH
    kernels = KERNELS
    required_files = (
        "controller/libllama.so.1",
        "controller/libggml-base.so.1",
        "bin/libggml-cuda.so.1",
        "profiles/default.profile",
    )

    @property
    def root(self):
        return self.settings.runtime.myllama_v4_root

    @property
    def cuda_lib_dir(self):
        return self.settings.runtime.myllama_v4_cuda_lib_dir

    @property
    def binary(self):
        return self.root / "bin/llama-server"

    def availability(self):
        if platform.system() != "Linux" or platform.machine() != "aarch64":
            return f"{self.label} 运行包需要 Linux aarch64 Jetson Orin"
        files = [
            self.binary,
            *(self.root / name for name in self.required_files),
            *(self.root / "kernels" / name for name in self.kernels),
        ]
        if not all(file.is_file() for file in files) or not os.access(
            self.binary, os.X_OK
        ):
            return f"{self.label} 运行包缺失，请解压到配置的运行时目录"
        if not self.cuda_lib_dir.is_dir():
            return f"{self.label} 需要 CUDA 13.2 运行库"
        if self.settings.rpc.expected_commit != BASE_COMMIT:
            return f"{self.label} 需要同一上游基线的 RPC worker"
        return None

    def validate_config_placement(self, config, model):
        devices = config.placement.devices
        if (
            model.get("architecture") not in self.text_architectures
            or config.modality != "text"
        ):
            raise ValueError(f"{self.label} 不支持所选模型或输入类型")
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
                f"{self.label} 需要按「远端 RPC、本机 CUDA、远端 RPC」顺序选择三个设备"
            )

    def configure(self, config, model):
        self.validate_config_placement(config, model)
        if not MIN_CONTEXT <= config.context_size <= self.max_context:
            raise ValueError(
                f"{self.label} 总上下文须为 {MIN_CONTEXT} 至 {self.max_context}"
            )
        # llama.cpp pads each slot to 256 tokens. Keep the configured total
        # equal to the effective context checked by the rolling profile.
        if config.context_size % (CONTEXT_STEP * config.parallel):
            raise ValueError(f"{self.label} 总上下文须为 256 × 并行 slot 数的倍数")
        return self.runtime_defaults(config, min(self.max_batch, config.context_size))

    def runtime_defaults(self, config, batch_size):
        return config.model_copy(
            update={
                "batch_size": batch_size,
                "ubatch_size": self.ubatch,
                "threads": 4,
                "n_gpu_layers": 999,
                "cache_type_k": "q8_0",
                "cache_type_v": "q8_0",
                "extra_options": {"flash_attn": True},
            }
        )

    def command(self, instance, model):
        first = instance["runtime"]["placement"]["rpc_endpoints"][0]
        return self.tuned_command(instance, model) + [
            "--override-tensor",
            f"^token_embd[.]weight$=RPC0[{first}]",
        ]

    def tuned_command(self, instance, model):
        cmd = super().command(instance, model) + [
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
        ]
        if instance["runtime"].get("placement"):
            cmd += [
                "--rpc-prefill-schedule",
                "pipeline",
                "--rpc-prefill-window",
                str(WINDOW),
            ]
        return cmd

    def profile_path(self, instance_id):
        return self.settings.storage.logs / f"{instance_id}.v4.profile"

    def launch_environment(self, profile, *, environ=None):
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
            for key, value in (os.environ if environ is None else environ).items()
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
                        self.cuda_lib_dir,
                    ),
                )
            ),
            LD_PRELOAD=":".join(
                str(self.root / "kernels" / name) for name in self.kernels
            ),
            MYLLAMA_ROLL_PROFILE=str(profile),
            MYLLAMA_ROLL_H=str(self.lookahead),
            MYLLAMA_ROLL_Q="2",
            MYLLAMA_UNIFIED_MODE="rolling",
            MYLLAMA_UNIFIED_P=str(self.slots),
            GGML_RPC_BUFFER_MAX_MIB="512",
            MOE_MMQ_IQ3_GATE_J="32",
        )
        return env

    def validate_runtime_placement(self, placement):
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
                f"{self.label} 需要两台单 GPU RPC worker 及控制机 CUDA0，且 RPC 版本须匹配"
            )

    async def start(self, instance, model):
        if reason := self.availability():
            raise ValueError(reason)
        self.validate_runtime_placement(instance["runtime"]["placement"])
        cfg = instance["config"]
        template = (self.root / "profiles/default.profile").read_text()
        header, separator, calibration = template.partition("\n")
        if (
            header.split()
            != ["rolling-v1", str(self.ubatch), str(WINDOW), str(MAX_CONTEXT), str(BATCH)]
            or not separator
        ):
            raise ValueError(f"{self.label} 默认 profile 与发布配置不匹配")
        profile = self.profile_path(instance["id"])
        profile.parent.mkdir(parents=True, exist_ok=True)
        try:
            profile.write_text(
                f"rolling-v1 {self.ubatch} {WINDOW} {cfg['context_size']} {cfg['batch_size']}\n{calibration}"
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
