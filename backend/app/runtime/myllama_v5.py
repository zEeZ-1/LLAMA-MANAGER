import asyncio
import hashlib
import json
import os
from pathlib import Path

import psutil

from .myllama_v4 import (
    CONTEXT_STEP,
    KERNELS,
    MIN_CONTEXT,
    UBATCH,
    WINDOW,
    MyLlamaV4Adapter,
)

V5_MAX_CONTEXT = 33024
MINICPM_ARCH = "minicpm5_moe"
MINICPM_MAX_CONTEXT = 1048576
MINICPM_MAX_BATCH = 131072
MINICPM_LIBS = (
    "libllama.so.1",
    "libggml-base.so.1",
    "libllama-server-impl.so",
)
MINICPM_PROFILE = "service.profile"
MINICPM_COST = "results/selected.cost"
V5_UBATCH = 4096


class MyLlamaV5Adapter(MyLlamaV4Adapter):
    label = "myllama v5"
    text_architectures = MyLlamaV4Adapter.text_architectures | {MINICPM_ARCH}
    max_context = V5_MAX_CONTEXT
    max_batch = 32768
    lookahead = 4
    slots = 6
    ubatch = V5_UBATCH
    kernels = ("mmq-policy-c.so", *KERNELS)
    required_files = (
        *MyLlamaV4Adapter.required_files,
        "controller/libllama-server-impl.so",
        "profiles/m1-robust.cost",
        "profiles/m1-robust.cost.p8",
        "profiles/mmq-tile-c.conf",
    )

    @property
    def root(self):
        return self.settings.runtime.myllama_v5_root

    @property
    def minicpm_root(self):
        # The MiniCPM5 extension is merged into myllama_v5; the legacy
        # override remains accepted for existing deployments.
        override = getattr(self.settings.runtime, "myllama_v5_minicpm_root", None)
        return override or self.root

    @property
    def cuda_lib_dir(self):
        return self.settings.runtime.myllama_v5_cuda_lib_dir

    def profile_path(self, instance_id):
        return self.settings.storage.logs / f"{instance_id}.v5.profile"

    def launch_environment(self, profile, *, environ=None):
        env = super().launch_environment(profile, environ=environ)
        prefixes = (
            "MYLLAMA_B2_",
            "MYLLAMA_PREFILL_",
            "HQPC_",
            "PHASE3_",
            "PHASE4_",
            "PHASE5_",
            "DQ_",
            "P7_",
        )
        env = {key: value for key, value in env.items() if not key.startswith(prefixes)}
        env.update(
            MYLLAMA_B2_COST=str(self.root / "profiles/m1-robust.cost"),
            MYLLAMA_B2_MAXC="4096",
            HQPC_TIMING_MODE="observed",
            PHASE5_RULE="hq 4096 256 0.75 0 0 0 0 grid=19 exact=0",
            DQ_MODE="fixed",
            PHASE4_RECLAIM="stock",
            PHASE3_TILE_POLICY=(self.root / "profiles/mmq-tile-c.conf")
            .read_text()
            .rstrip("\n"),
            MYLLAMA_RPC_MASK_STAGING_MIB="4",
        )
        return env

    def minicpm_availability(self):
        root = self.minicpm_root
        if root is None or not all((root / "build" / name).is_file() for name in MINICPM_LIBS):
            return "MiniCPM5 扩展运行库缺失（请使用包含 MiniCPM5 扩展的 myllama v5 运行包）"
        if not (root / MINICPM_PROFILE).is_file():
            return "MiniCPM5 扩展滚动配置缺失"
        return None

    def model_support(self):
        return {
            MINICPM_ARCH: {
                "max_context": MINICPM_MAX_CONTEXT,
                "reason": self.minicpm_availability(),
            }
        }

    def configure(self, config, model):
        if model.get("architecture") != MINICPM_ARCH:
            return super().configure(config, model)
        if reason := self.minicpm_availability():
            raise ValueError(reason)
        if config.modality != "text":
            raise ValueError("MiniCPM5 v5 支持文本推理")
        if not MIN_CONTEXT <= config.context_size <= MINICPM_MAX_CONTEXT:
            raise ValueError(
                f"MiniCPM5 v5 总上下文须为 {MIN_CONTEXT} 至 {MINICPM_MAX_CONTEXT}"
            )
        if config.context_size % (CONTEXT_STEP * config.parallel):
            raise ValueError("MiniCPM5 v5 总上下文须为 256 × 并行 slot 数的倍数")
        batch_size = min(MINICPM_MAX_BATCH, config.context_size)
        configured = self.runtime_defaults(config, batch_size)
        if config.placement.mode == "local":
            configured.n_gpu_layers = config.n_gpu_layers
        return configured

    @staticmethod
    def rolling_placement(placement):
        # This release's rolling profile has three device timing rows.
        return placement.get("device_names") == ["RPC0", "CUDA0", "RPC1"]

    def minicpm_cost(self, root, model, placement):
        """Use M1 only when its layout and fingerprints still match."""
        cost = root / MINICPM_COST
        try:
            manifest = json.loads((root / "results/validated-m1.json").read_text())
            first, controller, last = manifest["ranks"]
            hosts = [
                endpoint.rsplit(":", 1)[0] for endpoint in placement["rpc_endpoints"]
            ]
            if hosts != [first, last] or len(set(placement["tensor_split"])) != 1:
                return None
            if not any(
                address.address == controller
                for addresses in psutil.net_if_addrs().values()
                for address in addresses
            ):
                return None
            stat = Path(model["path"]).stat()
            if any(
                manifest.get(key) != value
                for key, value in {
                    "model_size": stat.st_size,
                    "model_inode": stat.st_ino,
                    "model_device": stat.st_dev,
                    "model_mtime": stat.st_mtime_ns,
                }.items()
            ):
                return None
            paths = (
                *(root / "build" / name for name in MINICPM_LIBS),
                self.root / "bin/libggml-cuda.so.1",
                self.root / "profiles/mmq-tile-c.conf",
                cost,
                cost.with_suffix(".cost.p8"),
                Path(str(cost) + ".m1long"),
                *(self.root / "kernels" / name for name in self.kernels),
            )
            for path in paths:
                with path.open("rb") as source:
                    if (
                        hashlib.file_digest(source, "sha256").hexdigest()
                        != manifest["files"][path.name]
                    ):
                        return None
        except (OSError, ValueError, TypeError, KeyError):
            return None
        return cost

    def minicpm_environment(self, instance, model, profile):
        root = self.minicpm_root
        placement = instance["runtime"].get("placement") or {}
        config = instance["config"]
        prefixes = ("PHASE", "MYLLAMA_", "GGML_", "MOE_MMQ_", "HQPC_")
        env = self.launch_environment(
            profile,
            environ={
                key: value
                for key, value in os.environ.items()
                if not key.startswith(prefixes)
            },
        )
        env["LD_LIBRARY_PATH"] = os.pathsep.join(
            map(str, (root / "build", self.root / "bin", self.cuda_lib_dir))
        )
        env.pop("MYLLAMA_B2_COST")
        if self.rolling_placement(placement):
            try:
                template = (root / MINICPM_PROFILE).read_text()
                header, _, calibration = template.partition("\n")
            except OSError:
                header, calibration = "", ""
            if (
                header.split()[:3] == ["rolling-v1", str(self.ubatch), str(WINDOW)]
                and calibration
            ):
                profile.parent.mkdir(parents=True, exist_ok=True)
                profile.write_text(
                    f"rolling-v1 {self.ubatch} {WINDOW} {config['context_size']} {config['batch_size']}\n"
                    + calibration
                )
                if cost := self.minicpm_cost(root, model, placement):
                    env["MYLLAMA_B2_COST"] = str(cost)
                else:
                    env["PHASE5_RULE"] = "fixed 1024 256 0.75 0 0 0 0"
                return env
        env.pop("MYLLAMA_ROLL_PROFILE")
        env.pop("MYLLAMA_UNIFIED_MODE")
        return env

    def command(self, instance, model):
        if model.get("architecture") != MINICPM_ARCH:
            return super().command(instance, model)
        placement = instance["runtime"].get("placement") or {}
        cmd = (
            super().command(instance, model)
            if self.rolling_placement(placement)
            else self.tuned_command(instance, model)
        )
        return cmd + ["--no-kv-unified", "-lv", "4"]

    async def start(self, instance, model):
        if model.get("architecture") != MINICPM_ARCH:
            return await super().start(instance, model)
        if reason := self.availability() or self.minicpm_availability():
            raise ValueError(reason)
        profile = self.profile_path(instance["id"])
        try:
            env = await asyncio.to_thread(
                self.minicpm_environment, instance, model, profile
            )
            return await self.supervisor.spawn(
                instance["id"], self.command(instance, model), env=env
            )
        except BaseException:
            profile.unlink(missing_ok=True)
            raise
