from .myllama_v4 import KERNELS, MyLlamaV4Adapter

V5_MAX_CONTEXT = 33024


class MyLlamaV5Adapter(MyLlamaV4Adapter):
    label = "myllama v5"
    max_context = V5_MAX_CONTEXT
    max_batch = 32768
    lookahead = 16
    slots = 6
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
    def cuda_lib_dir(self):
        return self.settings.runtime.myllama_v5_cuda_lib_dir

    def profile_path(self, instance_id):
        return self.settings.storage.logs / f"{instance_id}.v5.profile"

    def launch_environment(self, profile):
        env = super().launch_environment(profile)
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
            MYLLAMA_B2_MAXC="1024",
            HQPC_TIMING_MODE="observed",
            PHASE5_RULE="hq 1024 256 0.75 0 0 0 0",
            DQ_MODE="fixed",
            PHASE4_RECLAIM="stock",
            PHASE3_TILE_POLICY=(self.root / "profiles/mmq-tile-c.conf")
            .read_text()
            .rstrip("\n"),
            MYLLAMA_RPC_MASK_STAGING_MIB="4",
        )
        return env
