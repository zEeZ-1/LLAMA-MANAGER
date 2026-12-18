import hashlib
import json
from types import SimpleNamespace

import pytest

from backend.app.runtime.myllama_v4 import BASE_COMMIT, MyLlamaV4Adapter
from backend.app.runtime.myllama_v5 import MINICPM_ARCH, MINICPM_LIBS, MyLlamaV5Adapter
from backend.app.schemas.instance import InstanceConfig
from backend.app.services.instance_advice import recommend

from .conftest import gguf, wait_for


def v4_placement():
    return {
        "mode": "rpc",
        "devices": [
            {"device_id": "edge-a:cuda:0", "worker_id": "a", "weight": 12},
            {"device_id": "local:cuda:0", "weight": 14},
            {"device_id": "edge-b:cuda:0", "worker_id": "b", "weight": 14},
        ],
    }


@pytest.mark.parametrize(
    ("parallel", "context_size"), [(1, 4096), (2, 4096), (3, 4608)]
)
@pytest.mark.parametrize("adapter_type", [MyLlamaV4Adapter, MyLlamaV5Adapter])
@pytest.mark.asyncio
async def test_myllama_launch_uses_frozen_defaults_and_matching_profile(
    tmp_path, monkeypatch, parallel, context_size, adapter_type
):
    root = tmp_path / "release"
    (root / "profiles").mkdir(parents=True)
    template = root / "profiles/default.profile"
    ubatch = 4096 if adapter_type is MyLlamaV5Adapter else 1024
    template.write_text(f"rolling-v1 {ubatch} 8 16640 16384\ncalibration\n")
    (root / "profiles/mmq-tile-c.conf").write_text("fixture-tile-policy\n")
    settings = SimpleNamespace(
        runtime=SimpleNamespace(
            myllama_v4_root=root,
            myllama_v4_cuda_lib_dir=tmp_path / "cuda",
            myllama_v5_root=root,
            myllama_v5_cuda_lib_dir=tmp_path / "cuda",
        ),
        storage=SimpleNamespace(logs=tmp_path / "logs"),
        instances=SimpleNamespace(host="127.0.0.1"),
        rpc=SimpleNamespace(protocol_version="10.0.0"),
    )
    spawned = {}

    async def spawn(instance_id, argv, env):
        spawned.update(argv=argv, env=env)
        return {"pid": 100}

    async def reap(instance_id):
        return 0

    adapter = adapter_type(settings, SimpleNamespace(spawn=spawn, reap=reap), None)
    monkeypatch.setattr(adapter, "availability", lambda: None)
    monkeypatch.setenv("MYLLAMA_ROLL_H", "8")
    monkeypatch.setenv("MYLLAMA_V4_REPLAY", "256,256")
    monkeypatch.setenv("LLAMA_ARG_CTX_SIZE", "8192")
    config = InstanceConfig(
        context_size=context_size,
        parallel=parallel,
        batch_size=256,
        ubatch_size=64,
        n_gpu_layers=2,
        placement=v4_placement(),
    )
    model = {"architecture": "qwen35moe", "path": "/models/model.gguf"}
    config = adapter.configure(config, model)
    instance = {
        "id": "example",
        "config": config.model_dump(),
        "runtime": {
            "internal_port": 18080,
            "placement": {
                "rpc_endpoints": ["192.0.2.10:50052", "192.0.2.11:50052"],
                "device_names": ["RPC0", "CUDA0", "RPC1"],
                "tensor_split": [12, 14, 14],
                "worker_versions": {
                    key: {"commit": BASE_COMMIT, "protocol": "10.0.0"}
                    for key in ("a", "b")
                },
            },
        },
    }
    assert await adapter.start(instance, model) == {"pid": 100}
    argv = spawned["argv"]
    assert argv[0] == str(root / "bin/llama-server")
    for flag, value in {
        "-np": str(parallel),
        "-c": str(context_size),
        "-b": str(context_size),
        "-ub": str(ubatch),
        "-ctk": "q8_0",
        "--rpc-prefill-window": "8",
    }.items():
        assert argv[argv.index(flag) + 1] == value
    env = spawned["env"]
    if adapter_type is MyLlamaV5Adapter:
        assert env["MYLLAMA_ROLL_H"] == "4"
        assert env["MYLLAMA_UNIFIED_P"] == "6"
        assert env["HQPC_TIMING_MODE"] == "observed"
        assert env["MYLLAMA_B2_MAXC"] == "4096"
        assert env["PHASE5_RULE"] == "hq 4096 256 0.75 0 0 0 0 grid=19 exact=0"
        assert env["MYLLAMA_B2_COST"] == str(root / "profiles/m1-robust.cost")
        assert env["PHASE3_TILE_POLICY"] == "fixture-tile-policy"
        assert env["LD_PRELOAD"].split(":")[0].endswith("/mmq-policy-c.so")
        assert env["MYLLAMA_RPC_MASK_STAGING_MIB"] == "4"
        larger = config.model_copy(update={"context_size": 32768, "parallel": 2})
        assert adapter.configure(larger, model).batch_size == 32768
    else:
        assert env["MYLLAMA_ROLL_H"] == "4"
        assert env["MYLLAMA_UNIFIED_P"] == "7"
    assert env["LD_LIBRARY_PATH"].split(":")[0] == str(root / "controller")
    assert "MYLLAMA_V4_REPLAY" not in env and "LLAMA_ARG_CTX_SIZE" not in env
    profile = adapter.profile_path(instance["id"])
    assert (
        profile.read_text()
        == f"rolling-v1 {ubatch} 8 {context_size} {context_size}\ncalibration\n"
    )
    await adapter.cleanup_exited(instance)
    assert not profile.exists()


def test_recommendation_counts_shared_memory_once_and_handles_shortfall():
    gib = 1024**3
    device = {
        "id": "local:cuda:0",
        "name": "Integrated GPU",
        "backend": "cuda",
        "memory_kind": "shared",
        "memory_free": None,
    }
    local = {
        "id": "local",
        "name": "Local",
        "status": "online",
        "devices": [device],
        "memory_info": {"available": 8 * gib},
    }
    model = {
        "architecture": "llama",
        "size_bytes": 2 * gib,
        "metadata": {
            "general.architecture": "llama",
            "llama.block_count": 32,
            "llama.embedding_length": 4096,
            "llama.attention.head_count": 32,
            "llama.attention.head_count_kv": 8,
            "llama.context_length": 8192,
        },
    }
    config = InstanceConfig(n_gpu_layers=99, parallel=2)
    advice = recommend("llama.cpp", config, model, {"local": local})
    assert len(advice["memory"]) == 1
    assert advice["config"]["parallel"] == 2
    assert advice["config"]["context_size"] % (256 * 2) == 0
    assert advice["memory"][0]["estimated_bytes"] <= advice["memory"][0]["budget_bytes"]
    local["memory_info"]["available"] = gib
    assert recommend("llama.cpp", config, model, {"local": local})["config"] is None
    local["telemetry_stale"] = True
    with pytest.raises(ValueError, match="已过期"):
        recommend("llama.cpp", config, model, {"local": local})


def test_backend_choices_and_qwen35moe_text_catalog(client, cfg):
    options = client.get("/api/v1/backends").json()
    assert options["default"] == "llama.cpp"
    assert {item["id"] for item in options["backends"]} == {
        "llama.cpp",
        "myllama_v4",
        "myllama_v5",
    }
    gguf(
        cfg.models.directories[0] / "qwen35moe" / "model.gguf",
        metadata={"general.architecture": "qwen35moe"},
    )
    model = wait_for(
        lambda: next(
            (
                model
                for model in client.get("/api/v1/models").json()["models"]
                if model["architecture"] == "qwen35moe"
            ),
            None,
        )
    )
    assert model["availability"] == "available"
    assert model["kind"] == "text"


@pytest.mark.asyncio
async def test_minicpm_v5_uses_flexible_configs_and_optional_calibration(
    cfg, tmp_path, monkeypatch
):
    cfg.runtime.myllama_v5_root = tmp_path / "release"
    cfg.runtime.myllama_v5_minicpm_root = tmp_path / "minicpm"
    spawned = {}

    async def spawn(instance_id, argv, env):
        spawned.update(argv=argv, env=env)
        return {"pid": 100}

    adapter = MyLlamaV5Adapter(cfg, SimpleNamespace(spawn=spawn), None)
    monkeypatch.setattr(adapter, "availability", lambda: None)
    monkeypatch.setattr(
        "backend.app.runtime.myllama_v5.psutil.net_if_addrs",
        lambda: {"eth0": [SimpleNamespace(address="192.0.2.13")]},
    )
    monkeypatch.setenv("MYLLAMA_RPC_MASK_STAGING_MIB", "9")
    monkeypatch.setenv("GGML_RPC_NO_SPLIT", "1")
    release = adapter.root
    root = cfg.runtime.myllama_v5_minicpm_root
    assert adapter.model_support()[MINICPM_ARCH]["reason"]
    paths = [
        *(root / "build" / name for name in MINICPM_LIBS),
        release / "bin/libggml-cuda.so.1",
        release / "profiles/mmq-tile-c.conf",
        root / "results/selected.cost",
        root / "results/selected.cost.p8",
        root / "results/selected.cost.m1long",
        *(release / "kernels" / name for name in adapter.kernels),
    ]
    for path in paths:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("fixture\n")
    (root / "service.profile").write_text("rolling-v1 4096 8 8192 8192\nfixture\n")
    path = tmp_path / "model.gguf"
    gguf(path, metadata={"general.architecture": MINICPM_ARCH})
    model = {"architecture": MINICPM_ARCH, "path": str(path)}
    stat = path.stat()
    ranks = ["192.0.2.12", "192.0.2.13", "192.0.2.11"]
    (root / "results/validated-m1.json").write_text(
        json.dumps(
            {
                "model_size": stat.st_size,
                "model_inode": stat.st_ino,
                "model_device": stat.st_dev,
                "model_mtime": stat.st_mtime_ns,
                "ranks": ranks,
                "split": "1,1,1",
                "ctx": 8192,
                "reserve": 4096,
                "P": 6,
                "Q": 2,
                "kv": "q8_0",
                "files": {
                    path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                    for path in paths
                },
            }
        )
    )
    assert adapter.model_support()[MINICPM_ARCH]["reason"] is None
    request = InstanceConfig(
        context_size=8192, n_gpu_layers=999, placement=v4_placement()
    )
    assert adapter.configure(request, model).placement == request.placement
    for device in request.placement.devices:
        device.weight = 1
    config = adapter.configure(request, model)
    assert config.batch_size == 8192
    runtime_placement = {
        "rpc_endpoints": ["192.0.2.12:50052", "192.0.2.11:50052"],
        "device_names": ["RPC0", "CUDA0", "RPC1"],
        "tensor_split": [1, 1, 1],
        "worker_versions": {
            key: {"commit": BASE_COMMIT, "protocol": cfg.rpc.protocol_version}
            for key in ("a", "b")
        },
    }
    instance = {
        "id": "minicpm",
        "config": config.model_dump(),
        "runtime": {"internal_port": 18042, "placement": runtime_placement},
    }
    assert await adapter.start(instance, model) == {"pid": 100}
    assert spawned["argv"][spawned["argv"].index("--rpc") + 1] == (
        "192.0.2.12:50052,192.0.2.11:50052"
    )
    env = spawned["env"]
    assert env["LD_LIBRARY_PATH"].split(":")[0] == str(root / "build")
    profile = adapter.profile_path("minicpm")
    assert env["MYLLAMA_ROLL_PROFILE"] == str(profile)
    assert env["MYLLAMA_B2_COST"] == str(root / "results/selected.cost")
    assert env["MYLLAMA_RPC_MASK_STAGING_MIB"] == "4"
    assert "GGML_RPC_NO_SPLIT" not in env
    assert profile.read_text().splitlines()[0] == "rolling-v1 4096 8 8192 8192"

    long_config = config.model_copy(update={"context_size": 231424, "parallel": 8})
    config128 = adapter.configure(long_config, model)
    assert config128.batch_size == 131072
    await adapter.start({**instance, "config": config128.model_dump()}, model)
    assert profile.read_text().splitlines()[0] == "rolling-v1 4096 8 231424 131072"
    assert "--no-kv-unified" in spawned["argv"]
    for flag, value in {"-c": "231424", "-np": "8", "-b": "131072"}.items():
        assert spawned["argv"][spawned["argv"].index(flag) + 1] == value

    (root / "results/selected.cost").write_text("modified")
    flexible = adapter.configure(
        request.model_copy(update={"context_size": 49152, "parallel": 3}), model
    )
    runtime_placement["rpc_endpoints"].reverse()
    runtime_placement["tensor_split"] = [1, 2, 3]
    await adapter.start({**instance, "config": flexible.model_dump()}, model)
    assert profile.read_text().splitlines()[0] == "rolling-v1 4096 8 49152 49152"
    assert "MYLLAMA_B2_COST" not in spawned["env"]
    assert spawned["env"]["PHASE5_RULE"].startswith("fixed ")
    assert "--rpc-prefill-window" in spawned["argv"]

    local = adapter.configure(InstanceConfig(context_size=32768, parallel=2), model)
    assert local.n_gpu_layers == 0
    await adapter.start(
        {**instance, "config": local.model_dump(), "runtime": {"internal_port": 18042}},
        model,
    )
    assert "MYLLAMA_ROLL_PROFILE" not in spawned["env"]
    assert "--rpc" not in spawned["argv"]
    assert "--rpc-prefill-window" not in spawned["argv"]


def test_minicpm_is_recognized_as_text(client, cfg):
    gguf(
        cfg.models.directories[0] / "minicpm" / "model.gguf",
        metadata={"general.architecture": MINICPM_ARCH},
    )
    model = wait_for(
        lambda: next(
            (
                model
                for model in client.get("/api/v1/models").json()["models"]
                if model["architecture"] == MINICPM_ARCH
            ),
            None,
        )
    )
    assert model["availability"] == "available"
    assert model["kind"] == "text"
    v5 = next(
        backend
        for backend in client.get("/api/v1/backends").json()["backends"]
        if backend["id"] == "myllama_v5"
    )
    assert "myllama_v5_minicpm_root" in v5["model_support"][MINICPM_ARCH]["reason"]
