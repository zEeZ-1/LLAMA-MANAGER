from types import SimpleNamespace

import pytest

from backend.app.runtime.myllama_v4 import BASE_COMMIT, MyLlamaV4Adapter
from backend.app.runtime.myllama_v5 import MyLlamaV5Adapter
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
    template.write_text("rolling-v1 1024 8 16640 16384\ncalibration\n")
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
        "-ub": "1024",
        "-ctk": "q8_0",
        "--rpc-prefill-window": "8",
    }.items():
        assert argv[argv.index(flag) + 1] == value
    env = spawned["env"]
    if adapter_type is MyLlamaV5Adapter:
        assert env["MYLLAMA_ROLL_H"] == "16"
        assert env["MYLLAMA_UNIFIED_P"] == "6"
        assert env["HQPC_TIMING_MODE"] == "observed"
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
        == f"rolling-v1 1024 8 {context_size} {context_size}\ncalibration\n"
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
