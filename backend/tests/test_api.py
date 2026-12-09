def test_node_health_refresh_and_errors(client):
    node = client.get("/api/v1/nodes").json()["nodes"][0]
    assert node["id"] == "local" and node["memory_info"]["total"] > 0
    assert client.get("/api/v1/nodes/unknown").status_code == 404
    assert client.get("/api/v1/health").json()["runtime_available"]
    assert client.post("/api/v1/models/refresh").status_code == 202
    assert client.get("/api/v1/not-a-route").status_code == 404


def test_request_size_and_origin_boundaries(client):
    assert client.post("/api/v1/instances", content=b"x" * 5000).status_code == 413

    def chunks():
        yield b"x" * 3000
        yield b"x" * 3000

    assert client.post("/api/v1/instances", content=chunks()).status_code == 413
    assert (
        client.post(
            "/api/v1/models/refresh", headers={"Origin": "https://untrusted.example"}
        ).status_code
        == 403
    )
    assert (
        client.get("/api/v1/health", headers={"Host": "untrusted.example"}).status_code
        == 400
    )


def test_local_cache_clear_reports_memory_and_uses_fixed_commands(client, monkeypatch):
    import subprocess
    from types import SimpleNamespace

    from backend.app.services import node_manager

    calls = []
    available = iter([1024, 2048])
    real_run = subprocess.run

    def run(args, **kwargs):
        if args[0] not in ("/usr/bin/sync", "/usr/bin/sudo"):
            return real_run(args, **kwargs)
        calls.append(args)
        return subprocess.CompletedProcess(args, 0)

    monkeypatch.setattr(node_manager.subprocess, "run", run)
    monkeypatch.setattr(
        node_manager.psutil,
        "virtual_memory",
        lambda: SimpleNamespace(available=next(available)),
    )
    url = "/api/v1/nodes/local/cache/clear"
    assert (
        client.post(url, headers={"Origin": "https://untrusted.example"}).status_code
        == 403
    )
    assert calls == []

    response = client.post(url)
    assert response.status_code == 200
    assert response.json() == {
        "available_before_bytes": 1024,
        "available_after_bytes": 2048,
    }
    assert calls == [
        ["/usr/bin/sync"],
        ["/usr/bin/sudo", "-n", "/usr/sbin/sysctl", "-q", "-w", "vm.drop_caches=3"],
    ]
    assert client.app.state.providers["local"].expires == 0


def test_remote_cache_clear_requires_connected_node_and_refreshes_memory(
    client, monkeypatch
):
    from unittest.mock import AsyncMock

    from backend.app.core.errors import ManagerError
    from backend.app.remote.scripts import CLEAR_SYSTEM_CACHE

    created = client.post(
        "/api/v1/nodes",
        json={"name": "Remote", "address": "192.168.50.220", "username": "qa"},
    )
    assert created.status_code == 201
    identifier = created.json()["id"]
    remote = client.app.state.remote
    node = remote.node(identifier)
    script = AsyncMock(
        return_value="available_before_bytes\t1024\navailable_after_bytes\t4096\n"
    )
    collect = AsyncMock()
    monkeypatch.setattr(remote.ssh, "script", script)
    monkeypatch.setattr(remote, "collect", collect)

    url = f"/api/v1/nodes/{identifier}/cache/clear"
    assert client.post(url).json()["detail"]["code"] == "node_offline"
    script.assert_not_awaited()

    node["connection_state"] = "online"
    response = client.post(url)
    assert response.status_code == 200
    assert response.json() == {
        "available_before_bytes": 1024,
        "available_after_bytes": 4096,
    }
    script.assert_awaited_once_with(node, CLEAR_SYSTEM_CACHE, timeout=40)
    collect.assert_awaited_once_with(node, full=False)

    script.side_effect = ManagerError(
        "remote_command_failed", "sudo: a password is required"
    )
    response = client.post(url)
    assert response.status_code == 409
    assert response.json()["detail"]["code"] == "cache_clear_failed"
    assert collect.await_count == 1
