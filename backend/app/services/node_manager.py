import asyncio
import subprocess
import time
from pathlib import Path

import psutil

from ..core.errors import ManagerError
from ..nodes.telemetry import now, parse_inventory, public_snapshot, snapshot

INVENTORY_SCRIPT = Path(__file__).resolve().parents[1] / "remote/inventory.sh"


class LocalNodeProvider:
    id = "local"

    def __init__(self):
        self.created_at = now()
        self.cached = None
        self.expires = 0
        self.lock = asyncio.Lock()
        self.cache_clear_lock = asyncio.Lock()

    def _sample(self):
        try:
            result = subprocess.run(
                ["sh", str(INVENTORY_SCRIPT)],
                capture_output=True,
                text=True,
                timeout=5,
                check=True,
            )
        except (OSError, subprocess.SubprocessError):
            data = dict(self.cached) if self.cached else snapshot({}, "local")
            data["last_error"] = {
                "code": "inventory_failed",
                "message": "本机采样失败，显示最近数据；请刷新后核对",
            }
            data["_sample_monotonic"] = 0
            return data
        data = snapshot(parse_inventory(result.stdout), "local", self.cached)
        data["manager_memory_bytes"] = psutil.Process().memory_info().rss
        data["created_at"] = self.created_at
        return data

    @staticmethod
    def _clear_system_cache():
        before = psutil.virtual_memory().available
        try:
            subprocess.run(
                ["/usr/bin/sync"], check=True, capture_output=True, timeout=30
            )
            subprocess.run(
                [
                    "/usr/bin/sudo",
                    "-n",
                    "/usr/sbin/sysctl",
                    "-q",
                    "-w",
                    "vm.drop_caches=3",
                ],
                check=True,
                capture_output=True,
                text=True,
                timeout=10,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            detail = getattr(exc, "stderr", None) or str(exc)
            if isinstance(detail, bytes):
                detail = detail.decode(errors="replace")
            raise ManagerError(
                "cache_clear_failed", f"清除本机系统缓存失败：{detail.strip()[:300]}"
            ) from exc
        return {
            "available_before_bytes": before,
            "available_after_bytes": psutil.virtual_memory().available,
        }

    async def clear_system_cache(self):
        if self.cache_clear_lock.locked():
            raise ManagerError("cache_clear_in_progress", "正在清除本机系统缓存")
        async with self.cache_clear_lock:
            result = await asyncio.to_thread(self._clear_system_cache)
            async with self.lock:
                self.expires = 0
            return result

    async def get(self):
        async with self.lock:
            if time.monotonic() >= self.expires:
                self.cached = await asyncio.to_thread(self._sample)
                self.expires = time.monotonic() + 5
        return public_snapshot(self.cached)
