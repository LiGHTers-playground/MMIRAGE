import os
import socket
import subprocess
import sys
import types
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import pytest

_SRC = Path(__file__).resolve().parents[2] / "src"
_PKG = types.ModuleType("mmirage")
_PKG.__path__ = [str(_SRC / "mmirage")]
sys.modules.setdefault("mmirage", _PKG)

_CONFIG_MODULE = types.ModuleType("mmirage.core.process.processors.image_gen.config")


@dataclass
class SGLangBackendConfig:
    api_key: Optional[str] = None
    timeout_seconds: int = 900
    model_path: str = "Qwen/Qwen-Image"
    request_model: Optional[str] = None
    port: Optional[int] = None
    num_gpus: int = 1
    gpu_ids: Optional[List[int]] = None
    dtype: Optional[str] = None
    startup_timeout_seconds: int = 900
    extra_server_args: List[str] = field(default_factory=list)
    max_concurrent_requests: int = 1


_CONFIG_MODULE.SGLangBackendConfig = SGLangBackendConfig
sys.modules.setdefault(
    "mmirage.core.process.processors.image_gen.config",
    _CONFIG_MODULE,
)

from mmirage.core.process.processors.image_gen import sglang_server  # noqa: E402


def _bind_localhost(port: int) -> socket.socket:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", port))
    sock.listen(1)
    return sock


class StubProcess:
    pid = 12345
    stdout = None

    def poll(self):
        return None


def test_launch_sets_gpu_visibility(monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    captured = {}
    monkeypatch.setattr(sglang_server.shutil, "which", lambda _: "sglang")
    monkeypatch.setattr(
        sglang_server, "_require_sglang_diffusion_installation", lambda: None
    )

    def popen(cmd, **kwargs):
        captured.update(cmd=cmd, **kwargs)
        return StubProcess()

    monkeypatch.setattr(sglang_server.subprocess, "Popen", popen)
    sglang_server.launch_sglang_server(SGLangBackendConfig(gpu_ids=[2, 3]), 30010)
    assert captured["env"]["CUDA_VISIBLE_DEVICES"] == "2,3"
    cmd = captured["cmd"]
    assert cmd[cmd.index("--num-gpus") + 1] == "2"


def test_next_available_port_skips_occupied_default_port():
    occupied = _bind_localhost(sglang_server.DEFAULT_SGLANG_PORT)
    try:
        config = SGLangBackendConfig(model_path="Qwen/Qwen-Image")
        port = sglang_server._next_available_port(config, set())
    finally:
        occupied.close()

    assert port == sglang_server.DEFAULT_SGLANG_PORT + 1


ENV_VAR = "MMIRAGE_SERVICE_IMAGES_BASE_URL"


def test_service_publishes_its_url_and_leaves_the_config_alone(monkeypatch):
    launched_ports = []
    stopped = []
    monkeypatch.setattr(
        sglang_server,
        "launch_sglang_server",
        lambda config, port: launched_ports.append(port) or StubProcess(),
    )
    monkeypatch.setattr(
        sglang_server, "wait_for_sglang_server", lambda proc, config, port: None
    )
    monkeypatch.setattr(
        sglang_server, "stop_sglang_server", lambda proc: stopped.append(proc)
    )

    config = SGLangBackendConfig(model_path="Qwen/Qwen-Image")
    service = sglang_server.SGLangDiffusionService("images", config)
    env = service.start()
    service.stop()
    service.stop()

    assert launched_ports == [sglang_server.DEFAULT_SGLANG_PORT]
    assert env == {ENV_VAR: f"http://127.0.0.1:{sglang_server.DEFAULT_SGLANG_PORT}/v1"}
    assert service.port == sglang_server.DEFAULT_SGLANG_PORT
    assert config.port is None
    assert ENV_VAR not in os.environ
    assert len(stopped) == 1


def test_service_retries_when_launch_reports_port_collision(monkeypatch):
    attempts = []
    stopped = []

    def fake_launch(config, port):
        attempts.append(port)
        return StubProcess()

    def fake_wait(proc, config, port):
        if len(attempts) == 1:
            setattr(proc, "_mmirage_output_tail", ["OSError: address already in use"])
            raise RuntimeError("SGLang server exited before becoming ready")

    monkeypatch.setattr(sglang_server, "launch_sglang_server", fake_launch)
    monkeypatch.setattr(sglang_server, "wait_for_sglang_server", fake_wait)
    monkeypatch.setattr(
        sglang_server, "stop_sglang_server", lambda proc: stopped.append(proc)
    )

    service = sglang_server.SGLangDiffusionService(
        "images", SGLangBackendConfig(model_path="Qwen/Qwen-Image")
    )
    env = service.start()

    assert attempts == [
        sglang_server.DEFAULT_SGLANG_PORT,
        sglang_server.DEFAULT_SGLANG_PORT + 1,
    ]
    assert env[ENV_VAR].endswith(f":{sglang_server.DEFAULT_SGLANG_PORT + 1}/v1")
    assert len(stopped) == 1  # the server that lost the port


@pytest.mark.parametrize("error", [ValueError("bad"), KeyboardInterrupt()])
def test_service_stops_on_any_readiness_failure(monkeypatch, error):
    proc = StubProcess()
    stopped = []
    monkeypatch.setattr(sglang_server, "launch_sglang_server", lambda *args: proc)

    def fail(*args):
        raise error

    monkeypatch.setattr(sglang_server, "wait_for_sglang_server", fail)
    monkeypatch.setattr(sglang_server, "stop_sglang_server", stopped.append)
    service = sglang_server.SGLangDiffusionService("images", SGLangBackendConfig())
    with pytest.raises(type(error)):
        service.start()
    assert stopped == [proc]


def test_address_in_use_detection_does_not_retry_generic_readiness_errors():
    proc = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(0.2)"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    try:
        assert not sglang_server._is_address_in_use_failure(
            proc,
            sglang_server.DEFAULT_SGLANG_PORT,
            RuntimeError("readiness timed out"),
        )
    finally:
        proc.terminate()
        proc.wait(timeout=5)


def test_read_json_omits_authorization_header_without_api_key(monkeypatch):
    requests = []

    class StubResponse:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return None

        def read(self):
            return b"{}"

    def fake_urlopen(request, timeout):
        requests.append(request)
        return StubResponse()

    monkeypatch.setattr(sglang_server.urllib.request, "urlopen", fake_urlopen)

    sglang_server._read_json("http://127.0.0.1:30010/health", api_key=None)

    assert "Authorization" not in requests[0].headers
    assert requests[0].headers["Accept"] == "application/json"


def test_gpu_ids_count_among_the_visible_gpus():
    assert sglang_server._visible_devices([0, 1], None) == "0,1"
    assert sglang_server._visible_devices([1], "2,3") == "3"
    with pytest.raises(ValueError, match="exceed the 2 GPU"):
        sglang_server._visible_devices([2], "2,3")
