"""The SGLang Diffusion server an ``image_gen`` processor with backend='sglang' shares across shards."""

from __future__ import annotations

import json
import logging
import os
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import deque
from typing import Deque, Dict, List, Optional

from mmirage.core.process.processors.image_gen.config import SGLangBackendConfig
from mmirage.core.process.services import service_url_env_var

logger = logging.getLogger(__name__)

DEFAULT_SGLANG_PORT = 30010
SGLANG_PORT_SEARCH_ATTEMPTS = 100
SGLANG_READINESS_POLL_SECONDS = 2.0


def base_url(port: int) -> str:
    """HTTP client URL of a server listening on ``port`` on this host."""
    return f"http://127.0.0.1:{port}/v1"


def launch_sglang_server(
    config: SGLangBackendConfig, port: int
) -> subprocess.Popen[bytes]:
    """Launch the shared SGLang Diffusion server on ``port``."""
    executable = shutil.which("sglang")
    if executable is None:
        raise RuntimeError(
            "Could not find the `sglang` executable. Activate or install an "
            "environment containing SGLang before running MMIRAGE."
        )
    _require_sglang_diffusion_installation()

    cmd = [
        executable,
        "serve",
        "--model-path",
        config.model_path,
        "--port",
        str(port),
        "--num-gpus",
        str(
            len(config.gpu_ids) if config.gpu_ids is not None else config.num_gpus or 1
        ),
    ]
    if config.dtype:
        cmd += ["--dtype", config.dtype]
    cmd += list(config.extra_server_args)

    logger.info("Starting shared SGLang Diffusion server: %s", _shell_join(cmd))
    env = os.environ.copy()
    if config.gpu_ids is not None:
        env["CUDA_VISIBLE_DEVICES"] = _visible_devices(
            config.gpu_ids, os.environ.get("CUDA_VISIBLE_DEVICES")
        )
    proc: subprocess.Popen[bytes] = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        start_new_session=True,
        env=env,
    )
    output_tail: Deque[str] = deque(maxlen=40)
    setattr(proc, "_mmirage_output_tail", output_tail)
    threading.Thread(
        target=_log_process_output,
        args=(proc, output_tail),
        daemon=True,
    ).start()
    logger.info("Shared SGLang Diffusion server started with pid=%d", proc.pid)
    return proc


def _visible_devices(gpu_ids: List[int], visible: Optional[str]) -> str:
    """``CUDA_VISIBLE_DEVICES`` for ``gpu_ids``, counted among the GPUs already visible.

    In a job that sees ``2,3``, ``gpu_ids: [1]`` means GPU 3.
    """
    if not visible:
        return ",".join(str(gpu) for gpu in gpu_ids)
    available = [device.strip() for device in visible.split(",") if device.strip()]
    try:
        return ",".join(available[gpu] for gpu in gpu_ids)
    except IndexError:
        raise ValueError(
            f"gpu_ids {gpu_ids} exceed the {len(available)} GPU(s) visible "
            f"through CUDA_VISIBLE_DEVICES={visible}"
        ) from None


def _require_sglang_diffusion_installation() -> None:
    """Raise an actionable error when the active SGLang install lacks diffusion."""
    command = [
        sys.executable,
        "-c",
        "import sglang.multimodal_gen.runtime.entrypoints.cli.serve",
    ]
    result = subprocess.run(
        command,
        text=True,
        capture_output=True,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(
            "The active SGLang 0.5.10 installation cannot import its diffusion "
            "server. Rebuild the EDF environment with a consistent "
            "`sglang[diffusion]==0.5.10` installation and verify it with "
            '`python -c "import sglang.multimodal_gen.runtime.entrypoints.cli.serve"`. '
            f"Import check output:\n{result.stderr.strip()}"
        )


def wait_for_sglang_server(
    proc: subprocess.Popen[bytes],
    config: SGLangBackendConfig,
    port: int,
) -> None:
    """Wait until the shared SGLang server on ``port`` reports readiness."""
    server_root = f"http://127.0.0.1:{port}"
    candidate_urls = (
        f"{server_root}/models",
        f"{server_root}/health",
        f"{server_root}/v1/models",
    )
    deadline = time.monotonic() + config.startup_timeout_seconds
    last_error = "server did not respond"

    logger.info(
        "Waiting up to %ds for shared SGLang server readiness",
        config.startup_timeout_seconds,
    )
    while time.monotonic() < deadline:
        retcode = proc.poll()
        if retcode is not None:
            raise RuntimeError(
                f"SGLang server exited before becoming ready with code {retcode}. "
                f"Recent SGLang output:\n{_format_output_tail(proc)}"
            )

        for url in candidate_urls:
            try:
                _read_json(url, config.api_key)
                logger.info("Shared SGLang server is ready at %s", url)
                return
            except Exception as exc:
                last_error = f"{url}: {exc}"
        time.sleep(SGLANG_READINESS_POLL_SECONDS)

    raise RuntimeError(
        "SGLang server did not become ready within "
        f"{config.startup_timeout_seconds}s. Last readiness error: {last_error}\n"
        f"Recent SGLang output:\n{_format_output_tail(proc)}"
    )


def stop_sglang_server(proc: subprocess.Popen[bytes], grace_seconds: int = 30) -> None:
    """Stop the shared SGLang server process group."""
    if proc.poll() is not None:
        return

    logger.info("Stopping shared SGLang server with pid=%d", proc.pid)
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    except Exception:
        logger.exception(
            "Failed to terminate SGLang process group; trying proc.terminate()"
        )
        proc.terminate()

    try:
        proc.wait(timeout=grace_seconds)
        return
    except subprocess.TimeoutExpired:
        logger.warning(
            "SGLang server pid=%d did not stop within %ds; killing it",
            proc.pid,
            grace_seconds,
        )

    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        return
    except Exception:
        logger.exception("Failed to kill SGLang process group; trying proc.kill()")
        proc.kill()
    proc.wait()


class SGLangDiffusionService:
    """The SGLang Diffusion server of one ``image_gen`` processor.

    It starts on ``config.port`` (default 30010), or the next free port.
    The port it got is kept here; the config is never changed.
    """

    single_node = True

    def __init__(self, name: str, config: SGLangBackendConfig) -> None:
        self.name = name
        self.config = config
        self.port: Optional[int] = None
        self._proc: Optional[subprocess.Popen[bytes]] = None

    def start(self) -> Dict[str, str]:
        """Launch the server, wait until it is ready, and publish its base URL."""
        attempted_ports: set[int] = set()
        last_error: Optional[BaseException] = None
        while len(attempted_ports) < SGLANG_PORT_SEARCH_ATTEMPTS:
            port = _next_available_port(self.config, attempted_ports)
            attempted_ports.add(port)
            proc = launch_sglang_server(self.config, port)
            try:
                wait_for_sglang_server(proc, self.config, port)
            except BaseException as exc:
                stop_sglang_server(proc)
                if not isinstance(exc, RuntimeError) or not _is_address_in_use_failure(
                    proc, port, exc
                ):
                    raise
                last_error = exc
                logger.warning(
                    "SGLang port %d became unavailable during startup; trying another port",
                    port,
                )
                continue
            self.port, self._proc = port, proc
            return {service_url_env_var(self.name): base_url(port)}

        raise RuntimeError(
            "Could not find an available localhost port for the shared SGLang "
            f"server after {SGLANG_PORT_SEARCH_ATTEMPTS} attempts starting at "
            f"{self.config.port or DEFAULT_SGLANG_PORT}."
        ) from last_error

    def stop(self) -> None:
        """Stop the server if it is running."""
        if self._proc is not None:
            stop_sglang_server(self._proc)
            self._proc = None


def _next_available_port(
    config: SGLangBackendConfig,
    attempted_ports: set[int],
) -> int:
    start_port = config.port or DEFAULT_SGLANG_PORT
    for offset in range(SGLANG_PORT_SEARCH_ATTEMPTS):
        port = start_port + offset
        if port in attempted_ports:
            continue
        if _is_port_available(port):
            if port != start_port:
                logger.info(
                    "SGLang port %d is unavailable; using port %d instead",
                    start_port,
                    port,
                )
            return port

    raise RuntimeError(
        "Could not find an available localhost port for the shared SGLang "
        f"server after checking {SGLANG_PORT_SEARCH_ATTEMPTS} ports from {start_port}."
    )


def _is_port_available(port: int) -> bool:
    """Best-effort preflight; _is_address_in_use_failure retries recover races."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind(("127.0.0.1", port))
        except OSError:
            return False
    return True


def _is_address_in_use_failure(
    proc: subprocess.Popen[bytes],
    port: int,
    exc: BaseException,
) -> bool:
    message = f"{exc}\n{_format_output_tail(proc)}".lower()
    return (
        "address already in use" in message
        or "port is already in use" in message
        or "errno 98" in message
    )


def _log_process_output(proc: subprocess.Popen[bytes], output_tail: Deque[str]) -> None:
    if proc.stdout is None:
        return
    for raw_line in proc.stdout:
        line = raw_line.decode("utf-8", errors="replace").rstrip()
        if line:
            output_tail.append(line)
            logger.info("[sglang-server] %s", line)


def _format_output_tail(proc: subprocess.Popen[bytes]) -> str:
    output_tail: List[str] = list(getattr(proc, "_mmirage_output_tail", ()))
    return "\n".join(output_tail) or "(no server output captured)"


def _read_json(url: str, api_key: Optional[str]) -> None:
    headers = {"Accept": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Could not read readiness endpoint {url}: {exc}") from exc


def _shell_join(parts: List[str]) -> str:
    try:
        import shlex

        return shlex.join(parts)
    except Exception:  # pragma: no cover
        return " ".join(parts)
