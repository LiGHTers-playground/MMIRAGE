"""The launcher starts each shared service once and hands its env to every worker."""

import os
import subprocess
from types import SimpleNamespace

import pytest
import yaml

from mmirage import cli
from mmirage.cli_utils import slurm
from mmirage.config.config import ExecutionParams
from mmirage.config.loading import LoadingParams
from mmirage.config.utils import load_mmirage_config
from mmirage.core.process.processors.custom.config import CustomOutputVar
from mmirage.runtime.services import (
    collect_services,
    running_services,
    service_url_env_var,
)


class FakeService:
    def __init__(self, name, single_node=True, fail=False):
        self.name = name
        self.single_node = single_node
        self.fail = fail
        self.events = []

    def start(self):
        self.events.append("start")
        if self.fail:
            raise RuntimeError("no GPU")
        return {service_url_env_var(self.name): f"http://{self.name}"}

    def stop(self):
        self.events.append("stop")


def _cfg(tmp_path, services, num_shards=2):
    processors = [
        SimpleNamespace(name=s.name, shared_services=lambda s=s: [s]) for s in services
    ]
    return SimpleNamespace(
        processors=processors,
        loading_params=LoadingParams(num_shards=num_shards, state_dir=str(tmp_path)),
        execution_params=ExecutionParams(mode="local"),
    )


def test_local_run_starts_the_service_once_and_every_worker_gets_its_url(
    tmp_path, monkeypatch
):
    service = FakeService("images")
    worker_envs = []

    def fake_run(command, env, check):
        worker_envs.append(env)
        assert service.events == ["start"]
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(cli.subprocess, "run", fake_run)

    assert cli.launch_pipeline(_cfg(tmp_path, [service]), "cfg.yaml") == 0

    assert service.events == ["start", "stop"]
    assert [env["MMIRAGE_SERVICE_IMAGES_BASE_URL"] for env in worker_envs] == [
        "http://images",
        "http://images",
    ]


def test_a_single_shard_run_also_starts_the_service(tmp_path, monkeypatch):
    service = FakeService("images")
    worker_envs = []
    monkeypatch.setattr(
        cli.subprocess,
        "run",
        lambda command, env, check: (
            worker_envs.append(env) or SimpleNamespace(returncode=0)
        ),
    )
    args = SimpleNamespace(shard_id=1, stats=False, export_prompts=None)

    assert cli.handle_run(args, _cfg(tmp_path, [service]), "cfg.yaml") == 0

    assert service.events == ["start", "stop"]
    assert worker_envs[0]["MMIRAGE_SERVICE_IMAGES_BASE_URL"] == "http://images"


def test_run_local_forwards_export_prompts_and_the_service_env(monkeypatch):
    commands = []

    def fake_run(command, env, check):
        commands.append((command, env))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(cli.subprocess, "run", fake_run)

    cli.run_local("cfg.yaml", export_prompts_path="p.jsonl", service_env={"A": "1"})

    ((command, env),) = commands
    assert command[command.index("--export-prompts") + 1] == "p.jsonl"
    assert env["A"] == "1"


def test_a_service_that_fails_to_start_stops_the_ones_already_started():
    first, second = FakeService("a"), FakeService("b", fail=True)

    with pytest.raises(RuntimeError, match="no GPU"):
        with running_services([first, second]):
            pass

    assert first.events == ["start", "stop"]
    assert second.events == ["start"]


def test_two_processors_with_the_same_env_var_are_rejected(tmp_path):
    cfg = _cfg(tmp_path, [FakeService("img-a"), FakeService("img_a")])

    with pytest.raises(ValueError, match="MMIRAGE_SERVICE_IMG_A_BASE_URL"):
        collect_services(cfg)


def test_each_sglang_processor_gets_its_own_service(tmp_path, monkeypatch):
    cfg = load_mmirage_config("configs/config_image_gen_sglang.yaml")
    second = type(cfg.processors[0])(**{**vars(cfg.processors[0]), "name": "second"})
    cfg.processors.append(second)

    services = collect_services(cfg)

    assert [s.name for s in services] == [cfg.processors[0].name, "second"]
    assert all(s.single_node for s in services)


@pytest.mark.parametrize(
    "ids,counts,valid",
    [
        ([None, None], [None, None], False),
        ([[0], [0]], [None, None], False),
        ([[0], [1]], [2, None], False),
        ([[0], [1]], [None, None], True),
    ],
)
def test_multiple_sglang_processors_need_disjoint_gpu_ids(tmp_path, ids, counts, valid):
    with open("configs/config_image_gen_sglang.yaml") as f:
        raw = yaml.safe_load(f)
    first = raw["processors"][0]
    second = dict(first, name="second", sglang=dict(first["sglang"]))
    first["name"] = "first"
    raw["processors"] = [first, second]
    raw["processing_params"]["outputs"][0]["processor"] = "first"
    for processor, gpu_ids, count in zip(raw["processors"], ids, counts):
        processor["sglang"].pop("num_gpus", None)
        if gpu_ids is not None:
            processor["sglang"]["gpu_ids"] = gpu_ids
        if count is not None:
            processor["sglang"]["num_gpus"] = count
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump(raw))
    if valid:
        load_mmirage_config(str(path))
    else:
        with pytest.raises(ValueError):
            load_mmirage_config(str(path))


def test_resume_starts_service_and_restores_environment(tmp_path, monkeypatch):
    from mmirage.runtime import resume

    service = FakeService("images")
    unused = FakeService("before_batch")
    cfg = _cfg(tmp_path, [service, unused], num_shards=1)
    # The next round (outputs[1:]) uses "images"; "before_batch" ran before it.
    cfg.processing_params = SimpleNamespace(
        inputs=[],
        outputs=[
            SimpleNamespace(processor="before_batch"),
            CustomOutputVar(name="image", processor="images"),
        ],
    )
    monkeypatch.setattr(
        resume,
        "read_status",
        lambda _: SimpleNamespace(status="awaiting_batch", awaiting={"next_output": 1}),
    )
    monkeypatch.setattr(resume, "resolve_metadata_paths", lambda *args: [])
    monkeypatch.setattr(resume, "_read_metadata_records", lambda _: [])
    monkeypatch.setattr(resume, "resolve_provider_configs", lambda *args: {})
    monkeypatch.setattr(resume, "fetch_results", lambda *args: {})
    key = service_url_env_var("images")
    monkeypatch.setenv(key, "old")

    def resume_shard(*args):
        assert os.environ[key] == "http://images"
        assert service.events == ["start"]
        return True

    monkeypatch.setattr(resume, "_resume_shard", resume_shard)
    assert resume.resume_batches(cfg)
    assert os.environ[key] == "old"
    assert service.events == ["start", "stop"]
    assert unused.events == []


@pytest.mark.parametrize("single_node", [True, False])
def test_sbatch_uses_one_job_only_for_single_node_services(
    tmp_path, monkeypatch, single_node
):
    cfg = load_mmirage_config("configs/config_comprehensive.yaml")
    cfg.execution_params.project_root = str(tmp_path)
    cfg.execution_params.edf_env = None
    cfg.execution_params.account = "acct"
    cfg.execution_params.report_dir = str(tmp_path / "reports")
    services = [FakeService("svc", single_node=single_node)]
    monkeypatch.setattr(slurm, "collect_services", lambda cfg: services)
    submitted = []

    def fake_run(command, input, **kwargs):
        submitted.append((command, input))
        return subprocess.CompletedProcess(command, 0, "42\n", "")

    monkeypatch.setattr(slurm.subprocess, "run", fake_run)

    assert slurm.submit_slurm_job(cfg, "/abs/config.yaml") == 42

    ((command, script),) = submitted
    assert any(arg.startswith("--array=") for arg in command) != single_node
    assert ("-m mmirage.runtime.service_job" in script) == single_node
    assert ('--shard-id "$SLURM_ARRAY_TASK_ID"' in script) != single_node
    assert services[0].events == []  # sbatch never starts services itself
