"""The worker takes its shard id explicitly, and the launchers pass it."""

import subprocess
from types import SimpleNamespace

import pytest

from mmirage import cli
from mmirage.cli_utils.slurm import build_sbatch_script
from mmirage.config.loading import LoadingParams
from mmirage.config.utils import load_mmirage_config
from mmirage.shard_process import resolve_shard_id
from mmirage.shard_utils import _mark_running, read_status


def _params(shard_id=0, num_shards=4):
    return LoadingParams(num_shards=num_shards, shard_id=shard_id)


def test_cli_value_wins_over_env_and_config():
    env = {"SLURM_ARRAY_TASK_ID": "2"}
    assert resolve_shard_id(3, env, _params(shard_id=1)) == (3, "--shard-id")


def test_env_wins_over_config():
    env = {"SLURM_ARRAY_TASK_ID": "2"}
    assert resolve_shard_id(None, env, _params(shard_id=1)) == (
        2,
        "SLURM_ARRAY_TASK_ID",
    )


def test_config_is_the_fallback():
    assert resolve_shard_id(None, {}, _params(shard_id=1)) == (1, "config")


@pytest.mark.parametrize(
    "cli_value, env", [(4, {}), (-1, {}), (None, {"SLURM_ARRAY_TASK_ID": "4"})]
)
def test_out_of_range_shard_id_is_rejected(cli_value, env):
    with pytest.raises(ValueError, match=r"outside \[0, 4\)"):
        resolve_shard_id(cli_value, env, _params())


def test_non_integer_env_value_is_rejected():
    with pytest.raises(ValueError, match="not an integer"):
        resolve_shard_id(None, {"SLURM_ARRAY_TASK_ID": "abc"}, _params())


def test_no_source_at_all_is_rejected(monkeypatch):
    monkeypatch.delenv("SLURM_ARRAY_TASK_ID", raising=False)
    params = _params(shard_id="$SLURM_ARRAY_TASK_ID")
    with pytest.raises(ValueError, match="No shard id"):
        resolve_shard_id(None, {}, params)


def test_run_local_passes_the_shard_id_explicitly(monkeypatch):
    # A literal shard_id: 0 in the YAML must not override the requested shard.
    monkeypatch.setattr(
        cli,
        "load_mmirage_config",
        lambda path: SimpleNamespace(loading_params=_params(shard_id=0)),
    )
    monkeypatch.setattr(cli, "get_sglang_server_config", lambda cfg: None)
    calls = []

    def fake_run(command, env, check):
        calls.append((command, env))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.delenv("SLURM_ARRAY_TASK_ID", raising=False)

    assert cli.run_local("cfg.yaml", shard_id=2) == 0

    ((command, env),) = calls
    assert command[command.index("--shard-id") + 1] == "2"
    assert "SLURM_ARRAY_TASK_ID" not in env


def _slurm_cfg(project_root):
    cfg = load_mmirage_config("configs/config_comprehensive.yaml")
    cfg.execution_params.project_root = str(project_root)
    cfg.execution_params.edf_env = None
    return cfg


def test_sbatch_script_runs_the_installed_module(tmp_path):
    script = build_sbatch_script(_slurm_cfg(tmp_path), "/abs/config.yaml")

    assert "-m mmirage.shard_process" in script
    assert '--shard-id "$SLURM_ARRAY_TASK_ID"' in script
    assert "SHARD_PROCESS" not in script
    assert "shard_process.py" not in script
    # Not a source checkout: nothing to put on the path.
    assert "PYTHONPATH" not in script
    assert "sys.version_info >= (3, 12)" in script


def test_sbatch_script_uses_the_sources_of_a_checkout(tmp_path):
    (tmp_path / "src" / "mmirage").mkdir(parents=True)

    script = build_sbatch_script(_slurm_cfg(tmp_path), "/abs/config.yaml")

    assert f'export PYTHONPATH="{tmp_path / "src"}"' in script


def test_status_records_where_the_shard_id_came_from(tmp_path):
    _mark_running(str(tmp_path), 1, [], shard_id_source="--shard-id")

    assert read_status(str(tmp_path)).shard_id_source == "--shard-id"
