"""A local run processes every shard, and merge refuses a partial result."""

import json

import pytest

from mmirage import cli
from mmirage.config.utils import load_mmirage_config
from mmirage.merge_shards import merge_from_config
from mmirage.shard_utils import _mark_failure, read_status, shard_state_dir

CONFIG = """\
processors: []

loading_params:
  state_dir: {tmp}/state
  num_shards: 3
  datasets:
    - type: JSONL
      path: {tmp}/data.jsonl
      output_dir: {tmp}/out

processing_params:
  inputs:
    - name: text
      key: text
  outputs: []
  remove_columns: true
  output_schema:
    copied: "{{{{ text }}}}"
"""


@pytest.fixture
def config_path(tmp_path):
    rows = [{"text": f"row {i}"} for i in range(6)]
    (tmp_path / "data.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    path = tmp_path / "config.yaml"
    path.write_text(CONFIG.format(tmp=tmp_path))
    return str(path)


def test_local_run_processes_every_shard(tmp_path, config_path):
    cfg = load_mmirage_config(config_path)

    assert cli.launch_pipeline(cfg, config_path) == 0

    statuses = [
        read_status(shard_state_dir(i, str(tmp_path / "state"))) for i in range(3)
    ]
    assert [s.status for s in statuses] == ["success"] * 3
    assert [s.shard_id_source for s in statuses] == ["--shard-id"] * 3

    (report,) = merge_from_config(cfg)
    assert (report.used_shards, report.merged_rows) == (3, 6)


def test_merge_refuses_a_failed_shard_unless_partial_is_allowed(tmp_path, config_path):
    cfg = load_mmirage_config(config_path)
    assert cli.launch_pipeline(cfg, config_path) == 0
    _mark_failure(shard_state_dir(1, str(tmp_path / "state")), "boom")

    with pytest.raises(RuntimeError, match=r"1 \(failed\)"):
        merge_from_config(cfg)

    assert merge_from_config(cfg, allow_partial=True)
