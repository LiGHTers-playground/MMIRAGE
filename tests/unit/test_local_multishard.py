"""A local run processes every shard, and merge refuses a partial result."""

import json
import shutil

import pytest

from mmirage import cli
from mmirage.config.load import load_mmirage_config
from mmirage.runtime.merge import merge_from_config
from mmirage.runtime.state import (
    ShardStatus,
    mark_failure,
    read_status,
    shard_state_dir,
    write_status,
)
from mmirage.runtime.stats import ShardStats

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
    assert [s.stats.rows_written_by_dataset for s in statuses] == [[2], [2], [2]]
    assert [s.shard_id_source for s in statuses] == ["--shard-id"] * 3

    (report,) = merge_from_config(cfg)
    assert (report.used_shards, report.merged_rows) == (3, 6)


def test_merge_refuses_a_failed_shard_unless_partial_is_allowed(tmp_path, config_path):
    cfg = load_mmirage_config(config_path)
    assert cli.launch_pipeline(cfg, config_path) == 0
    mark_failure(shard_state_dir(1, str(tmp_path / "state")), "boom")

    with pytest.raises(RuntimeError, match=r"1 \(failed\)"):
        merge_from_config(cfg)

    (report,) = merge_from_config(cfg, allow_partial=True)
    assert (report.used_shards, report.merged_rows) == (2, 4)


FILTER_CONFIG = """\
processors: []

loading_params:
  state_dir: {tmp}/state
  num_shards: 2
  datasets:
    - type: JSONL
      path: {tmp}/all_dropped.jsonl
      output_dir: {tmp}/out_dropped
    - type: JSONL
      path: {tmp}/some_kept.jsonl
      output_dir: {tmp}/out_kept

processing_params:
  inputs:
    - name: text
      key: text
  outputs:
    - type: filter
      predicate: text != 'drop'
  remove_columns: true
  output_schema:
    copied: "{{{{ text }}}}"
"""


@pytest.mark.parametrize("use_output_root", [False, True])
def test_merge_skips_a_dataset_the_filter_emptied(tmp_path, use_output_root):
    (tmp_path / "all_dropped.jsonl").write_text('{"text": "drop"}\n' * 4)
    (tmp_path / "some_kept.jsonl").write_text(
        "".join(json.dumps({"text": t}) + "\n" for t in ["a", "drop", "b", "c"])
    )
    config_path = tmp_path / "config.yaml"
    config_path.write_text(FILTER_CONFIG.format(tmp=tmp_path))
    cfg = load_mmirage_config(str(config_path))
    assert cli.launch_pipeline(cfg, str(config_path)) == 0

    output_root = tmp_path / "merged_root" if use_output_root else None
    old_output = (
        output_root / "out_dropped"
        if output_root
        else tmp_path / "out_dropped" / "merged"
    )
    old_output.mkdir(parents=True)
    (old_output / "stale").write_text("old rows")
    dropped, kept = merge_from_config(
        cfg, output_root=str(output_root) if output_root else None
    )

    assert (dropped.used_shards, dropped.merged_rows) == (0, 0)
    assert kept.merged_rows == 3
    assert not old_output.exists()
    for shard in range(2):
        status = read_status(shard_state_dir(shard, str(tmp_path / "state")))
        assert status.stats.rows_written_by_dataset[0] == 0


def test_merge_empty_dataset_ignores_stale_out_of_range_shard(tmp_path, config_path):
    config = tmp_path / "config.yaml"
    config.write_text(config.read_text().replace("num_shards: 3", "num_shards: 2"))
    cfg = load_mmirage_config(config_path)
    for shard in range(2):
        write_status(
            shard_state_dir(shard, str(tmp_path / "state")),
            ShardStatus(
                status="success", stats=ShardStats(rows_written_by_dataset=[0])
            ),
        )
    stale_shard = tmp_path / "out" / "shard_3"
    stale_shard.mkdir(parents=True)
    old_output = tmp_path / "out" / "merged"
    old_output.mkdir()
    (old_output / "stale").write_text("old rows")

    (report,) = merge_from_config(cfg)

    assert (report.used_shards, report.merged_rows, report.output_dir) == (0, 0, "")
    assert not old_output.exists()
    assert stale_shard.exists()


def test_merge_rejects_deleted_shard_outputs(tmp_path, config_path):
    cfg = load_mmirage_config(config_path)
    assert cli.launch_pipeline(cfg, config_path) == 0
    (report,) = merge_from_config(cfg)
    for shard in range(3):
        shutil.rmtree(tmp_path / "out" / f"shard_{shard}")
    with pytest.raises(RuntimeError, match="Dataset out: shard outputs are missing"):
        merge_from_config(cfg)
    assert (tmp_path / "out" / "merged").exists()
    assert report.merged_rows == 6


@pytest.mark.parametrize("counts", [None, []])
def test_merge_rejects_unknown_dataset_counts(tmp_path, config_path, counts):
    cfg = load_mmirage_config(config_path)
    for shard in range(3):
        stats = ShardStats(rows_written_by_dataset=counts if shard == 0 else [0])
        write_status(
            shard_state_dir(shard, str(tmp_path / "state")),
            ShardStatus(status="success", stats=stats),
        )
    old_output = tmp_path / "out" / "merged"
    old_output.mkdir(parents=True)
    (old_output / "stale").write_text("keep")
    with pytest.raises(RuntimeError, match="Dataset out: shard outputs are missing"):
        merge_from_config(cfg)
    assert (old_output / "stale").read_text() == "keep"
