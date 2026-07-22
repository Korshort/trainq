from trainq.watcher import checkpoint_tracker as ct


def test_find_checkpoints_and_names(tmp_path):
    for n in ["checkpoint-1", "checkpoint-2", "checkpoint-10"]:
        (tmp_path / n).mkdir()
    (tmp_path / "notes.txt").write_text("not a checkpoint")

    found = ct.find_checkpoints(str(tmp_path), "checkpoint-*")
    names = {ct.checkpoint_name(p) for p in found}
    assert names == {"checkpoint-1", "checkpoint-2", "checkpoint-10"}
    assert "notes.txt" not in names


def test_extract_step():
    assert ct.extract_step("checkpoint-500") == 500
    assert ct.extract_step("step_42") == 42
    assert ct.extract_step("epoch10") == 10
    assert ct.extract_step("best") is None


def test_state_roundtrip(tmp_path):
    assert ct.load_state(str(tmp_path)) == {"processed": []}
    state = {"processed": ["checkpoint-5"]}
    ct.save_state(str(tmp_path), state)
    assert ct.load_state(str(tmp_path))["processed"] == ["checkpoint-5"]


def test_recent_mtime_missing(tmp_path):
    assert ct.recent_mtime(str(tmp_path / "does-not-exist")) == 0.0
