import json

from trainq.progress import TrainingProgress, parse_training_progress


def test_progress_json_convention(tmp_path):
    (tmp_path / "progress.json").write_text(json.dumps({"step": 50, "total": 100}))
    p = parse_training_progress(str(tmp_path / "nolog.log"), None, str(tmp_path))
    assert p is not None
    assert (p.current_step, p.total_steps) == (50, 100)
    assert abs(p.progress - 0.5) < 1e-9


def test_generic_step(tmp_path):
    log = tmp_path / "train.log"
    log.write_text("starting\nstep 30/60\nstep 40/60\n")
    p = parse_training_progress(str(log))
    assert p is not None
    assert (p.current_step, p.total_steps) == (40, 60)


def test_fairseq2(tmp_path):
    log = tmp_path / "fs.log"
    log.write_text(
        "'num_steps': 200\n"
        "Train Metrics (step 20) loss=1.0\n"
        "Train Metrics (step 80) loss=0.5\n"
    )
    p = parse_training_progress(str(log))
    assert p is not None
    assert (p.current_step, p.total_steps) == (80, 200)


def test_no_signal_returns_none(tmp_path):
    log = tmp_path / "empty.log"
    log.write_text("just some text with no progress markers\n")
    assert parse_training_progress(str(log)) is None


def test_estimate_remaining_hours():
    tp = TrainingProgress(50, 100, 0.5)
    assert abs(tp.estimate_remaining_hours(1.0) - 1.0) < 1e-9
    assert TrainingProgress(0, 100, 0.0).estimate_remaining_hours(1.0) == float("inf")
