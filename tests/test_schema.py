import json

from trainq.schema import Job, JobStatus


def test_job_roundtrip():
    j = Job(
        command="python x.py",
        ckpt_dir="/c",
        log_path="/l.log",
        description="d",
        gpu_ids=[0, 1],
        on_checkpoint="echo {checkpoint}",
        hf_repo_id="user/repo",
        watch_gpu=2,
        on_complete="echo {ckpt_dir}",
    )
    j2 = Job.from_json(j.to_json())
    assert j2.command == j.command
    assert j2.gpu_ids == [0, 1]
    assert j2.on_checkpoint == "echo {checkpoint}"
    assert j2.hf_repo_id == "user/repo"
    assert j2.watch_gpu == 2
    assert j2.on_complete == "echo {ckpt_dir}"
    assert j2.job_id == j.job_id
    assert j2.status is JobStatus.PENDING


def test_status_enum_serialization():
    j = Job(command="c", ckpt_dir="/c", log_path="/l")
    j.status = JobStatus.RUNNING
    j2 = Job.from_json(j.to_json())
    assert j2.status is JobStatus.RUNNING


def test_defaults():
    j = Job(command="c", ckpt_dir="/c", log_path="/l")
    assert j.gpu_count == 1
    assert j.priority == 5
    assert j.on_checkpoint is None
    assert j.hf_repo_id is None
    assert len(j.job_id) == 12


def test_from_json_ignores_unknown_fields():
    raw = json.loads(Job(command="echo hi", ckpt_dir="/tmp/x", log_path="/tmp/x/l.log").to_json())
    raw["eval_dataset"] = None  # written by another trainq version
    job = Job.from_json(json.dumps(raw))
    assert job.command == "echo hi"
    assert job.job_id == raw["job_id"]
