# Examples

Runnable walkthroughs. Start with the no-GPU one — it works on any laptop.

## 1. Checkpoint hooks, no GPU needed

[`dummy_train.py`](dummy_train.py) is a fake trainer: it writes progress and
drops `checkpoint-N/` folders on a timer. No GPU, no model, no dependencies.
This shows the watcher + hook system on its own (the watcher never needs a GPU
unless you point a hook at one).

```bash
# Terminal A — a "run" that saves a checkpoint every 5 steps
python examples/dummy_train.py --ckpt-dir /tmp/demo --steps 20 --save-every 5 --sleep 1

# Terminal B — watch that directory, run a hook on each new checkpoint
# (--poll-interval/--stabilize-sec are small here just to keep the demo snappy)
python -m trainq.checkpoint_watcher --ckpt-dir /tmp/demo \
  --on-checkpoint 'echo ">> new checkpoint: {name} (step {step}) at {checkpoint}"' \
  --poll-interval 2 --stabilize-sec 2
```

Expected in Terminal B: the hook fires for `checkpoint-5`, `-10`, `-15`, `-20`.
The placeholders `{checkpoint}` (full path), `{name}`, `{step}`, and `{ckpt_dir}`
are substituted before the command runs. (Stop it with Ctrl-C, or pass
`--training-pid <pid>` to make it exit automatically when the run ends. The
defaults — 30s poll, 10s stabilize — are tuned for real training, not demos.)

Try a real hook instead of `echo`:

```bash
python -m trainq.checkpoint_watcher --ckpt-dir /tmp/demo \
  --on-checkpoint 'ls -la {checkpoint} && wc -l {checkpoint}/weights.txt'
```

To also mirror each checkpoint to the Hugging Face Hub (needs
`pip install -e '.[hf]'` and `HF_TOKEN`):

```bash
python -m trainq.checkpoint_watcher --ckpt-dir /tmp/demo --hf-repo-id <user>/<repo>
```

## 2. The full queue (GPU host)

The queue daemon uses `nvidia-smi`, so this part needs a machine with a GPU.

```bash
# make sure Redis is up
redis-cli ping   # -> PONG

# start the daemon
python -m trainq.server >> trainq_server.log 2>&1 &

# submit the fake trainer as a job, with a per-checkpoint hook attached
trainq submit \
  --command "python $(pwd)/examples/dummy_train.py --ckpt-dir /tmp/demo_job --steps 30 --save-every 10 --sleep 2" \
  --ckpt-dir /tmp/demo_job --log-path /tmp/demo_job.log \
  --gpu-count 1 --estimated-vram-mb 1000 --estimated-hours 0.05 \
  --checkpoint-glob 'checkpoint-*' \
  --on-checkpoint 'echo "hook: {name}" >> /tmp/demo_job_hooks.txt' \
  --description "trainq dummy demo job"

# watch it move through the queue (note the live ETA column, fed by progress.json)
trainq list
trainq status <job_id>
tail -f /tmp/demo_job_hooks.txt
```

Because the job sets `--estimated-vram-mb`, trainq can co-locate it on a GPU that a
larger job is already using (backfill), instead of waiting for a fully idle card.

## 3. Run something after a job finishes

```bash
trainq submit --command "python train.py" --ckpt-dir /d/e --log-path /d/e.log \
  --on-complete 'echo "$TRAINQ_JOB_STATUS -> {ckpt_dir}" >> /tmp/trainq_done.log' \
  --description "train + notify"
```

`--on-complete` runs once when the job ends; `TRAINQ_JOB_STATUS` is `completed` or
`failed`. Use it for cleanup, notifications, or kicking off a follow-up step.

---

See the [main README](../README.md) for the full option reference and how
scheduling (VRAM sharing, backfill, aging) works.
