#!/usr/bin/env python3
"""A fake 'training' script for trying trainq without a GPU or a real model.

It doesn't train anything. On a timer it:
  - writes {ckpt-dir}/progress.json each step   -> `trainq list` shows a live ETA
  - creates {ckpt-dir}/checkpoint-{step}/ every --save-every steps
                                                -> triggers the checkpoint watcher / hooks

Usage:
  python examples/dummy_train.py --ckpt-dir /tmp/demo --steps 20 --save-every 5 --sleep 1
"""

import argparse
import json
import os
import time


def main() -> None:
    p = argparse.ArgumentParser(description="fake trainer for trainq demos")
    p.add_argument("--ckpt-dir", required=True, help="output directory")
    p.add_argument("--steps", type=int, default=20, help="total steps")
    p.add_argument("--save-every", type=int, default=5, help="save a checkpoint every N steps")
    p.add_argument("--sleep", type=float, default=1.0, help="seconds per step")
    args = p.parse_args()

    os.makedirs(args.ckpt_dir, exist_ok=True)

    for step in range(1, args.steps + 1):
        time.sleep(args.sleep)

        # 1) live progress -> trainq ETA (format-agnostic convention)
        with open(os.path.join(args.ckpt_dir, "progress.json"), "w") as f:
            json.dump({"step": step, "total": args.steps}, f)

        # 2) periodic checkpoint -> checkpoint hooks
        if step % args.save_every == 0:
            ckpt = os.path.join(args.ckpt_dir, f"checkpoint-{step}")
            os.makedirs(ckpt, exist_ok=True)
            with open(os.path.join(ckpt, "weights.txt"), "w") as f:
                f.write(f"fake weights at step {step}\n")
            print(f"[dummy_train] saved checkpoint-{step}", flush=True)

        print(f"[dummy_train] step {step}/{args.steps}", flush=True)

    print("[dummy_train] done", flush=True)


if __name__ == "__main__":
    main()
