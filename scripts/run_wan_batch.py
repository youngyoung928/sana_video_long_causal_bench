#!/usr/bin/env python3
import argparse
import json
import os
import subprocess
import time
from pathlib import Path


ROOT = Path("/mnt2/users/yuyang/wm_workspace")
OUT = ROOT / "long_range_bench_results"
WAN_DIR = ROOT / "wan2.2"
PYTHON = Path("/mnt2/users/yuyang/miniconda3/envs/sana/bin/python")
CKPT = WAN_DIR / "wan_models" / "Wan2.2-TI2V-5B"


def parse_ids(value):
    if not value:
        return None
    ids = set()
    for part in value.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            start, end = part.split("-", 1)
            ids.update(range(int(start), int(end) + 1))
        else:
            ids.add(int(part))
    return ids


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpus", default="2,3,4,5,6,7")
    parser.add_argument("--ids", default="")
    parser.add_argument("--sample_steps", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    items = json.loads((OUT / "inputs" / "manifest_5s.json").read_text(encoding="utf-8"))
    selected = parse_ids(args.ids)
    if selected is not None:
        items = [item for item in items if int(item["id"]) in selected]

    out_dir = OUT / "raw" / "wan2.2_ti2v_5s"
    log_dir = OUT / "logs" / "wan2.2_ti2v_5s"
    out_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    gpus = [gpu.strip() for gpu in args.gpus.split(",") if gpu.strip()]
    free_gpus = list(gpus)
    running = []
    failures = []

    def launch(item, gpu):
        pid = int(item["id"])
        save_file = out_dir / f"prompt{pid:02d}_{item['category']}.mp4"
        if save_file.exists() and save_file.stat().st_size > 0:
            print(f"skip prompt{pid:02d}: {save_file}")
            return None
        log_file = log_dir / f"prompt{pid:02d}.log"
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = gpu
        env["TOKENIZERS_PARALLELISM"] = "false"
        cmd = [
            str(PYTHON),
            "generate.py",
            "--task",
            "ti2v-5B",
            "--size",
            "1280*704",
            "--ckpt_dir",
            str(CKPT),
            "--image",
            item["image"],
            "--prompt",
            item["prompt"],
            "--base_seed",
            str(args.seed),
            "--sample_steps",
            str(args.sample_steps),
            "--offload_model",
            "False",
            "--save_file",
            str(save_file),
        ]
        handle = log_file.open("w", encoding="utf-8")
        print(f"launch prompt{pid:02d} on GPU {gpu}")
        proc = subprocess.Popen(cmd, cwd=str(WAN_DIR), env=env, stdout=handle, stderr=subprocess.STDOUT)
        return {"proc": proc, "handle": handle, "gpu": gpu, "id": pid, "log": log_file}

    queue = list(items)
    while queue or running:
        while queue and free_gpus:
            gpu = free_gpus.pop(0)
            job = launch(queue.pop(0), gpu)
            if job is not None:
                running.append(job)
            else:
                free_gpus.append(gpu)
        next_running = []
        for job in running:
            code = job["proc"].poll()
            if code is None:
                next_running.append(job)
                continue
            job["handle"].close()
            free_gpus.append(job["gpu"])
            if code != 0:
                failures.append(job)
                print(f"failed prompt{job['id']:02d}, log={job['log']}")
            else:
                print(f"done prompt{job['id']:02d}")
        running = next_running
        if queue or running:
            time.sleep(5)

    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
