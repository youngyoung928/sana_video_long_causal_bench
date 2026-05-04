#!/usr/bin/env python3
import argparse
import json
import logging
import os
import subprocess
import sys
import time
from pathlib import Path


ROOT = Path("/mnt2/users/yuyang/wm_workspace")
OUT = ROOT / "long_range_bench_results"
WAN_DIR = ROOT / "wan2.1"
PYTHON = Path("/mnt2/users/yuyang/miniconda3/envs/sana/bin/python")


MODEL_DEFS = {
    "t2v-1.3B": {
        "task": "t2v-1.3B",
        "ckpt": WAN_DIR / "Wan2.1-T2V-1.3B",
        "out": "wan2.1_t2v_1.3b_5s",
        "size": "832*480",
        "sample_steps": 50,
        "sample_shift": 5.0,
        "uses_image": False,
        "label": "Wan2.1 T2V-1.3B",
    },
    "t2v-14B": {
        "task": "t2v-14B",
        "ckpt": OUT / "inputs" / "wan2.1_t2v_14b_complete",
        "out": "wan2.1_t2v_14b_5s",
        "size": "832*480",
        "sample_steps": 50,
        "sample_shift": 5.0,
        "uses_image": False,
        "label": "Wan2.1 T2V-14B",
    },
    "i2v-14B-720P": {
        "task": "i2v-14B",
        "ckpt": Path("/mnt/public/models/Wan-AI/Wan2.1-I2V-14B-720P"),
        "out": "wan2.1_i2v_14b_720p_5s",
        "size": "1280*720",
        "sample_steps": 40,
        "sample_shift": 5.0,
        "uses_image": True,
        "label": "Wan2.1 I2V-14B-720P",
    },
}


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


def load_items(ids_value):
    items = json.loads((OUT / "inputs" / "manifest_5s.json").read_text(encoding="utf-8"))
    selected = parse_ids(ids_value)
    if selected is not None:
        items = [item for item in items if int(item["id"]) in selected]
    return items


def id_list(items):
    return ",".join(str(int(item["id"])) for item in items)


def save_path(model_def, item):
    pid = int(item["id"])
    out_dir = OUT / "raw" / model_def["out"]
    return out_dir / f"prompt{pid:02d}_{item['category']}.mp4"


def run_worker(args):
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    sys.path.insert(0, str(WAN_DIR))

    import torch
    from PIL import Image

    import wan
    from wan.configs import MAX_AREA_CONFIGS, SIZE_CONFIGS, WAN_CONFIGS
    from wan.utils.utils import cache_video, str2bool

    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] %(levelname)s: %(message)s",
        handlers=[logging.StreamHandler(stream=sys.stdout)],
    )
    torch.set_grad_enabled(False)

    model_def = MODEL_DEFS[args.model]
    cfg = WAN_CONFIGS[model_def["task"]]
    items = load_items(args.ids)
    out_dir = OUT / "raw" / model_def["out"]
    out_dir.mkdir(parents=True, exist_ok=True)

    offload_model = str2bool(args.offload_model)
    logging.info("Loading %s from %s", model_def["label"], model_def["ckpt"])
    if model_def["uses_image"]:
        pipe = wan.WanI2V(
            config=cfg,
            checkpoint_dir=str(model_def["ckpt"]),
            device_id=0,
            rank=0,
            t5_cpu=args.t5_cpu,
        )
    else:
        pipe = wan.WanT2V(
            config=cfg,
            checkpoint_dir=str(model_def["ckpt"]),
            device_id=0,
            rank=0,
            t5_cpu=args.t5_cpu,
        )

    for item in items:
        path = save_path(model_def, item)
        if path.exists() and path.stat().st_size > 0:
            logging.info("skip prompt%02d: %s", int(item["id"]), path)
            continue

        logging.info("generate prompt%02d -> %s", int(item["id"]), path)
        if model_def["uses_image"]:
            img = Image.open(item["image"]).convert("RGB")
            video = pipe.generate(
                item["prompt"],
                img,
                max_area=MAX_AREA_CONFIGS[model_def["size"]],
                frame_num=81,
                shift=model_def["sample_shift"],
                sample_solver="unipc",
                sampling_steps=args.sample_steps or model_def["sample_steps"],
                guide_scale=args.sample_guide_scale,
                seed=args.seed,
                offload_model=offload_model,
            )
        else:
            video = pipe.generate(
                item["prompt"],
                size=SIZE_CONFIGS[model_def["size"]],
                frame_num=81,
                shift=model_def["sample_shift"],
                sample_solver="unipc",
                sampling_steps=args.sample_steps or model_def["sample_steps"],
                guide_scale=args.sample_guide_scale,
                seed=args.seed,
                offload_model=offload_model,
            )

        cache_video(
            tensor=video[None],
            save_file=str(path),
            fps=cfg.sample_fps,
            nrow=1,
            normalize=True,
            value_range=(-1, 1),
        )
        del video
        torch.cuda.empty_cache()


def run_orchestrator(args):
    model_def = MODEL_DEFS[args.model]
    if not Path(model_def["ckpt"]).exists():
        raise FileNotFoundError(model_def["ckpt"])

    items = load_items(args.ids)
    pending = [
        item for item in items
        if not (save_path(model_def, item).exists() and save_path(model_def, item).stat().st_size > 0)
    ]
    if not pending:
        print(f"{model_def['label']}: all requested outputs already exist")
        return

    gpus = [gpu.strip() for gpu in args.gpus.split(",") if gpu.strip()]
    if not gpus:
        raise ValueError("No GPUs specified")
    workers = min(args.workers or len(gpus), len(gpus), len(pending))
    groups = [[] for _ in range(workers)]
    for index, item in enumerate(pending):
        groups[index % workers].append(item)

    log_dir = OUT / "logs" / model_def["out"]
    log_dir.mkdir(parents=True, exist_ok=True)
    running = []
    for worker_idx, group in enumerate(groups):
        if not group:
            continue
        gpu = gpus[worker_idx]
        log_file = log_dir / f"worker{worker_idx}_gpu{gpu}.log"
        cmd = [
            str(PYTHON),
            str(Path(__file__).resolve()),
            "--worker",
            "--model",
            args.model,
            "--ids",
            id_list(group),
            "--seed",
            str(args.seed),
            "--sample_guide_scale",
            str(args.sample_guide_scale),
            "--offload_model",
            args.offload_model,
        ]
        if args.sample_steps is not None:
            cmd.extend(["--sample_steps", str(args.sample_steps)])
        if args.t5_cpu:
            cmd.append("--t5_cpu")

        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = gpu
        env["TOKENIZERS_PARALLELISM"] = "false"
        handle = log_file.open("w", encoding="utf-8")
        print(f"launch {model_def['label']} worker {worker_idx} on GPU {gpu}: ids {id_list(group)}")
        proc = subprocess.Popen(cmd, cwd=str(WAN_DIR), env=env, stdout=handle, stderr=subprocess.STDOUT)
        running.append({"proc": proc, "handle": handle, "log": log_file, "gpu": gpu, "worker": worker_idx})

    failures = []
    while running:
        next_running = []
        for job in running:
            code = job["proc"].poll()
            if code is None:
                next_running.append(job)
                continue
            job["handle"].close()
            if code != 0:
                failures.append(job)
                print(f"failed worker {job['worker']} on GPU {job['gpu']}, log={job['log']}")
            else:
                print(f"done worker {job['worker']} on GPU {job['gpu']}")
        running = next_running
        if running:
            time.sleep(10)

    if failures:
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=sorted(MODEL_DEFS), required=True)
    parser.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--ids", default="")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--sample_steps", type=int, default=None)
    parser.add_argument("--sample_guide_scale", type=float, default=5.0)
    parser.add_argument("--offload_model", default="True")
    parser.add_argument("--t5_cpu", action="store_true")
    parser.add_argument("--worker", action="store_true")
    args = parser.parse_args()

    if args.worker:
        run_worker(args)
    else:
        run_orchestrator(args)


if __name__ == "__main__":
    main()
