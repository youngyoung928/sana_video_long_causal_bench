#!/usr/bin/env python3
import json
import shutil
from pathlib import Path


ROOT = Path("/mnt2/users/yuyang/wm_workspace")
BENCH = ROOT / "long_range_bench"
OUT = ROOT / "long_range_bench_results"
PROMPT_JSON = BENCH / "prompts" / "causal_pilot_prompts_5s.json"
FRAME_DIR = BENCH / "images" / "frames_1280x720"


def load_items():
    data = json.loads(PROMPT_JSON.read_text(encoding="utf-8"))
    return data["categories"]["causal_pilot"]


def image_for_item(item):
    return FRAME_DIR / f"prompt{int(item['id']):02d}_frame0.jpg"


def main():
    inputs = OUT / "inputs"
    configs = OUT / "configs"
    rf_data = inputs / "rolling_i2v_5s"
    rf_images = rf_data / "16-9"
    inputs.mkdir(parents=True, exist_ok=True)
    configs.mkdir(parents=True, exist_ok=True)
    rf_images.mkdir(parents=True, exist_ok=True)

    items = load_items()
    manifest = []
    sana_lines = []
    rf_meta = []
    rolling_t2v_lines = []

    for item in items:
        pid = int(item["id"])
        image_path = image_for_item(item)
        if not image_path.exists():
            raise FileNotFoundError(image_path)
        file_name = f"prompt{pid:02d}_frame0.jpg"
        shutil.copy2(image_path, rf_images / file_name)
        prompt = item["prompt"].strip()
        sana_lines.append(f"{prompt}<image>{image_path}--ar 9:16")
        rolling_t2v_lines.append(prompt)
        rf_meta.append(
            {
                "file_name": file_name,
                "caption": prompt,
                "target_crop": {
                    "target_bbox": [0, 0, 1280, 720],
                    "target_ratio": "16-9",
                },
                "type": "long_range_bench",
                "origin_width": 1280,
                "origin_height": 720,
            }
        )
        manifest.append(
            {
                "id": pid,
                "action": item["action"],
                "object": item["object"],
                "category": item["category"],
                "prompt": prompt,
                "image": str(image_path),
            }
        )

    (inputs / "sana_i2v_prompts_5s.txt").write_text("\n".join(sana_lines) + "\n", encoding="utf-8")
    (inputs / "rolling_t2v_prompts_5s.txt").write_text("\n".join(rolling_t2v_lines) + "\n", encoding="utf-8")
    (rf_data / "target_crop_info_16-9.json").write_text(json.dumps(rf_meta, ensure_ascii=False, indent=2), encoding="utf-8")
    (inputs / "manifest_5s.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    sana_src = ROOT / "sana" / "configs" / "sana_video_config" / "Sana_2000M_480px_AdamW_fsdp.yaml"
    sana_cfg = sana_src.read_text(encoding="utf-8")
    sana_cfg = sana_cfg.replace(
        "/mnt/users/yuyang/wm_workspace/Sana/sana_models/SANA/SANA-Video_2B_480p/vae/Wan2.1_VAE.pth",
        "/mnt2/users/yuyang/wm_workspace/sana/sana_models/SANA/SANA-Video_2B_480p/vae/Wan2.1_VAE.pth",
    )
    (configs / "Sana_2000M_480px_AdamW_fsdp_local.yaml").write_text(sana_cfg, encoding="utf-8")

    rf_src = ROOT / "rollingforcing" / "configs" / "rolling_forcing_dmd.yaml"
    rf_cfg = rf_src.read_text(encoding="utf-8")
    if "independent_first_frame:" not in rf_cfg:
        rf_cfg += "\nindependent_first_frame: true\n"
    else:
        lines = []
        for line in rf_cfg.splitlines():
            if line.startswith("independent_first_frame:"):
                lines.append("independent_first_frame: true")
            else:
                lines.append(line)
        rf_cfg = "\n".join(lines) + "\n"
    if "i2v:" not in rf_cfg:
        rf_cfg += "i2v: true\n"
    (configs / "rolling_forcing_dmd_i2v.yaml").write_text(rf_cfg, encoding="utf-8")

    print(f"Wrote {len(items)} 5s benchmark items under {OUT}")


if __name__ == "__main__":
    main()
