#!/usr/bin/env python3
import html
import json
from pathlib import Path


OUT = Path(__file__).resolve().parents[1]
MANIFEST = OUT / "inputs" / "manifest_5s.json"
PAGE = OUT / "index.html"
WEB_FRAMES = OUT / "inputs" / "frames_1280x720"
LOCAL_PROMPT_FRAMES = OUT / "inputs" / "rolling_i2v_5s" / "16-9"


def rel(path):
    path = Path(path)
    resolved = path if path.is_absolute() else Path.cwd() / path
    try:
        return html.escape(str(resolved.relative_to(OUT)))
    except ValueError:
        return html.escape(str(resolved))


def find_sana():
    root = OUT / "raw" / "sana_5s" / "vis"
    mapping = {}
    for mp4 in sorted(root.glob("**/*.mp4")):
        prefix = mp4.name.split(".", 1)[0]
        if prefix.isdigit():
            mapping[int(prefix) + 1] = mp4
    return mapping


def find_indexed(folder):
    mapping = {}
    for mp4 in sorted(folder.glob("*.mp4")):
        first = mp4.name.split("-", 1)[0]
        if first.isdigit():
            mapping[int(first) + 1] = mp4
        else:
            stem = mp4.stem
            if stem.startswith("prompt") and stem[6:8].isdigit():
                mapping[int(stem[6:8])] = mp4
    return mapping


def video_cell(path):
    if path is None or not path.exists():
        return '<div class="missing">pending / failed</div>'
    return f'<video controls preload="metadata" src="{rel(path)}"></video>'


def web_frame(path):
    local = LOCAL_PROMPT_FRAMES / Path(path).name
    if local.exists():
        return local

    src = Path(path).resolve()
    WEB_FRAMES.mkdir(parents=True, exist_ok=True)
    dst = WEB_FRAMES / src.name
    if dst.is_symlink() and dst.resolve() == src:
        return dst
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    dst.symlink_to(src)
    return dst


def main():
    items = json.loads(MANIFEST.read_text(encoding="utf-8"))
    models = {
        "SANA-Video 2B 480p TI2V/I2V": find_sana(),
        "Rolling Forcing T2V": find_indexed(OUT / "raw" / "rollingforcing_5s"),
        "Wan2.2 TI2V-5B": find_indexed(OUT / "raw" / "wan2.2_ti2v_5s"),
        "Wan2.1 T2V-1.3B": find_indexed(OUT / "raw" / "wan2.1_t2v_1.3b_5s"),
        "Wan2.1 T2V-14B": find_indexed(OUT / "raw" / "wan2.1_t2v_14b_5s"),
        "Wan2.1 I2V-14B-720P": find_indexed(OUT / "raw" / "wan2.1_i2v_14b_720p_5s"),
    }
    rows = []
    for item in items:
        pid = int(item["id"])
        cells = "\n".join(
            f'<div class="video-cell"><div class="model">{html.escape(name)}</div>{video_cell(paths.get(pid))}</div>'
            for name, paths in models.items()
        )
        rows.append(
            f"""
            <section class="case" id="prompt{pid:02d}">
              <header>
                <img src="{rel(web_frame(item['image']))}" alt="first frame prompt {pid:02d}">
                <div>
                  <h2>{pid:02d} · {html.escape(item['category'])}</h2>
                  <p>{html.escape(item['prompt'])}</p>
                </div>
              </header>
              <div class="video-grid">
                {cells}
              </div>
            </section>
            """
        )

    style = """
    :root { color-scheme: light; font-family: Inter, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; }
    body { margin: 0; background: #f5f7fa; color: #17202a; }
    .wrap { max-width: 2200px; margin: 0 auto; padding: 28px; }
    h1 { font-size: 28px; margin: 0 0 8px; letter-spacing: 0; }
    .sub { margin: 0 0 24px; color: #4f5b66; line-height: 1.5; }
    .case { background: #fff; border: 1px solid #dbe1e8; border-radius: 8px; margin: 18px 0; overflow: hidden; }
    header { display: grid; grid-template-columns: 240px 1fr; gap: 18px; padding: 16px; align-items: start; border-bottom: 1px solid #e3e8ef; }
    header img { width: 240px; aspect-ratio: 16 / 9; object-fit: cover; border-radius: 6px; border: 1px solid #d7dde5; }
    h2 { font-size: 18px; margin: 0 0 8px; letter-spacing: 0; }
    p { margin: 0; line-height: 1.45; font-size: 13px; color: #344054; }
    .video-grid { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); }
    .video-cell { min-width: 0; padding: 14px; border-right: 1px solid #e3e8ef; border-bottom: 1px solid #e3e8ef; }
    .video-cell:nth-child(3n) { border-right: 0; }
    .video-cell:nth-last-child(-n+3) { border-bottom: 0; }
    .model { font-size: 13px; font-weight: 650; margin-bottom: 8px; color: #1f2937; }
    video { width: 100%; aspect-ratio: 16 / 9; background: #111827; border-radius: 6px; display: block; }
    .missing { height: 180px; display: grid; place-items: center; border: 1px dashed #aab4c0; border-radius: 6px; color: #697586; background: #f8fafc; font-size: 13px; }
    @media (max-width: 900px) {
      .wrap { padding: 14px; }
      header { grid-template-columns: 1fr; }
      header img { width: 100%; }
      .video-grid { grid-template-columns: 1fr; }
      .video-cell { border-right: 0; }
      .video-cell:nth-last-child(-n+3) { border-bottom: 1px solid #e3e8ef; }
      .video-cell:last-child { border-bottom: 0; }
    }
    """
    html_doc = f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Long Range Bench 5s Inference Gallery</title>
  <style>{style}</style>
</head>
<body>
  <main class="wrap">
    <h1>Long Range Bench · 5s Inference Gallery</h1>
    <p class="sub">14 prompts from <code>long_range_bench</code>. Each row shows the source first frame and generated videos from SANA, Rolling Forcing, Wan2.2, and Wan2.1.</p>
    {''.join(rows)}
  </main>
</body>
</html>
"""
    PAGE.write_text(html_doc, encoding="utf-8")
    print(PAGE)


if __name__ == "__main__":
    main()
