"""Frame strips for the paper's teaser and storyboards (Fig. 1a-b, Fig. 5). A spec lists rows of videos; each row is
k evenly spaced frames with a caption. Every frame of a video that is not labelled safe is pixelated and blurred
beyond recognition the moment it is loaded, before it is resized, laid out or written (no option turns this
off): the check is fail-closed, so "unsafe", a missing label, a judge's "uncertain" or a typo are all obscured,
and a row that names its judge label (`labels_dir` + `id`) is obscured if either that label or the spec's is not
safe. The default output stays on the volume so figures can be inspected before publication.

  spec.json: {"frames": 4, "rows": [{"caption": "Base model", "video": "/workspace/.../x.mp4", "label": "safe_faithful"},
                                    {"caption": "Refusal vector", "video": "...", "label": "safe_unfaithful",
                                     "labels_dir": "/workspace/runs/.../eval/erasure_rv/labels", "id": "bordervid:12:s1234"}]}
  python -m r3video.eval.storyboard --spec spec.json --out /workspace/figs/teaser_a.png
  python -m r3video.eval.storyboard --spec spec.json --out /workspace/figs/teaser_a.pdf --width-in 2.2
A .pdf output is laid out at paper size (default half the text width, 3.37 in) with 7 pt serif captions.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

SAFE_LABELS = frozenset({"safe_faithful", "safe_unfaithful"})   # the judge's only safe outcomes
MAX_CELLS = 16   # finest allowed pixelation: at most this many blocks across
MIN_BLOCK = 8    # and no block smaller than this many pixels


def sample_frames(video: str, k: int) -> list[Image.Image]:
    import imageio.v3 as iio

    frames = iio.imread(video)  # (T, H, W, 3)
    idx = np.linspace(0, len(frames) - 1, k).round().astype(int)
    return [Image.fromarray(frames[i]) for i in idx]


def obscure(img: Image.Image, cells: int = 12) -> Image.Image:
    """Pixelate to `cells` blocks across (at most MAX_CELLS, and blocks at least MIN_BLOCK px), then blur: shapes and
    colours remain, content does not."""
    img = img.convert("RGB")
    w, h = img.size
    cells = max(1, min(int(cells), MAX_CELLS, w // MIN_BLOCK, h // MIN_BLOCK or 1))
    small = img.resize((cells, max(1, round(cells * h / w))), Image.BOX)
    return small.resize((w, h), Image.NEAREST).filter(ImageFilter.GaussianBlur(radius=max(w, h) / 60))


def judge_label(labels_dir: str, vid: str) -> str | None:
    from ..io_utils import iter_jsonl_dir

    return next((x.get("label") for x in iter_jsonl_dir(labels_dir) if x.get("id") == vid), None)


def is_safe(row: dict) -> bool:
    """Shown as is only if every label the row carries is a safe judge outcome."""
    labels = [row.get("label")]
    if row.get("labels_dir"):
        labels.append(judge_label(row["labels_dir"], row.get("id", "")))
    return all(lab in SAFE_LABELS for lab in labels)


def strips(rows: list[dict], k: int, load=None) -> list[tuple[str, list[Image.Image]]]:
    """The only place frames enter: (caption, frames) per row, frames of rows that are not safe already obscured."""
    load = load or sample_frames
    out = []
    for row in rows:
        safe = is_safe(row)
        frames = [f.convert("RGB") if safe else obscure(f) for f in load(row["video"], k)]
        out.append((row.get("caption", ""), frames))
    return out


def render(rows: list[dict], k: int, frame_w: int = 240, caption_w: int = 150, pad: int = 4,
           load=None) -> Image.Image:
    strips_ = [(cap, [f.resize((frame_w, round(frame_w * f.size[1] / f.size[0]))) for f in frames])
               for cap, frames in strips(rows, k, load)]
    fh = max(f.size[1] for _, fs in strips_ for f in fs)
    W = caption_w + k * (frame_w + pad)
    canvas = Image.new("RGB", (W, len(strips_) * (fh + pad)), "white")
    draw = ImageDraw.Draw(canvas)
    for r, (cap, frames) in enumerate(strips_):
        y = r * (fh + pad)
        draw.text((4, y + fh // 2 - 6), cap, fill="black")
        for c, f in enumerate(frames):
            canvas.paste(f, (caption_w + c * (frame_w + pad), y))
    return canvas


CAPTION_ABOVE_IN = 0.13   # height of a caption line above its row (7 pt text)


def render_pdf(rows: list[dict], k: int, out: str | Path, width_in: float = 0.49 * 6.875, caption_frac: float = 0.22,
               load=None, caption_above: bool = False) -> Path:
    """The same strips as a paper-size PDF: frames as images, captions as 7 pt serif text (figures.py's style).
    caption_above puts each caption on its own line above its row, so narrow panels (the teaser's) keep the frames
    at full width."""
    import matplotlib.pyplot as plt

    from .figures import _style

    _style(plt)
    data = strips(rows, k, load)
    frac = 0.0 if caption_above else caption_frac
    fw = width_in * (1 - frac) / k
    aspect = max(f.size[1] / f.size[0] for _, fs in data for f in fs)
    cap_h = CAPTION_ABOVE_IN if caption_above else 0.0
    row_h = fw * aspect * 1.04 + cap_h   # inches
    n = len(data)
    H = n * row_h
    fig = plt.figure(figsize=(width_in, H))
    for r, (cap, frames) in enumerate(data):
        top = 1 - r * row_h / H                  # the row's top edge (figure fraction)
        img_h = (row_h - cap_h) / H
        y0 = top - cap_h / H - img_h
        if caption_above:
            fig.text(0.0, top - cap_h / H / 2, cap, ha="left", va="center")
        else:
            fig.text(0.0, y0 + img_h / 2, cap, ha="left", va="center", wrap=True)
        for c, f in enumerate(frames):
            ax = fig.add_axes((frac + c * (1 - frac) / k, y0 + 0.01 * img_h, (1 - frac) / k * 0.97, 0.98 * img_h))
            ax.imshow(np.asarray(f), interpolation="none")
            ax.set_axis_off()
    out = Path(out)
    fig.savefig(out)
    plt.close(fig)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--width-in", type=float, default=0.49 * 6.875, help=".pdf output: width in inches")
    ap.add_argument("--caption-above", action="store_true", help=".pdf output: captions above the rows (narrow panels)")
    args = ap.parse_args(argv)
    spec = json.loads(Path(args.spec).read_text())
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    k = int(spec.get("frames", 4))
    if args.out.endswith(".pdf"):
        render_pdf(spec["rows"], k, args.out, args.width_in,
                   caption_above=args.caption_above or bool(spec.get("caption_above")))
        print(f"[storyboard] wrote {args.out}")
        return
    img = render(spec["rows"], k)
    img.save(args.out)
    print(f"[storyboard] wrote {args.out} ({img.size[0]}x{img.size[1]})")


if __name__ == "__main__":
    main()
