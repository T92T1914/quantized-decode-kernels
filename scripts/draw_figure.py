"""Draws the figure of measured against predicted time from the records in results/.

python scripts/draw_figure.py --fonts <folder of the static faces of Inter 4.001>

The figure is black with white lettering, gray for the rest and no hue. It is written
to docs/figures as SVG and PNG, wide and narrow, with a receipt of what went into it. Drawing needs
matplotlib. Reading the records does not.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path

from quantized_decode_kernels.report import MISS, kernel_timings, ratio_points, step_timings

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "figures"
RECEIPT = OUT / "times.json"
KERNELS = "results/kernels-20261224.json"
DECODE = "results/decode-20261224.json"
PERPLEXITY = "results/perplexity-20261224.json"
SOURCES = (
    KERNELS,
    DECODE,
    PERPLEXITY,
    "results/bandwidth-20261224.json",
    "scripts/draw_figure.py",
    "src/quantized_decode_kernels/report.py",
)
FONTS = {
    "Inter-Regular.ttf": "40d692fce188e4471e2b3cba937be967878f631ad3ebbbdcd587687c7ebe0c82",
    "Inter-SemiBold.ttf": "78a843fade9d4612a5567302fb595b56976eb5fcebf4fea5a5912d638bafcde3",
    "Inter-Bold.ttf": "288316099b1e0a47a4716d159098005eef7c0066921f34e3200393dbdb01947f",
}

CANVAS, TEXT, MUTED, DIVIDER, CONTROL, BORDER = (
    "#000000",
    "#ffffff",
    "#cccccc",
    "#505050",
    "#151515",
    "#999999",
)
LOWEST, HIGHEST = 0.7, 22.0
TICKS = (1, 2, 4, 8, 16)

TITLE = "Predicted against measured time"
CALL_KEY = "one kernel call"
STEP_KEY = "one decode step"
EDITIONS = {
    "wide": {
        "width": 1800,
        "margin": 72,
        "labels": 390,
        "size": 30,
        "title": [TITLE],
        "subtitle": ["Medians on one RTX 4090 under Windows, December 24, 2026"],
        "key_step": (470, 0),
        "axis": ["Measured over predicted, log scale"],
        "footer": [
            "Gray band: within 25 percent of the prediction. A mark outside it is a miss.",
            "The results page gives the reason for a miss or says it is not explained.",
            "Perplexity is the quality cost. Lower is better.",
        ],
    },
    "narrow": {
        "width": 960,
        "margin": 48,
        "labels": 390,
        "size": 33,
        "title": ["Predicted against", "measured time"],
        "subtitle": ["Medians on one RTX 4090 under", "Windows, December 24, 2026"],
        "key_step": (0, 1),
        "axis": ["Measured over", "predicted, log scale"],
        "footer": [
            "Gray band: within 25 percent of the",
            "prediction. A mark outside it is a miss.",
            "The results page gives the reason for",
            "a miss or says it is not explained.",
            "Perplexity is the quality cost.",
            "Lower is better.",
        ],
    },
}


def digest(path: Path) -> str:
    """SHA-256 of a file. A text file is hashed with LF line ends, whatever the checkout wrote."""
    data = path.read_bytes()
    if path.suffix != ".png":
        data = data.replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def figure_data() -> list[dict]:
    """What each row of the figure holds: the path, its perplexity and its ratios."""

    def read(name):
        return json.loads((ROOT / name).read_text(encoding="utf-8"))

    kernels, decode = read(KERNELS), read(DECODE)
    calibration = read(f"results/{kernels['calibration']}")
    points = ratio_points(
        kernel_timings(kernels, calibration), step_timings(decode, calibration)
    )
    quality = {s["path"]: s["perplexity"] for s in read(PERPLEXITY)["scores"]}
    return [
        {
            "path": path,
            "perplexity": round(quality[path], 3),
            **{kind: [round(r, 4) for r in ratios] for kind, ratios in kinds.items()},
        }
        for path, kinds in points.items()
    ]


def draw(edition: dict, rows: list[dict], fonts: Path):
    """The figure of one edition. Positions are in pixels from the top left corner."""
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot
    from matplotlib.font_manager import FontProperties
    from matplotlib.lines import Line2D
    from matplotlib.patches import Rectangle

    width, margin, size = edition["width"], edition["margin"], edition["size"]
    line = round(size * 100 / 72 * 1.3)
    row_height = max(130, 2 * line + 24)
    title_extra = 72 * (len(edition["title"]) - 1)
    head = margin + 70 + title_extra + line * (len(edition["subtitle"]) + 2 + edition["key_step"][1])
    top = head + 20
    bottom = top + row_height * len(rows)
    foot = bottom + line * (1 + len(edition["axis"])) + 40
    height = foot + line * len(edition["footer"]) + 49
    left, right = margin + edition["labels"], width - margin - 30

    figure = pyplot.figure(figsize=(width / 100, height / 100), dpi=100, facecolor=CANVAS)
    axes = figure.add_axes((0, 0, 1, 1))
    axes.set_xlim(0, width)
    axes.set_ylim(height, 0)
    axes.set_axis_off()

    def points(pixels):
        return pixels * 72 / 100

    def write(x, y, words, face="Regular", color=TEXT, at=size, align="left"):
        font = FontProperties(fname=fonts / f"Inter-{face}.ttf", size=at)
        axes.text(x, y, words, fontproperties=font, color=color, ha=align, va="center")

    def stroke(x0, y0, x1, y1, color, pixels, dashes=None):
        item = Line2D([x0, x1], [y0, y1], color=color, linewidth=points(pixels))
        if dashes:
            item.set_dashes(dashes)
        axes.add_line(item)

    def mark(x, y, kind):
        style = (
            {"marker": "o", "markersize": points(15), "markerfacecolor": TEXT}
            if kind == "calls"
            else {"marker": "s", "markersize": points(18), "markerfacecolor": "none"}
        )
        axes.add_line(
            Line2D([x], [y], color=TEXT, linestyle="none", markeredgewidth=points(3), **style)
        )

    def across(ratio):
        if not LOWEST <= ratio <= HIGHEST:
            raise ValueError(f"the ratio {ratio} is outside the axis")
        return left + (right - left) * math.log(ratio / LOWEST) / math.log(HIGHEST / LOWEST)

    for n, words in enumerate(edition["title"]):
        write(margin, margin + 10 + 72 * n, words, "Bold", at=40)
    y = margin + 72 + title_extra
    for words in edition["subtitle"]:
        write(margin, y, words, color=MUTED)
        y += line
    y += line // 3
    mark(margin + 10, y, "calls")
    write(margin + 34, y, CALL_KEY)
    across_by, down_by = edition["key_step"]
    mark(margin + 10 + across_by, y + line * down_by, "steps")
    write(margin + 34 + across_by, y + line * down_by, STEP_KEY)

    band = across(1 - MISS), across(1 + MISS)
    axes.add_patch(
        Rectangle((band[0], top), band[1] - band[0], bottom - top, color=CONTROL, linewidth=0)
    )
    for edge in band:
        stroke(edge, top, edge, bottom, BORDER, 1, (4, 4))
    for tick in TICKS:
        stroke(across(tick), top, across(tick), bottom, BORDER if tick == 1 else DIVIDER, 2 if tick == 1 else 1)
        write(across(tick), bottom + 34, str(tick), align="center")
    for n, words in enumerate(edition["axis"], start=1):
        write((left + right) / 2, bottom + 34 + line * n, words, color=MUTED, align="center")

    labels = []
    for i, row in enumerate(rows):
        start = top + i * row_height
        middle = start + row_height / 2
        stroke(margin, start, width - margin, start, DIVIDER, 1)
        first_label = len(axes.texts)
        write(margin, middle - line / 2, row["path"], "SemiBold")
        write(margin, middle + line / 2, f"perplexity {row['perplexity']:.3f}", color=MUTED)
        labels += axes.texts[first_label:]
        # Three layer shapes, five batch sizes each, on three lines. The decode steps lie below.
        for n, ratio in enumerate(row["calls"]):
            mark(across(ratio), start + 24 + 24 * (n // 5), "calls")
        for ratio in row["steps"]:
            mark(across(ratio), start + row_height - 28, "steps")
    stroke(margin, bottom, width - margin, bottom, BORDER, 2)

    y = foot
    for words in edition["footer"]:
        write(margin, y, words, "SemiBold", color=MUTED)
        y += line

    figure.canvas.draw()
    for text in axes.texts:
        box = text.get_window_extent()
        if box.x0 < 12 or box.x1 > width - 12 or box.y0 < 12 or box.y1 > height - 12:
            raise ValueError(f"a label leaves the canvas: {text.get_text()}")
    for text in labels:
        if text.get_window_extent().x1 > band[0] - 8:
            raise ValueError(f"a row label reaches the plot: {text.get_text()}")
    return figure


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--fonts", type=Path, required=True, help="folder of the Inter faces")
    fonts = parser.parse_args().fonts
    for name, expected in FONTS.items():
        if digest_of_bytes(fonts / name) != expected:
            raise SystemExit(f"{name} is not the expected face")

    import matplotlib

    rows = figure_data()
    OUT.mkdir(parents=True, exist_ok=True)
    outputs = []
    with matplotlib.rc_context({"svg.fonttype": "path", "svg.hashsalt": "times"}):
        for name, edition in EDITIONS.items():
            figure = draw(edition, rows, fonts)
            for suffix, metadata in (("svg", {"Date": None, "Title": TITLE}), ("png", None)):
                file = OUT / f"times-{name}.{suffix}"
                figure.savefig(file, facecolor=CANVAS, metadata=metadata)
                outputs.append(file)
    receipt = {
        "matplotlib": matplotlib.__version__,
        "fonts": FONTS,
        "sources": {name: digest(ROOT / name) for name in SOURCES},
        "outputs": {file.name: digest(file) for file in outputs},
        "rows": rows,
    }
    RECEIPT.write_text(json.dumps(receipt, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {len(outputs)} files and {RECEIPT.name} to {OUT}")


def digest_of_bytes(path: Path) -> str:
    """SHA-256 of a binary file as it is."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


if __name__ == "__main__":
    main()
