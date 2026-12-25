"""Build the project site, one static page that holds docs/results.md, into _site."""

import argparse
import posixpath
import re
import shutil
import subprocess
from pathlib import Path

from markdown_it import MarkdownIt

ROOT = Path(__file__).resolve().parents[1]
BLOB = "https://github.com/T92T1914/quantized-decode-kernels/blob"
FIGURES = ("times-wide.svg", "times-narrow.svg")
STATIC = ("style.css", "appearance.js")
MARK = "<!-- results -->"
# How the figure is drawn is for someone working on the repository, not for a reader of the page.
DRAWING = re.compile(r" `scripts/draw_figure\.py` draws it.*?\n\n```\n.*?\n```\n", re.DOTALL)


def address(target, revision):
    """Where a link of docs/results.md leads from the published page."""
    if target.startswith(("https://", "#")):
        return target
    if target.removeprefix("figures/") in FIGURES:
        return target.removeprefix("figures/")
    path, mark, anchor = target.partition("#")
    return f"{BLOB}/{revision}/{posixpath.normpath(posixpath.join('docs', path))}{mark}{anchor}"


def render(markdown, revision):
    """The HTML of the results, with every heading one level down and every table able to scroll."""
    markdown, found = DRAWING.subn("\n", markdown)
    if found != 1:
        raise ValueError("docs/results.md no longer says how the figure is drawn where it did")
    html = MarkdownIt("commonmark", {"html": True}).enable("table").render(markdown)
    html = re.sub(r"(</?h)([1-5])>", lambda m: f"{m[1]}{int(m[2]) + 1}>", html)
    html = html.replace("<table>", '<div class="table" tabindex="0">\n<table>')
    html = html.replace("</table>", "</table>\n</div>")
    return re.sub(
        r'(href|src|srcset)="([^"]+)"', lambda m: f'{m[1]}="{address(m[2], revision)}"', html
    )


def build(output, revision, root=ROOT):
    page = (root / "site" / "index.html").read_text(encoding="utf-8")
    results = (root / "docs" / "results.md").read_text(encoding="utf-8")
    if page.count(MARK) != 1:
        raise ValueError(f"site/index.html must hold {MARK} once")
    output.mkdir(exist_ok=True)
    page = page.replace(MARK, render(results, revision))
    (output / "index.html").write_text(page, encoding="utf-8", newline="\n")
    for name in STATIC:
        shutil.copyfile(root / "site" / name, output / name)
    for name in FIGURES:
        shutil.copyfile(root / "docs" / "figures" / name, output / name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "_site")
    args = parser.parse_args()
    revision = subprocess.run(
        ["git", "-C", str(ROOT), "rev-parse", "HEAD"], check=True, capture_output=True, text=True
    ).stdout.strip()
    build(args.output, revision)
    print(f"built {args.output} at {revision}")


if __name__ == "__main__":
    main()
