import importlib.util
import posixpath
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("build_site", ROOT / "tools" / "build_site.py")
build_site = importlib.util.module_from_spec(spec)
spec.loader.exec_module(build_site)


def built(tmp_path):
    build_site.build(tmp_path / "_site", "a" * 40)
    return (tmp_path / "_site" / "index.html").read_text(encoding="utf-8")


def test_the_site_names_the_project_and_says_what_it_is_before_any_control(tmp_path):
    page = built(tmp_path)
    assert "<title>Quantized decode kernels | Trinidy Farris</title>" in page
    first = page.index("<h1>Quantized decode kernels</h1>")
    assert first < page.index('class="lead"') < page.index("<nav") < page.index("<select")


def test_the_site_holds_every_table_of_the_results_page(tmp_path):
    page = built(tmp_path)
    source = (ROOT / "docs" / "results.md").read_text(encoding="utf-8")
    rows = [line for line in source.splitlines() if line.startswith("|") and "---" not in line]
    assert rows
    assert page.count("<tr>") == len(rows)
    assert page.count("<table>") == page.count('<div class="table" tabindex="0">')
    assert page.count("<h1") == 1


def test_every_local_reference_of_the_site_is_published_or_in_the_tree(tmp_path):
    page = built(tmp_path)
    for target in re.findall(r'(?:href|src|srcset)="([^"]+)"', page):
        if target.startswith(f"{build_site.BLOB}/{'a' * 40}/"):
            path = target.split("a" * 40 + "/")[1].partition("#")[0]
            assert (ROOT / posixpath.normpath(path)).is_file(), target
        elif not target.startswith(("https://", "data:", "#")):
            assert (tmp_path / "_site" / target).is_file(), target


def test_the_site_leaves_out_how_the_figure_is_drawn(tmp_path):
    page = built(tmp_path)
    assert "draw_figure" not in page
    assert "--fonts" not in page
    assert "divided by its prediction" in page
