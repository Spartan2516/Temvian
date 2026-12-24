"""Builds the project site: a short landing page plus the live demonstration report.

Usage: python site/build.py OUTPUT_DIRECTORY

The demo runs during the build, so every number on the page is measured rather than typed in.
"""

from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

from temvian import __version__
from temvian.demo import run_demo


def main(out: Path) -> None:
    with tempfile.TemporaryDirectory() as name:
        outcome = run_demo(Path(name))
        (out / "demo").mkdir(parents=True, exist_ok=True)
        shutil.copyfile(outcome["paths"]["report"], out / "demo" / "index.html")
    scores = {r["key"]: r["metrics"]["roc_auc"] for r in outcome["comparison"]["runs"]}
    totals = outcome["result"].summary["totals"]
    page = Path(__file__).with_name("index.html").read_text(encoding="utf-8")
    for key, value in {
        "VERSION": __version__,
        "OFFLINE": f"{scores['leaky_offline']:.2f}",
        "LIVE": f"{scores['leaky_live']:.2f}",
        "CORRECT": f"{scores['correct']:.2f}",
        "PREDICTIONS": f"{totals['predictions']:,}",
        "CONFIRMED": f"{totals['confirmed']:,}",
    }.items():
        page = page.replace(f"[[{key}]]", value)
    if "[[" in page:
        raise SystemExit("the landing page still has unfilled placeholders")
    (out / "index.html").write_text(page, encoding="utf-8", newline="\n")
    print(f"Built {out / 'index.html'}")


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "_site"))
