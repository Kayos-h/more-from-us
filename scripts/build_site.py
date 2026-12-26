"""Copy the Humanizer app UI into ``site/humanizer/index.html``.

Source of truth: ``web/index.html``. Run after editing it, before deploying.
"""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    src = ROOT / "web" / "index.html"
    dst = ROOT / "site" / "humanizer" / "index.html"
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
    print(f"copied {src.relative_to(ROOT)} -> {dst.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
