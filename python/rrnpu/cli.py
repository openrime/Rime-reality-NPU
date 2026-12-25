"""Primary `rrnpu` command-line interface (100% dual-track compatible with `opennpu`)."""
from __future__ import annotations

from opennpu.cli import main as _opennpu_main, parser as _opennpu_parser


def parser():
    return _opennpu_parser(prog="rrnpu")


def main(argv=None) -> int:
    return _opennpu_main(argv, prog="rrnpu")


if __name__ == "__main__":
    raise SystemExit(main())
