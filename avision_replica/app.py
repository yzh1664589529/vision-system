"""Portable Qt application and command-line diagnostics entry point."""

from pathlib import Path
import sys

# Keep optional development dependencies inside this project.
if not getattr(sys, "frozen", False):
    source_root = Path(__file__).resolve().parent.parent
    dependencies = source_root / "工具" / "python-deps"
    if not dependencies.is_dir():
        dependencies = Path(__file__).resolve().parents[2] / "工具" / "python-deps"
    if dependencies.is_dir():
        sys.path.insert(0, str(dependencies))

if __name__ == "__main__":
    from multiprocessing import freeze_support
    freeze_support()
    from replica_cli import main
    raise SystemExit(main())
