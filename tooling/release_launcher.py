"""Frozen entry point; keep spawn handling ahead of every application import."""

if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support()

    import sys
    if "--dependency-self-check" in sys.argv[1:]:
        from release_dependency_check import main
        raise SystemExit(main())

    import runpy
    runpy.run_module("app", run_name="__main__")
