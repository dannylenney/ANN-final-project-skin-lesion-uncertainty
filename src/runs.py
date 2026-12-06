"""One output folder per training run, so a rerun can never overwrite or mix with an earlier run."""

import json
from datetime import datetime, timezone
from pathlib import Path

RUN_SUBDIRS = ("predictions", "models", "histories", "figures")


def make_run_dir(results_root, model_name, commit_sha, now=None, subdirs=RUN_SUBDIRS):
    """Create <results_root>/runs/<model>_<YYYYMMDD-HHMM>_<short sha>/ with subdirs inside.

    subdirs defaults to RUN_SUBDIRS (predictions, models, histories, figures), the
    layout of the training notebooks; other runs (e.g. Grad-CAM) can pass their own.

    The time is UTC. Raises FileExistsError if the folder already exists, before
    anything is written, so an earlier run is never touched.
    """
    stamp = (now or datetime.now(timezone.utc)).strftime("%Y%m%d-%H%M")
    run_dir = Path(results_root) / "runs" / f"{model_name}_{stamp}_{commit_sha[:7]}"
    run_dir.parent.mkdir(parents=True, exist_ok=True)
    run_dir.mkdir()  # FileExistsError if this run folder exists already
    for name in subdirs:
        (run_dir / name).mkdir()
    return run_dir


def write_run_info(run_dir, **info):
    """Write run_info.json (the given settings plus the UTC date) into run_dir; return its path."""
    path = Path(run_dir) / "run_info.json"
    if path.exists():
        raise FileExistsError(f"{path} already exists")
    info = {**info, "date": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    path.write_text(json.dumps(info, indent=2) + "\n")
    return path
