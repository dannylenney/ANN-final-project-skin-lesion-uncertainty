"""Tests for src/runs.py (per-run output folders)."""

import json
from datetime import datetime, timezone

import pytest

from src.runs import RUN_SUBDIRS, make_run_dir, write_run_info

NOW = datetime(2026, 12, 4, 21, 5, tzinfo=timezone.utc)
SHA = "e498483f00d1a2b3c4d5e6f708192a3b4c5d6e7f"


def test_make_run_dir_name_and_subfolders(tmp_path):
    run_dir = make_run_dir(tmp_path, "scratch_cnn", SHA, now=NOW)
    assert run_dir == tmp_path / "runs" / "scratch_cnn_20261204-2105_e498483"
    assert sorted(p.name for p in run_dir.iterdir()) == sorted(RUN_SUBDIRS)


def test_default_subfolders_unchanged(tmp_path):
    # Notebooks 02 and 03 rely on this default layout.
    assert RUN_SUBDIRS == ("predictions", "models", "histories", "figures")
    run_dir = make_run_dir(tmp_path, "imagenet_cnn", SHA, now=NOW)
    assert sorted(p.name for p in run_dir.iterdir()) == ["figures", "histories", "models", "predictions"]


def test_custom_subfolders(tmp_path):
    run_dir = make_run_dir(tmp_path, "grad_cam", SHA, now=NOW, subdirs=("heatmaps", "figures"))
    assert sorted(p.name for p in run_dir.iterdir()) == ["figures", "heatmaps"]


def test_make_run_dir_refuses_existing_folder(tmp_path):
    run_dir = make_run_dir(tmp_path, "scratch_cnn", SHA, now=NOW)
    (run_dir / "predictions" / "keep.csv").write_text("earlier run")
    with pytest.raises(FileExistsError):
        make_run_dir(tmp_path, "scratch_cnn", SHA, now=NOW)
    assert (run_dir / "predictions" / "keep.csv").read_text() == "earlier run"


def test_write_run_info(tmp_path):
    path = write_run_info(tmp_path, model="scratch_cnn", commit=SHA, lr=0.0003, patience=10, seeds=[0, 1, 2])
    info = json.loads(path.read_text())
    assert info["commit"] == SHA and info["lr"] == 0.0003 and info["seeds"] == [0, 1, 2]
    assert info["date"].startswith("20")
    with pytest.raises(FileExistsError):
        write_run_info(tmp_path, model="scratch_cnn")
