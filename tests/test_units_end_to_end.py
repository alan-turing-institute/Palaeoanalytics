"""
The results are in the unit they say they are in.

A drawing of known size, with a scale bar of known length, runs through the
whole ``pylithics`` command, as a user runs it. The CSV and the JSON must give
its sizes in millimetres when the row says ``scale_bar``, and in pixels when
it says ``pixels``. A refactor on 2026-03-22 left every calibrated CSV in
pixels while it said ``scale_bar``; the unit tests of the conversion passed,
because the conversion itself was correct. These tests check the numbers in
the files, so a change anywhere between the measurement and the file that
loses the conversion fails here.
"""

import json
import subprocess
import sys

import cv2
import numpy as np
import pandas as pd
import pytest

# The drawing: a rectangular face, drawn with a 6 px line. Its outer contour is
# FACE_LENGTH by FACE_WIDTH pixels. The scale bar is BAR_PX pixels long and
# stands for BAR_MM millimetres, so there are BAR_PX / BAR_MM pixels per mm.
FACE_LENGTH, FACE_WIDTH, LINE = 406, 206, 6
BAR_PX, BAR_MM = 500, 50
PX_PER_MM = BAR_PX / BAR_MM                      # 10
TOLERANCE = 0.03                                 # 3 percent: the contour's own pixel error


def _project(tmp_path, scale_value):
    """Write a project folder: one drawing, one scale image, meta_data.csv."""
    (tmp_path / "images").mkdir(parents=True)
    (tmp_path / "scales").mkdir()
    drawing = np.full((700, 600), 255, np.uint8)
    top, left = 147, 197
    cv2.rectangle(drawing, (left + LINE // 2, top + LINE // 2),
                  (left + FACE_WIDTH - LINE // 2 - 1, top + FACE_LENGTH - LINE // 2 - 1),
                  0, LINE)
    cv2.imwrite(str(tmp_path / "images" / "flake.png"), drawing)
    bar = np.full((80, BAR_PX + 40), 255, np.uint8)
    cv2.rectangle(bar, (20, 20), (20 + BAR_PX - 1, 20 + 39), 0, -1)
    cv2.imwrite(str(tmp_path / "scales" / "flake_scale.png"), bar)
    (tmp_path / "meta_data.csv").write_text(
        f"image_id,scale_id,scale\nflake.png,flake_scale.png,{scale_value}\n")
    return tmp_path


def _analyse(project):
    """Run the pylithics command on the project, as a user does; return the results folder."""
    command = [sys.executable, "-m", "pylithics.app", "--data_dir", str(project),
               "--meta_file", str(project / "meta_data.csv"), "--export_json",
               "--workers", "1", "--disable_arrow_detection"]
    done = subprocess.run(command, stdin=subprocess.DEVNULL, capture_output=True,
                          text=True, timeout=600)
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
    return project / "results"


def _dorsal(results):
    rows = pd.read_csv(results / "processed_metrics.csv")
    dorsal = rows[rows["surface_feature"] == "Dorsal"]
    assert len(dorsal) == 1, rows[["surface_type", "surface_feature"]].to_string()
    return dorsal.iloc[0]


def _json_dorsal(results):
    with open(results / "json" / "flake.json") as handle:
        document = json.load(handle)
    return document, next(s for s in document["surfaces"] if s.get("surface_type") == "Dorsal")


def _close(value, expected):
    return abs(float(value) - expected) <= TOLERANCE * expected


@pytest.mark.integration
class TestUnitsEndToEnd:

    def test_a_calibrated_run_writes_millimetres(self, tmp_path):
        results = _analyse(_project(tmp_path, BAR_MM))
        row = _dorsal(results)
        assert row["calibration_method"] == "scale_bar"
        assert _close(row["pixels_per_mm"], PX_PER_MM)
        assert _close(row["technical_length"], FACE_LENGTH / PX_PER_MM)    # 40.6 mm
        assert _close(row["technical_width"], FACE_WIDTH / PX_PER_MM)      # 20.6 mm
        assert _close(row["total_area"], FACE_LENGTH * FACE_WIDTH / PX_PER_MM ** 2)

    def test_the_json_agrees_with_the_csv(self, tmp_path):
        results = _analyse(_project(tmp_path, BAR_MM))
        row = _dorsal(results)
        _, surface = _json_dorsal(results)
        flat = json.dumps(surface)
        for key in ("technical_length", "technical_width"):
            assert f'"{key}": {round(float(row[key]), 2)}' in flat or \
                f'"{key}": {float(row[key])}' in flat, (key, row[key], flat[:400])

    def test_a_run_without_a_scale_writes_pixels(self, tmp_path):
        results = _analyse(_project(tmp_path, ""))
        row = _dorsal(results)
        assert row["calibration_method"] == "pixels"
        assert _close(row["technical_length"], FACE_LENGTH)
        assert _close(row["technical_width"], FACE_WIDTH)

    def test_the_unit_and_the_numbers_agree_on_every_size_column(self, tmp_path):
        """Every length column of a scale_bar row times pixels_per_mm gives the pixel run."""
        calibrated = _dorsal(_analyse(_project(tmp_path / "mm", BAR_MM)))
        in_pixels = _dorsal(_analyse(_project(tmp_path / "px", "")))
        for column in ("technical_length", "technical_width", "max_length", "max_width",
                       "perimeter"):
            expected = float(in_pixels[column]) / float(calibrated["pixels_per_mm"])
            assert _close(calibrated[column], expected), (column, calibrated[column], expected)
        expected_area = float(in_pixels["total_area"]) / float(calibrated["pixels_per_mm"]) ** 2
        assert _close(calibrated["total_area"], expected_area)
