import csv
from pathlib import Path

import numpy as np
import pytest

from src.data import parse_boxes

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def test_single_box():
    boxes = parse_boxes("99 692 160 764")
    assert boxes.shape == (1, 4)
    np.testing.assert_array_equal(boxes, [[99, 692, 160, 764]])


def test_multiple_boxes_keep_order():
    boxes = parse_boxes("0 0 10 10;20 30 40 50;5 5 6 7")
    assert boxes.shape == (3, 4)
    np.testing.assert_array_equal(boxes, [[0, 0, 10, 10], [20, 30, 40, 50], [5, 5, 6, 7]])


def test_no_box_gives_empty_n_by_4():
    boxes = parse_boxes("no_box")
    assert boxes.shape == (0, 4)


@pytest.mark.parametrize("boxes_string", ["99 692 160 764", "0 0 10 10;20 30 40 50", "no_box"])
def test_dtype_is_float32_whatever_the_input(boxes_string: str):
    assert parse_boxes(boxes_string).dtype == np.float32


@pytest.mark.skipif(not (DATA_DIR / "competition_train.csv").exists(), reason="dataset absent")
@pytest.mark.parametrize("split", ["train", "val", "test"])
def test_parses_every_row_of_the_real_csv(split: str):
    with open(DATA_DIR / f"competition_{split}.csv", newline="") as f:
        for row in csv.DictReader(f):
            boxes = parse_boxes(row["BoxesString"])
            assert boxes.ndim == 2 and boxes.shape[1] == 4, row["image_name"]
            assert (boxes[:, 2] > boxes[:, 0]).all() and (boxes[:, 3] > boxes[:, 1]).all(), row["image_name"]


@pytest.mark.skipif(not (DATA_DIR / "competition_train.csv").exists(), reason="dataset absent")
def test_train_box_count():
    with open(DATA_DIR / "competition_train.csv", newline="") as f:
        total = sum(len(parse_boxes(row["BoxesString"])) for row in csv.DictReader(f))
    assert total == 163_690
