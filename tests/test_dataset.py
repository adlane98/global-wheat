import csv
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image
from torch.utils.data import DataLoader

from src.data import WheatDataset, collate_fn

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
CSV_PATH = DATA_DIR / "competition_test.csv"
IMAGE_DIR = DATA_DIR / "images"

pytestmark = pytest.mark.skipif(not CSV_PATH.exists(), reason="dataset absent")


@pytest.fixture(scope="module")
def dataset() -> WheatDataset:
    return WheatDataset(CSV_PATH, IMAGE_DIR)


@pytest.fixture(scope="module")
def dataset_768() -> WheatDataset:
    return WheatDataset(CSV_PATH, IMAGE_DIR, image_size=768)


@pytest.fixture(scope="module")
def empty_index(dataset: WheatDataset) -> int:
    for i in range(len(dataset)):
        if dataset.data_df["BoxesString"].iloc[i] == "no_box":
            return i
    pytest.fail("aucune image sans boîte trouvée")


def test_len_matches_csv(dataset: WheatDataset):
    with open(CSV_PATH, newline="") as f:
        assert len(dataset) == sum(1 for _ in csv.DictReader(f))


def test_image_is_chw_float32_between_0_and_1(dataset: WheatDataset):
    image, _ = dataset[0]
    assert image.shape == (3, 1024, 1024)
    assert image.dtype == torch.float32
    assert image.min() >= 0.0 and image.max() <= 1.0
    assert image.is_contiguous()


def test_image_channels_are_rgb(dataset: WheatDataset):
    """Le piège BGR: cv2 lit en BGR, le backbone pré-entraîné attend du RGB."""
    image, target = dataset[0]
    expected = np.asarray(Image.open(IMAGE_DIR / target["image_id"]).convert("RGB"), dtype=np.float32) / 255
    np.testing.assert_allclose(image.permute(1, 2, 0).numpy(), expected, atol=1e-6)


def test_target_keys_and_types(dataset: WheatDataset):
    _, target = dataset[0]
    assert set(target) == {"boxes", "labels", "image_id", "domain"}
    assert target["boxes"].dtype == torch.float32
    assert target["boxes"].ndim == 2 and target["boxes"].shape[1] == 4
    assert target["labels"].dtype == torch.int64
    assert isinstance(target["image_id"], str) and isinstance(target["domain"], str)


def test_labels_are_ones_and_match_boxes(dataset: WheatDataset):
    for index in (0, 1, 500):
        _, target = dataset[index]
        assert target["labels"].shape == (len(target["boxes"]),)
        assert (target["labels"] == 1).all()


def test_image_without_box_keeps_rank_2_shape(dataset: WheatDataset, empty_index: int):
    _, target = dataset[empty_index]
    assert target["boxes"].shape == (0, 4)
    assert target["boxes"].dtype == torch.float32
    assert target["labels"].shape == (0,)
    assert target["labels"].dtype == torch.int64


@pytest.mark.parametrize("size", [None, 768])
def test_boxes_stay_inside_the_image(size: int | None):
    dataset = WheatDataset(CSV_PATH, IMAGE_DIR, image_size=size)
    limit = size or 1024
    for boxes in dataset.data_df["boxes"]:
        if len(boxes) == 0:
            continue
        assert boxes.min() >= 0
        assert boxes.max() <= limit


def test_no_degenerate_box(dataset: WheatDataset):
    for boxes in dataset.data_df["boxes"]:
        if len(boxes) == 0:
            continue
        assert (boxes[:, 2] > boxes[:, 0]).all()
        assert (boxes[:, 3] > boxes[:, 1]).all()


def test_resize_scales_image_and_boxes(dataset: WheatDataset, dataset_768: WheatDataset):
    image, target = dataset[0]
    image_768, target_768 = dataset_768[0]
    assert image.shape == (3, 1024, 1024) and image_768.shape == (3, 768, 768)
    assert target["image_id"] == target_768["image_id"]
    np.testing.assert_allclose(target_768["boxes"].numpy(), target["boxes"].numpy() * 0.75, rtol=1e-5)


def test_collate_stacks_images_and_keeps_targets_as_list(dataset_768: WheatDataset):
    batch = [dataset_768[i] for i in range(4)]
    images, targets = collate_fn(batch)
    assert images.shape == (4, 3, 768, 768)
    assert images.dtype == torch.float32
    assert isinstance(targets, list) and len(targets) == 4
    assert [len(t["boxes"]) for t in targets] == [len(t["boxes"]) for _, t in batch]


def test_collate_accepts_an_image_without_box(dataset_768: WheatDataset, empty_index: int):
    images, targets = collate_fn([dataset_768[empty_index], dataset_768[0]])
    assert images.shape == (2, 3, 768, 768)
    assert targets[0]["boxes"].shape == (0, 4)


def test_dataloader_end_to_end(dataset_768: WheatDataset):
    loader = DataLoader(dataset_768, batch_size=4, shuffle=False, collate_fn=collate_fn)
    images, targets = next(iter(loader))
    assert images.shape == (4, 3, 768, 768)
    assert len(targets) == 4
    assert all(t["boxes"].shape[1] == 4 for t in targets)
