import pytest
import torch

pytest.importorskip("pycocotools")
detection = pytest.importorskip("torchmetrics.detection")

from src.metrics import mean_average_precision


def _coco_reference(predictions: list[dict], ground_truths: list[dict]) -> dict[str, float]:
    # torchmetrics genere ses niveaux de rappel en float32 (0.8 -> 0.800000011920929),
    # ce qui fait rater un rappel exact de 4/5 : on lui passe les niveaux exacts i/100.
    metric = detection.MeanAveragePrecision(
        box_format="xyxy",
        iou_type="bbox",
        backend="pycocotools",
        rec_thresholds=[i / 100 for i in range(101)],
    )
    metric.update(predictions, ground_truths)
    result = metric.compute()
    return {key: result[key].item() for key in ("map", "map_50", "map_75")}


def _mine(predictions: list[dict], ground_truths: list[dict]) -> dict[str, float]:
    return {
        "map": mean_average_precision(predictions, ground_truths),
        "map_50": mean_average_precision(predictions, ground_truths, torch.tensor([0.5])),
        "map_75": mean_average_precision(predictions, ground_truths, torch.tensor([0.75])),
    }


def _random_dataset(seed: int) -> tuple[list[dict], list[dict]]:
    """GT aleatoires, predictions = GT bruitees (IoU etalees sur 0.5-0.95) + faux positifs."""
    g = torch.Generator().manual_seed(seed)
    predictions, ground_truths = [], []
    for _ in range(int(torch.randint(1, 6, (1,), generator=g))):
        n_gt = int(torch.randint(0, 8, (1,), generator=g))
        top_left = torch.rand(n_gt, 2, generator=g) * 400
        size = torch.rand(n_gt, 2, generator=g) * 60 + 10
        gt = torch.cat([top_left, top_left + size], dim=1)
        noise = (torch.rand(n_gt, 4, generator=g) - 0.5) * size.repeat(1, 2) * torch.rand(n_gt, 1, generator=g) * 0.6
        detected = (gt + noise)[torch.rand(n_gt, generator=g) > 0.2]
        n_fp = int(torch.randint(0, 5, (1,), generator=g))
        fp_top_left = torch.rand(n_fp, 2, generator=g) * 400
        fp = torch.cat([fp_top_left, fp_top_left + torch.rand(n_fp, 2, generator=g) * 60 + 10], dim=1)
        boxes = torch.cat([detected, fp])
        x, y = boxes[:, [0, 2]], boxes[:, [1, 3]]
        boxes = torch.stack([x.min(1).values, y.min(1).values, x.max(1).values, y.max(1).values], dim=1)
        predictions.append(
            {"boxes": boxes, "scores": torch.rand(len(boxes), generator=g), "labels": torch.zeros(len(boxes), dtype=torch.int64)}
        )
        ground_truths.append({"boxes": gt, "labels": torch.zeros(n_gt, dtype=torch.int64)})
    return predictions, ground_truths


@pytest.mark.parametrize("seed", range(60))
def test_map_matches_pycocotools_on_random_datasets(seed: int):
    predictions, ground_truths = _random_dataset(seed)
    if sum(len(t["boxes"]) for t in ground_truths) == 0:
        pytest.skip("aucune GT: COCO renvoie -1, ta fonction renvoie 0 par convention")
    mine = _mine(predictions, ground_truths)
    reference = _coco_reference(predictions, ground_truths)
    for key in reference:
        assert mine[key] == pytest.approx(reference[key], abs=1e-5), key


def test_map_matches_pycocotools_on_the_single_box_iou_0694_case():
    predictions = [{"boxes": torch.tensor([[0.0, 0.0, 10.0, 10.0]]), "scores": torch.tensor([0.9]), "labels": torch.tensor([0])}]
    ground_truths = [{"boxes": torch.tensor([[0.0, 0.0, 12.0, 12.0]]), "labels": torch.tensor([0])}]
    reference = _coco_reference(predictions, ground_truths)
    assert reference["map"] == pytest.approx(0.4)
    assert mean_average_precision(predictions, ground_truths) == pytest.approx(reference["map"], abs=1e-5)


def test_map_with_ground_truths_but_no_prediction_at_all_is_zero_like_pycocotools():
    """Regression: average_precision renvoie l'entier 0, la liste d'AP devient un tensor Long
    et .mean() plante."""
    predictions = [
        {"boxes": torch.zeros(0, 4), "scores": torch.zeros(0), "labels": torch.zeros(0, dtype=torch.int64)},
        {"boxes": torch.zeros(0, 4), "scores": torch.zeros(0), "labels": torch.zeros(0, dtype=torch.int64)},
    ]
    ground_truths = [
        {"boxes": torch.tensor([[0.0, 0.0, 10.0, 10.0]]), "labels": torch.tensor([0])},
        {"boxes": torch.tensor([[20.0, 20.0, 40.0, 40.0]]), "labels": torch.tensor([0])},
    ]
    reference = _coco_reference(predictions, ground_truths)
    assert reference["map"] == 0.0
    assert mean_average_precision(predictions, ground_truths) == pytest.approx(0.0)
