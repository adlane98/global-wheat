import pytest
import torch
from torchvision.ops import box_iou as torchvision_box_iou
from torchvision.ops import nms as torchvision_nms

from src.metrics import box_iou, nms

A = torch.tensor(
    [
        [0, 0, 10, 10],  # a0
        [0, 0, 10, 10],  # a1, doublon de a0
        [20, 0, 30, 10],  # a2, disjointe de tout
        [0, 0, 0, 0],  # a3, dégénérée
    ],
    dtype=torch.float32,
)

B = torch.tensor(
    [
        [5, 0, 15, 10],  # b0, recouvre a0 à moitié
        [10, 0, 20, 10],  # b1, colle a0 sans la recouvrir
        [2, 2, 8, 8],  # b2, contenue dans a0
        [0, 0, 10, 10],  # b3, identique à a0
        [50, 50, 50, 50],  # b4, dégénérée et lointaine
    ],
    dtype=torch.float32,
)


@pytest.fixture(scope="module")
def random_boxes() -> torch.Tensor:
    torch.manual_seed(0)
    top_left = torch.rand(200, 2) * 800
    size = torch.rand(200, 2) * 200 + 1
    return torch.cat([top_left, top_left + size], dim=1)


def test_output_shape_is_the_cross_product():
    assert box_iou(A, B).shape == (4, 5)


def test_hand_computed_values():
    iou = box_iou(A, B)
    assert iou[0, 0].item() == pytest.approx(1 / 3)
    assert iou[0, 2].item() == pytest.approx(0.36)
    assert iou[0, 3].item() == pytest.approx(1.0)


def test_touching_boxes_do_not_overlap():
    """a0 et b1 se touchent en x=10: l'intersection est de largeur nulle, pas négative."""
    assert box_iou(A, B)[0, 1].item() == 0.0


def test_disjoint_boxes_give_zero_not_a_negative_product():
    """Sans la borne à zéro, a2 contre b0 donne une largeur de -5 et une IoU fictive."""
    assert (box_iou(A, B)[2, :] == 0).all()


def test_identical_rows_give_identical_results():
    iou = box_iou(A, B)
    torch.testing.assert_close(iou[0], iou[1])


def test_box_against_itself_is_one(random_boxes: torch.Tensor):
    diagonal = torch.diagonal(box_iou(random_boxes, random_boxes))
    torch.testing.assert_close(diagonal, torch.ones(len(random_boxes)))


def test_matches_torchvision_on_random_boxes(random_boxes: torch.Tensor):
    first, second = random_boxes[:120], random_boxes[120:]
    torch.testing.assert_close(box_iou(first, second), torchvision_box_iou(first, second))


def test_matches_torchvision_on_the_hand_made_cases():
    torch.testing.assert_close(box_iou(A, B), torchvision_box_iou(A, B), equal_nan=True)


@pytest.mark.parametrize(
    ("first", "second", "expected_shape"),
    [(torch.zeros(0, 4), B, (0, 5)), (A, torch.zeros(0, 4), (4, 0)), (torch.zeros(0, 4), torch.zeros(0, 4), (0, 0))],
)
def test_empty_inputs_do_not_crash(first: torch.Tensor, second: torch.Tensor, expected_shape: tuple[int, int]):
    assert box_iou(first, second).shape == expected_shape


def test_result_is_float32(random_boxes: torch.Tensor):
    assert box_iou(random_boxes[:10], random_boxes[10:20]).dtype == torch.float32


NONTRANSITIVE = torch.tensor(
    [
        [0, 0, 10, 10],  # n0
        [6, 0, 16, 10],  # n1, IoU(n0, n1) = 0.25
        [12, 0, 22, 10],  # n2, IoU(n1, n2) = 0.25, IoU(n0, n2) = 0.0
    ],
    dtype=torch.float32,
)
NONTRANSITIVE_SCORES = torch.tensor([0.9, 0.8, 0.7])

USER_CASE = torch.tensor(
    [
        [3, 1, 12, 6],
        [4, 2, 14, 8],
        [1, 0, 8, 4],
        [1, 5, 7, 8],
    ],
    dtype=torch.float32,
)
USER_CASE_SCORES = torch.tensor([0.9, 0.7, 0.8, 0.75])


def test_nms_on_empty_input_returns_empty_int64():
    kept = nms(torch.zeros(0, 4), torch.zeros(0), 0.5)
    assert kept.shape == (0,)
    assert kept.dtype == torch.int64


def test_nms_on_a_single_box_keeps_it():
    kept = nms(torch.tensor([[0.0, 0.0, 10.0, 10.0]]), torch.tensor([0.4]), 0.5)
    assert kept.tolist() == [0]


def test_nms_keeps_the_highest_score_not_the_first_index():
    """Trois boîtes identiques: le score le plus haut n'est pas à l'indice 0."""
    boxes = torch.tensor([[0.0, 0.0, 10.0, 10.0]] * 3)
    scores = torch.tensor([0.2, 0.9, 0.5])
    kept = nms(boxes, scores, 0.5)
    assert kept.tolist() == [1]


def test_nms_keeps_disjoint_boxes_sorted_by_score():
    boxes = torch.tensor([[0.0, 0.0, 5.0, 5.0], [20.0, 20.0, 25.0, 25.0], [40.0, 40.0, 45.0, 45.0]])
    scores = torch.tensor([0.1, 0.5, 0.9])
    kept = nms(boxes, scores, 0.5)
    assert kept.tolist() == [2, 1, 0]


def test_nms_suppression_is_not_transitive():
    """n2 chevauche n1 exactement autant que n1 chevauche n0, mais seul n1 est supprimé."""
    kept = nms(NONTRANSITIVE, NONTRANSITIVE_SCORES, 0.2)
    assert kept.tolist() == [0, 2]


def test_nms_breaks_ties_by_keeping_the_first_sorted_index():
    boxes = torch.tensor([[0.0, 0.0, 10.0, 10.0]] * 2)
    scores = torch.tensor([0.5, 0.5])
    kept = nms(boxes, scores, 0.5)
    assert kept.tolist() == [0]


def test_nms_threshold_zero_keeps_only_strictly_non_overlapping_boxes():
    """En x=10 les boîtes se touchent (IoU=0), donc elles survivent au seuil 0."""
    boxes = torch.tensor([[0.0, 0.0, 10.0, 10.0], [9.0, 0.0, 19.0, 10.0], [10.0, 0.0, 20.0, 10.0]])
    scores = torch.tensor([0.9, 0.8, 0.7])
    kept = nms(boxes, scores, 0.0)
    assert kept.tolist() == [0, 2]


def test_nms_threshold_one_suppresses_nothing():
    boxes = torch.tensor([[0.0, 0.0, 10.0, 10.0]] * 3)
    scores = torch.tensor([0.9, 0.8, 0.7])
    kept = nms(boxes, scores, 1.0)
    assert kept.tolist() == [0, 1, 2]


@pytest.mark.parametrize(("threshold", "expected"), [(0.26, [0, 2, 3]), (0.25, [0, 3])])
def test_nms_on_the_user_hand_case(threshold: float, expected: list[int]):
    kept = nms(USER_CASE, USER_CASE_SCORES, threshold)
    assert kept.tolist() == expected


def test_nms_output_is_int64():
    kept = nms(torch.tensor([[0.0, 0.0, 10.0, 10.0]]), torch.tensor([0.4]), 0.5)
    assert kept.dtype == torch.int64


def test_nms_matches_torchvision_on_random_boxes(random_boxes: torch.Tensor):
    torch.manual_seed(1)
    scores = torch.rand(len(random_boxes))
    for threshold in (0.1, 0.3, 0.5, 0.7, 0.9):
        kept = nms(random_boxes, scores, threshold)
        reference = torchvision_nms(random_boxes, scores, threshold)
        torch.testing.assert_close(kept.sort().values, reference.sort().values)
