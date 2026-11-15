import pytest
import torch
from torchvision.ops import box_iou as torchvision_box_iou
from torchvision.ops import nms as torchvision_nms

from src.metrics import (
    accumulate_detections,
    average_precision,
    box_iou,
    match_predictions_in_image,
    mean_average_precision,
    nms,
)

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


def test_match_single_prediction_above_threshold_is_true_positive():
    pred = torch.tensor([[0.0, 0.0, 10.0, 10.0]])
    gt = torch.tensor([[0.0, 0.0, 10.0, 10.0]])
    result = match_predictions_in_image(pred, gt, 0.5)
    assert result.tolist() == [True]


def test_match_single_prediction_below_threshold_is_false_positive():
    """IoU(pred, gt) = 1/3 (recouvrement de moitié), sous le seuil de 0.5."""
    pred = torch.tensor([[5.0, 0.0, 15.0, 10.0]])
    gt = torch.tensor([[0.0, 0.0, 10.0, 10.0]])
    result = match_predictions_in_image(pred, gt, 0.5)
    assert result.tolist() == [False]


def test_match_output_is_boolean_and_same_length_as_predictions():
    pred = torch.tensor([[0.0, 0.0, 10.0, 10.0], [50.0, 50.0, 60.0, 60.0], [100.0, 100.0, 110.0, 110.0]])
    gt = torch.tensor([[0.0, 0.0, 10.0, 10.0]])
    result = match_predictions_in_image(pred, gt, 0.5)
    assert result.dtype == torch.bool
    assert result.shape == (3,)


def test_match_second_detection_of_the_same_ground_truth_is_false_positive():
    """Deux prédictions couvrent la meme unique GT: seule la premiere (score le plus haut) est TP."""
    pred = torch.tensor([[0.0, 0.0, 10.0, 10.0], [1.0, 0.0, 11.0, 10.0]])
    gt = torch.tensor([[0.0, 0.0, 10.0, 10.0]])
    result = match_predictions_in_image(pred, gt, 0.5)
    assert result.tolist() == [True, False]


def test_match_a_later_lower_score_prediction_can_match_a_different_ground_truth():
    pred = torch.tensor([[0.0, 0.0, 10.0, 10.0], [20.0, 20.0, 30.0, 30.0]])
    gt = torch.tensor([[0.0, 0.0, 10.0, 10.0], [20.0, 20.0, 30.0, 30.0]])
    result = match_predictions_in_image(pred, gt, 0.5)
    assert result.tolist() == [True, True]


def test_match_greedy_assignment_is_not_globally_optimal():
    """pred0 (meilleur score) prend gt0, la seule GT qui chevauche pred1: pred1 devient FP
    meme si un appariement different aurait pu donner deux TP."""
    pred = torch.tensor([[0.0, 0.0, 10.0, 10.0], [2.0, 0.0, 12.0, 10.0]])
    gt = torch.tensor([[1.0, 0.0, 11.0, 10.0]])
    result = match_predictions_in_image(pred, gt, 0.5)
    assert result.tolist() == [True, False]


def test_match_with_no_ground_truth_all_predictions_are_false_positives():
    pred = torch.tensor([[0.0, 0.0, 10.0, 10.0], [20.0, 20.0, 30.0, 30.0]])
    gt = torch.zeros(0, 4)
    result = match_predictions_in_image(pred, gt, 0.5)
    assert result.tolist() == [False, False]


def test_match_with_no_predictions_returns_empty_boolean_tensor():
    pred = torch.zeros(0, 4)
    gt = torch.tensor([[0.0, 0.0, 10.0, 10.0]])
    result = match_predictions_in_image(pred, gt, 0.5)
    assert result.shape == (0,)
    assert result.dtype == torch.bool


def test_match_with_neither_predictions_nor_ground_truth():
    result = match_predictions_in_image(torch.zeros(0, 4), torch.zeros(0, 4), 0.5)
    assert result.shape == (0,)


def test_match_threshold_is_strict():
    """IoU(pred, gt) = 1/3 exactement, seuil fixe a 1/3: doit etre rejete (> strict, pas >=)."""
    pred = torch.tensor([[5.0, 0.0, 15.0, 10.0]])
    gt = torch.tensor([[0.0, 0.0, 10.0, 10.0]])
    result = match_predictions_in_image(pred, gt, 1 / 3)
    assert result.tolist() == [False]


def test_match_does_not_reuse_an_already_assigned_ground_truth_even_with_a_better_iou():
    """pred1 a une IoU plus forte avec gt0 que pred0, mais gt0 est deja prise: pred1 est FP."""
    pred = torch.tensor([[0.0, 0.0, 10.0, 10.0], [0.0, 0.0, 10.0, 10.0]])
    gt = torch.tensor([[0.0, 0.0, 10.0, 10.0]])
    result = match_predictions_in_image(pred, gt, 0.5)
    assert result.tolist() == [True, False]


def test_match_examines_every_prediction_even_with_fewer_ground_truths_than_predictions():
    """Regression: une boucle sur range(len(gt)) ignorerait la 2e prediction ici."""
    pred = torch.tensor([[1000.0, 1000.0, 1010.0, 1010.0], [0.0, 0.0, 10.0, 10.0]])
    gt = torch.tensor([[0.0, 0.0, 10.0, 10.0]])
    result = match_predictions_in_image(pred, gt, 0.5)
    assert result.tolist() == [False, True]


def _boxes_tensor(boxes: list[list[float]]) -> torch.Tensor:
    return torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4)


def _prediction(boxes: list[list[float]], scores: list[float]) -> dict[str, torch.Tensor]:
    return {"boxes": _boxes_tensor(boxes), "scores": torch.tensor(scores, dtype=torch.float32)}


def _ground_truth(boxes: list[list[float]]) -> dict[str, torch.Tensor]:
    return {"boxes": _boxes_tensor(boxes)}


def test_accumulate_on_a_single_image_matches_direct_call():
    predictions = [_prediction([[0.0, 0.0, 10.0, 10.0], [100.0, 100.0, 110.0, 110.0]], [0.9, 0.3])]
    ground_truths = [_ground_truth([[0.0, 0.0, 10.0, 10.0]])]
    is_tp, scores, total_gt = accumulate_detections(predictions, ground_truths, 0.5)
    assert is_tp.tolist() == [True, False]
    torch.testing.assert_close(scores, torch.tensor([0.9, 0.3]))
    assert total_gt == 1


def test_accumulate_pools_and_sorts_across_images_globally():
    predictions = [
        _prediction([[0.0, 0.0, 10.0, 10.0], [20.0, 20.0, 30.0, 30.0], [100.0, 100.0, 110.0, 110.0]], [0.9, 0.8, 0.3]),
        _prediction([[0.0, 0.0, 10.0, 10.0], [50.0, 50.0, 60.0, 60.0]], [0.95, 0.6]),
    ]
    ground_truths = [
        _ground_truth([[0.0, 0.0, 10.0, 10.0], [20.0, 20.0, 30.0, 30.0]]),
        _ground_truth([[0.0, 0.0, 10.0, 10.0]]),
    ]
    is_tp, scores, total_gt = accumulate_detections(predictions, ground_truths, 0.5)
    assert torch.equal(scores, scores.sort(descending=True).values)
    assert is_tp.tolist() == [True, True, True, False, False]
    torch.testing.assert_close(scores, torch.tensor([0.95, 0.9, 0.8, 0.6, 0.3]))
    assert total_gt == 3


def test_accumulate_sorts_predictions_by_score_within_each_image_before_matching():
    """Les predictions de l'image ne sont pas donnees triees: la priorite doit rester le score,
    pas l'ordre du tenseur, sinon le TP est attribue a la mauvaise detection."""
    predictions = [_prediction([[0.0, 0.0, 10.0, 10.0], [1.0, 0.0, 11.0, 10.0]], [0.4, 0.9])]
    ground_truths = [_ground_truth([[0.0, 0.0, 10.0, 10.0]])]
    is_tp, scores, total_gt = accumulate_detections(predictions, ground_truths, 0.5)
    torch.testing.assert_close(scores, torch.tensor([0.9, 0.4]))
    assert is_tp.tolist() == [True, False]
    assert total_gt == 1


def test_accumulate_counts_ground_truths_of_images_with_no_predictions():
    predictions = [_prediction([], []), _prediction([[0.0, 0.0, 10.0, 10.0]], [0.5])]
    ground_truths = [_ground_truth([[0.0, 0.0, 10.0, 10.0], [20.0, 20.0, 30.0, 30.0]]), _ground_truth([[0.0, 0.0, 10.0, 10.0]])]
    is_tp, scores, total_gt = accumulate_detections(predictions, ground_truths, 0.5)
    assert len(is_tp) == 1
    assert total_gt == 3


def test_accumulate_all_predictions_are_false_positives_when_no_ground_truth_anywhere():
    predictions = [_prediction([[0.0, 0.0, 10.0, 10.0]], [0.9]), _prediction([[50.0, 50.0, 60.0, 60.0]], [0.7])]
    ground_truths = [_ground_truth([]), _ground_truth([])]
    is_tp, scores, total_gt = accumulate_detections(predictions, ground_truths, 0.5)
    assert is_tp.tolist() == [False, False]
    assert total_gt == 0


def test_accumulate_on_an_empty_dataset_returns_empty_outputs():
    is_tp, scores, total_gt = accumulate_detections([], [], 0.5)
    assert is_tp.shape == (0,)
    assert scores.shape == (0,)
    assert total_gt == 0


def test_accumulate_output_length_equals_total_number_of_predictions():
    predictions = [
        _prediction([[0.0, 0.0, 10.0, 10.0], [1.0, 1.0, 11.0, 11.0]], [0.6, 0.5]),
        _prediction([[0.0, 0.0, 10.0, 10.0]], [0.8]),
    ]
    ground_truths = [_ground_truth([[0.0, 0.0, 10.0, 10.0]]), _ground_truth([[0.0, 0.0, 10.0, 10.0]])]
    is_tp, scores, total_gt = accumulate_detections(predictions, ground_truths, 0.5)
    assert len(is_tp) == 3
    assert len(scores) == 3


def test_accumulate_output_dtypes():
    predictions = [_prediction([[0.0, 0.0, 10.0, 10.0]], [0.9])]
    ground_truths = [_ground_truth([[0.0, 0.0, 10.0, 10.0]])]
    is_tp, scores, _ = accumulate_detections(predictions, ground_truths, 0.5)
    assert is_tp.dtype == torch.bool
    assert scores.dtype == torch.float32


def test_accumulate_output_dtypes_stay_consistent_on_an_empty_dataset():
    """Regression: torch.empty((0,)) est float32 par defaut, meme pour is_true_positive."""
    is_tp, scores, _ = accumulate_detections([], [], 0.5)
    assert is_tp.dtype == torch.bool
    assert scores.dtype == torch.float32


def _reference_average_precision(is_true_positive: list[bool], total_ground_truths: int) -> float:
    """Implementation naive, volontairement non optimisee, pour comparer par fuzzing."""
    is_tp = torch.tensor(is_true_positive)
    tp_cum = is_tp.cumsum(0).double()
    fp_cum = (~is_tp).cumsum(0).double()
    precision = tp_cum / (tp_cum + fp_cum)
    recall = tp_cum / total_ground_truths
    envelope = torch.tensor([precision[k:].max() for k in range(len(precision))])
    total = 0.0
    for level in [i / 100 for i in range(101)]:
        mask = recall >= level
        total += envelope[mask].max().item() if mask.any() else 0.0
    return total / 101


def test_ap_is_one_when_every_detection_is_correct():
    is_tp = torch.tensor([True, True, True])
    assert average_precision(is_tp, 3) == pytest.approx(1.0)


def test_ap_is_one_when_false_positives_come_after_all_ground_truths_are_found():
    """Precision parfaite tant que le rappel n'a pas atteint 1, les FP en fin de liste ne coutent rien."""
    is_tp = torch.tensor([True, True, True, False, False])
    assert average_precision(is_tp, 3) == pytest.approx(1.0)


def test_ap_is_zero_when_nothing_is_ever_correct():
    is_tp = torch.tensor([False, False, False])
    assert average_precision(is_tp, 3) == pytest.approx(0.0)


def test_ap_hand_computed_alternating_case():
    """TP,FP,TP,FP avec 2 GT: precision=[1, .5, 2/3, .5], enveloppe=[1, 2/3, 2/3, .5]."""
    is_tp = torch.tensor([True, False, True, False])
    assert average_precision(is_tp, 2) == pytest.approx(0.835, abs=1e-3)


def test_ap_when_recall_never_reaches_one():
    """Rate un GT sur 2: precision=[1, .5], recall plafonne a 0.5, moitie de la grille contribue 0."""
    is_tp = torch.tensor([True, False])
    assert average_precision(is_tp, 2) == pytest.approx(0.505, abs=1e-3)


def test_ap_with_no_ground_truth_at_all_is_a_sentinel_not_a_crash():
    assert average_precision(torch.tensor([True, False]), 0) == -1


def test_ap_with_no_predictions_is_zero_not_a_crash():
    assert average_precision(torch.zeros(0, dtype=torch.bool), 3) == 0


@pytest.mark.parametrize("trial_seed", range(20))
def test_ap_matches_a_reference_implementation_on_random_sequences(trial_seed: int):
    torch.manual_seed(trial_seed)
    length = torch.randint(1, 30, (1,)).item()
    is_tp = torch.rand(length) > 0.4
    total_gt = torch.randint(1, 15, (1,)).item()
    mine = average_precision(is_tp, total_gt)
    reference = _reference_average_precision(is_tp.tolist(), total_gt)
    assert mine == pytest.approx(reference, abs=1e-6)


def test_map_is_one_when_detection_is_perfect_across_every_threshold():
    predictions = [_prediction([[0.0, 0.0, 10.0, 10.0]], [0.9])]
    ground_truths = [_ground_truth([[0.0, 0.0, 10.0, 10.0]])]
    assert mean_average_precision(predictions, ground_truths) == pytest.approx(1.0)


def test_map_recomputes_matching_at_every_threshold_instead_of_reusing_the_first_one():
    """Regression: IoU=100/144 est TP a 0.5 mais FP a 0.9, la mAP sur ces deux seuils
    doit valoir (1.0 + 0.0) / 2, pas 1.0 (ce qui arriverait si le matching a 0.5
    etait reutilise tel quel pour le seuil 0.9)."""
    predictions = [_prediction([[0.0, 0.0, 10.0, 10.0]], [0.9])]
    ground_truths = [_ground_truth([[0.0, 0.0, 12.0, 12.0]])]
    result = mean_average_precision(predictions, ground_truths, torch.tensor([0.5, 0.9]))
    assert result == pytest.approx(0.5)


def test_map_with_no_ground_truth_anywhere_returns_zero_not_a_crash():
    """average_precision renvoie -1 (sentinelle) a chaque seuil: la moyenne doit les
    exclure plutot que de les faire rentrer tels quels dans le calcul."""
    predictions = [_prediction([[0.0, 0.0, 10.0, 10.0]], [0.9])]
    ground_truths = [_ground_truth([])]
    assert mean_average_precision(predictions, ground_truths) == 0


def test_map_with_an_empty_threshold_tensor_returns_zero():
    predictions = [_prediction([[0.0, 0.0, 10.0, 10.0]], [0.9])]
    ground_truths = [_ground_truth([[0.0, 0.0, 10.0, 10.0]])]
    assert mean_average_precision(predictions, ground_truths, torch.tensor([])) == 0


def test_map_accepts_a_multi_element_threshold_tensor_without_crashing():
    """Regression: `if not iou_thresholds` plante des que le tensor a plus d'un element."""
    predictions = [_prediction([[0.0, 0.0, 10.0, 10.0]], [0.9])]
    ground_truths = [_ground_truth([[0.0, 0.0, 10.0, 10.0]])]
    result = mean_average_precision(predictions, ground_truths, torch.tensor([0.5, 0.6, 0.7]))
    assert result == pytest.approx(1.0)


def test_map_defaults_to_the_coco_grid_when_thresholds_is_none():
    predictions = [_prediction([[0.0, 0.0, 10.0, 10.0]], [0.9])]
    ground_truths = [_ground_truth([[0.0, 0.0, 12.0, 12.0]])]
    default = mean_average_precision(predictions, ground_truths)
    explicit = mean_average_precision(predictions, ground_truths, torch.arange(0.5, 1.0, 0.05))
    assert default == pytest.approx(explicit)


def test_map_returns_a_python_float():
    predictions = [_prediction([[0.0, 0.0, 10.0, 10.0]], [0.9])]
    ground_truths = [_ground_truth([[0.0, 0.0, 10.0, 10.0]])]
    result = mean_average_precision(predictions, ground_truths)
    assert isinstance(result, float)
