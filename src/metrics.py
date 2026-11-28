import torch


def box_iou(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    up_left_corner = torch.maximum(a[:, None, :2], b[None, :, :2])
    bottom_right_corner = torch.minimum(a[:, None, 2:], b[None, :, 2:])
    width_intersection = (bottom_right_corner[..., 0] - up_left_corner[..., 0]).clip(0)
    height_intersection = (bottom_right_corner[..., 1] - up_left_corner[..., 1]).clip(0)
    intersection = width_intersection * height_intersection
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[..., None] + area_b[None, ...] - intersection
    return intersection / union

def nms(boxes: torch.Tensor, scores: torch.Tensor, iou_threshold: float = 0.5) -> torch.Tensor:
    iou_matrix = box_iou(boxes, boxes)
    scores_index_sorted = scores.sort(descending=True).indices
    kept = torch.ones(len(boxes), dtype=torch.bool)

    for idx in scores_index_sorted:
        if not kept[idx]:
            continue
        scores_to_compare = iou_matrix[idx, ...]
        scores_to_delete = scores_to_compare > iou_threshold
        scores_to_delete[idx] = False
        kept[scores_to_delete] = False


    return scores_index_sorted[kept[scores_index_sorted]]

def match_predictions_in_image(pred_boxes: torch.Tensor, gt_boxes: torch.Tensor, iou_threshold: float) -> torch.Tensor:
    iou_matrix = box_iou(pred_boxes, gt_boxes)
    ground_truth_assigned = torch.zeros(gt_boxes.shape[0], dtype=bool)
    true_positives = torch.zeros(pred_boxes.shape[0], dtype=bool)

    if len(gt_boxes) == 0 or len(pred_boxes) == 0:
        return true_positives

    for pred_idx in range(pred_boxes.shape[0]):
        max_value = iou_matrix[pred_idx, ...].max()
        
        if max_value > iou_threshold:
            max_index = iou_matrix[pred_idx, ...].argmax()
            ground_truth_assigned[max_index] = True 
            true_positives[pred_idx] = True
            iou_matrix[:, max_index] = float("-inf") 

    return true_positives

def accumulate_detections(predictions: list[dict[str, torch.Tensor]], ground_truths: list[dict[str, torch.Tensor]], iou_threshold: float) -> tuple[torch.Tensor, torch.Tensor, int]:
    
    assert len(predictions) == len(ground_truths)
    if len(predictions) == 0:
        return torch.zeros((0,), dtype=torch.bool), torch.zeros((0,), dtype=torch.float32), 0 

    true_positives = []
    scores = []
    total_ground_truths = 0
    
    for i in range(len(predictions)):
        scores_by_image = predictions[i]["scores"].sort(descending=True)
        pred_sorted = predictions[i]["boxes"][scores_by_image.indices, ...] 
        true_positives_by_image = match_predictions_in_image(pred_sorted, ground_truths[i]["boxes"], iou_threshold)
        true_positives.append(true_positives_by_image)
        scores.append(scores_by_image.values)
        total_ground_truths += len(ground_truths[i]["boxes"])

    true_positives = torch.cat(true_positives)
    scores = torch.cat(scores)
    sorted_scores = scores.sort(descending=True)
    
    return true_positives[sorted_scores.indices], sorted_scores.values, total_ground_truths


def average_precision(is_true_positive: torch.Tensor, total_ground_truths: int) -> float:
    """if total_ground_truths == 0, recall is undefined, returns -1
    """
    if total_ground_truths == 0:
        return -1.0
    
    if len(is_true_positive) == 0:
        return 0.0

    true_positive_cumsum = is_true_positive.cumsum(dim=0)
    false_positive_cumsum = (~is_true_positive).cumsum(dim=0)
    precision = true_positive_cumsum / (true_positive_cumsum + false_positive_cumsum)
    recall = true_positive_cumsum / total_ground_truths
    # precision_enveloppe = torch.tensor([max(precision[k:]) for k in range(len(precision))])
    precision_enveloppe = precision.flip(dims=[0]).cummax(dim=0).values.flip(dims=[0])
    recall_levels = torch.arange(101) / 100
    
    average_precision = 0
    for recall_value in recall_levels:
        candidates_k = torch.where(recall >= recall_value)[0]
        if len(candidates_k) == 0:
            continue
        average_precision += precision_enveloppe[candidates_k].max()

    return (average_precision / 101).item()


def mean_average_precision(predictions: list[dict[str, torch.Tensor]], ground_truths: list[dict[str, torch.Tensor]], iou_thresholds: torch.Tensor | None = None) -> float:
    """if an image has no ground truths, the ap for this image will be discard from the computation
    """
    if iou_thresholds is None:
        thresholds = torch.arange(0.5, 1.0, 0.05)
    else:
        thresholds = iou_thresholds
    detections_by_threshold = [accumulate_detections(predictions, ground_truths, thr) for thr in thresholds]
    average_precision_by_threshold = [average_precision(tp, gt) for (tp, _, gt) in detections_by_threshold]
    average_precision_by_threshold = [ap for ap in average_precision_by_threshold if ap != -1]
    if len(average_precision_by_threshold) == 0:
        return 0.0
    return torch.tensor(average_precision_by_threshold).mean().item()

    
if __name__ == "__main__":
    match_predictions_in_image(torch.Tensor([[0, 0, 10, 10], [0, 0, 10, 10]]), torch.Tensor([[0, 0, 10, 10]]), 0.5)
