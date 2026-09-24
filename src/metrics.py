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

