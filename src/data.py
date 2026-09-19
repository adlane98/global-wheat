import numpy as np


def parse_boxes(boxes_string: str) -> np.ndarray:
    if boxes_string == "no_box":
        return np.empty((0, 4)).astype(np.float32)
    
    boxes_arr = boxes_string.split(";")
    bboxes = []
    for bbox_str in boxes_arr:
        x1, y1, x2, y2 = bbox_str.split(" ")
        bboxes.append([x1, y1, x2, y2])

    return np.array(bboxes).astype(np.float32)
    
