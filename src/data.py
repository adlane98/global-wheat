from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


def parse_boxes(boxes_string: str) -> np.ndarray:
    if boxes_string == "no_box":
        return np.empty((0, 4)).astype(np.float32)
    
    boxes_arr = boxes_string.split(";")
    boxes = []
    for bbox_str in boxes_arr:
        x1, y1, x2, y2 = bbox_str.split(" ")
        boxes.append([x1, y1, x2, y2])

    return np.array(boxes).astype(np.float32)
    

class WheatDataset(Dataset):
    def __init__(self, csv_path: Path, image_dir: Path, image_size: int | None = None) -> None:
        super().__init__()

        self.csv_path = csv_path
        self.image_dir = image_dir
        self.image_size = image_size if image_size else 1024

        self.data_df = pd.read_csv(csv_path, sep=",")

        self.data_df["boxes"] = self.data_df.apply(lambda x: parse_boxes(x["BoxesString"]), axis=1)
        self.data_df["boxes"] = self.data_df.apply(lambda x: x["boxes"].clip(0, 1024), axis=1)

        def remove_degenrated_boxes(boxes: np.ndarray):
            width, height = boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1]
            
            keep = (width > 0) & (height > 0)
            return boxes[keep]

        self.data_df["boxes"] = self.data_df.apply(lambda x: remove_degenrated_boxes(x["boxes"]), axis=1)
        
        ratio = self.image_size / 1024
        self.data_df["boxes"] = self.data_df.apply(lambda x: x["boxes"] * ratio, axis=1)
            

    def __len__(self) -> int:
        return len(self.data_df)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, dict[str, torch.Tensor | str]]:
        image_row = self.data_df.iloc[index]

        image_name = image_row["image_name"]
        image = cv2.imread(self.image_dir / image_name, cv2.IMREAD_UNCHANGED)
        image = cv2.resize(image, (self.image_size, self.image_size), interpolation=cv2.INTER_AREA) if self.image_size != 1024 else image
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = image.astype(np.float32) / 255
        image_tensor = torch.from_numpy(image).permute(2, 0, 1).contiguous()

        boxes_tensor = torch.from_numpy(image_row["boxes"])
        labels = torch.ones(len(boxes_tensor), dtype=torch.int64)
        domain = image_row["domain"]
        
        target = {}
        target["boxes"] = boxes_tensor
        target["labels"] = labels
        target["image_id"] = image_name
        target["domain"] = domain 
        
        return image_tensor, target

def collate_fn(batch: list[tuple[torch.Tensor, dict]]) -> tuple[torch.Tensor, list[dict]]:
    images, targets = zip(*batch)
    return torch.stack(images, dim=0), list(targets)


if __name__ == "__main__":
    dataset = WheatDataset(Path("../data/competition_test.csv"), Path("../data/images/"))
    print(dataset.data_df.head())
