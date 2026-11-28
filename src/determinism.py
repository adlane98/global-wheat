from pathlib import Path
import random

import numpy as np
import torch
import torch.nn as nn
from torch import optim
from torch.utils.data import DataLoader
import torchvision
from torchvision.models.detection import FasterRCNN_ResNet50_FPN_V2_Weights
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

from src.data import WheatDataset, collate_fn
from src.metrics import mean_average_precision


def set_seed(seed: int) -> torch.Generator:
    """Returns generator to pass to the dataloaders
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False

    g = torch.Generator()
    g.manual_seed(seed)
    return g

def seed_worker(worker_id) -> None:
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)

def unset_seed() -> None:
    torch.use_deterministic_algorithms(False)
    torch.backends.cudnn.benchmark = True


def overfit_sanity_check(model, images, targets, optimizer, num_steps):
    model.train()
    for i in range(num_steps):
        optimizer.zero_grad()
        predict = model(images, targets)
        loss_total = sum(predict.values())
        loss_total.backward()
        optimizer.step()

        print(f"Epoch {i} = {loss_total.item()}")


if __name__ == "__main__":
    generator = set_seed(42)
    data_path = Path("/Users/adlane/projets/global-wheat/data")

    dataset = WheatDataset(data_path / "competition_train.csv", data_path / "images", image_size=128)    
    dataloader = DataLoader(
            dataset, 
            batch_size=2,
            shuffle=False,
            num_workers=1,
            collate_fn=collate_fn,
            worker_init_fn=seed_worker,
            generator=generator,
            # pin_memory=True
    )

    num_classes = 2

    weights = FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT
    model = torchvision.models.detection.fasterrcnn_resnet50_fpn_v2(weights=weights)
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    print(f"Number of features of the input of the predictor: {in_features}")
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    optimizer = optim.SGD(model.parameters(), lr=0.01, momentum=0.9)

    images, targets = next(iter(dataloader))

    model.eval()
    predict = model(images)

    overfit_sanity_check(model, images, targets, optimizer, 50)
    
    mAP = mean_average_precision(predict, targets)
    print(mAP)
