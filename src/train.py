import argparse
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
import time

import hydra
from hydra.core.config_store import ConfigStore
import numpy as np
from omegaconf import OmegaConf, MISSING
import torch
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torchvision.models.detection import FasterRCNN_ResNet50_FPN_V2_Weights, fasterrcnn_resnet50_fpn_v2
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

from src.data import WheatDataset, collate_fn
from src.determinism import set_seed, seed_worker
from src.metrics import mean_average_precision
from src.scheduler import warmup_cosine_factor

@dataclass
class TrainConfig:  
    device: str = MISSING
    image_size: int = MISSING
    dataset: Path = MISSING
    num_epochs: int = MISSING
    batch_size: int = MISSING
    lr: float = MISSING
    seed: int = MISSING
    num_workers: int = MISSING
    warmup_steps: int = MISSING
    warmup_factor: float = MISSING
    min_factor: float = MISSING
    grad_clip_norm: float = 10
    use_amp: bool = MISSING

def to_device(im, tar, device):
    images = im.to(device)
    targets = []
    for t in tar:
        targets.append({
            "boxes": t["boxes"].to(device),
            "labels": t["labels"].to(device),
            "image_id": t["image_id"], 
            "domain": t["domain"]
        })
    return images, targets


def to_cpu(preds):
    predict = []

    for p in preds:
        predict.append({
            k: v.cpu().float() if v.is_floating_point() else v.cpu()
            for k, v in p.items()
        })

    return predict


def build_model(num_classes: int, image_size: int) -> torch.nn.Module:
    weights = FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT
    model = fasterrcnn_resnet50_fpn_v2(weights=weights, min_size=image_size, max_size=image_size, box_detections_per_img=300)
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    print(f"Number of features of the input of the predictor: {in_features}")
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)

    return model

def train_one_epoch(model, loader, optimizer, scheduler, max_norm, scaler, device, epoch_idx) -> float:
    cumulative_loss = 0
    print_step = 10
    model.train()
    first_batch_time, data_time, compute_time = 0.0, 0.0, 0.0
    epoch_start = end = time.perf_counter()
    for i, (images, targets) in enumerate(loader):
        start = time.perf_counter()
        if i == 0:
            first_batch_time = start - end
        else:
            data_time += start - end
        images, targets = to_device(images, targets, device)
        optimizer.zero_grad()
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=scaler.is_enabled()):
            predict = model(images, targets)
            loss_total = sum(predict.values())
        scaled_loss = scaler.scale(loss_total)
        scaled_loss.backward()
        scaler.unscale_(optimizer)
        total_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()

        cumulative_loss += loss_total.item()

        if (i+1) % print_step == 0:
            print(f"Step {i} - Loss = {loss_total.item()}, LR = {optimizer.param_groups[0]["lr"]}, norm = {total_norm.item()}")

        if device == "cuda":
            torch.cuda.synchronize()
        end = time.perf_counter()
        compute_time += end - start

    epoch_time = time.perf_counter() - epoch_start
    print(
        f"[timing] train: total = {epoch_time:.1f}s, "
        f"first batch = {first_batch_time:.1f}s, "
        f"data = {data_time:.1f}s ({data_time / len(loader):.3f}s/step), "
        f"compute = {compute_time:.1f}s ({compute_time / len(loader):.3f}s/step)"
    )
    mean_loss = cumulative_loss / len(loader)
    print(f"Epoch {epoch_idx} - Mean loss = {mean_loss}")

    return mean_loss

def evaluate(model, loader, use_amp, device, epoch_idx) -> dict[str, float]:
    # TODO: model.eval(), prédictions sur TOUT le loader, puis un seul appel aux métriques
    # retourne {"map": ..., "map_50": ...}
    model.eval()

    all_predictions = []
    all_ground_truths = []

    inference_start = time.perf_counter()
    with torch.inference_mode():
        for images, targets in loader:
            images = images.to(device)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                predict = to_cpu(model(images))
            all_predictions.extend(predict)
            all_ground_truths.extend(targets)
    inference_time = time.perf_counter() - inference_start

    map_start = time.perf_counter()
    map = mean_average_precision(all_predictions, all_ground_truths)
    map50 = mean_average_precision(all_predictions, all_ground_truths, iou_thresholds=torch.Tensor([0.5]))
    map_time = time.perf_counter() - map_start

    print(f"[timing] val: inference = {inference_time:.1f}s, mAP = {map_time:.1f}s")
    print(f"Epoch {epoch_idx} - Validation - mAP = {map}")
    print(f"Epoch {epoch_idx} - Validation - mAP50 = {map50}")

    return {"map": map, "map_50": map50}

ConfigStore.instance().store(name="train_schema", node=TrainConfig)

@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(cfg: TrainConfig) -> None:
    device = cfg.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu" 
    image_size = cfg.image_size
    data_path = cfg.dataset

    print(cfg)
        
    generator = set_seed(cfg.seed)

    train_dataset = WheatDataset(data_path / "competition_train.csv", data_path / "images", image_size=image_size)
    train_loader = DataLoader(
            train_dataset, 
            batch_size=cfg.batch_size,
            shuffle=True,
            num_workers=cfg.num_workers,
            collate_fn=collate_fn,
            worker_init_fn=seed_worker,
            generator=generator,
            pin_memory=True
    )

    total_steps = cfg.num_epochs * len(train_loader)

    val_dataset = WheatDataset(data_path / "competition_val.csv", data_path / "images", image_size=image_size)    
    val_loader = DataLoader(
            val_dataset, 
            batch_size=cfg.batch_size,
            shuffle=False,
            num_workers=cfg.num_workers,
            collate_fn=collate_fn,
            worker_init_fn=seed_worker,
            generator=generator,
            # pin_memory=True
    )

    model = build_model(2, image_size).to(device)
    optimizer = optim.SGD(model.parameters(), lr=cfg.lr, momentum=0.9)
    scaler = torch.amp.GradScaler("cuda", enabled=cfg.use_amp)

    scheduler = optim.lr_scheduler.LambdaLR(
        optimizer, 
        lr_lambda=lambda step: warmup_cosine_factor(step, cfg.warmup_steps, total_steps, cfg.warmup_factor, cfg.min_factor)
    )
    
    current_time_str = datetime.now().strftime("%Y%m%d-%H%M%S")
    runs_dir = Path(f"runs/{current_time_str}")
    runs_dir.mkdir(exist_ok=True, parents=True)

    num_epochs = cfg.num_epochs
    best_map = -1
    for i in range(num_epochs):
        train_one_epoch(model, train_loader, optimizer, scheduler, cfg.grad_clip_norm, scaler, device, i)
        metrics = evaluate(model, val_loader, cfg.use_amp, device, i)
        if metrics["map"] > best_map:
            torch.save(model.state_dict(), runs_dir / f"best.pt")
            best_map = metrics["map"]
            print(f"Best model found at epoch {i}. Save it in {runs_dir / f'best.pt'}")
        torch.save(model.state_dict(), runs_dir / "last.pt")
        print(f"Save model of epoch {i}. Save it in {runs_dir / 'last.pt'}")


if __name__ == "__main__":
    main()
