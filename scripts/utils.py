import os
import random
from functools import partial

import numpy as np
import timm
import torch
import torch.nn as nn
import torchmetrics
from torch.optim import AdamW
from torch.utils.data import DataLoader
from transformers import AutoModel, AutoTokenizer

from .dataset import MultimodalDataset, collate_fn, get_transforms


def seed_everything(seed: int):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)


def set_requires_grad(module: nn.Module, unfreeze_pattern="", verbose=False):
    if len(unfreeze_pattern) == 0:
        for _, param in module.named_parameters():
            param.requires_grad = False
        return

    pattern = unfreeze_pattern.split("|")

    for name, param in module.named_parameters():
        if any(name.startswith(p) for p in pattern):
            param.requires_grad = True
            if verbose:
                print(f"Разморожен слой: {name}")
        else:
            param.requires_grad = False


class MultimodalModel(nn.Module):
    def __init__(self, config):
        super().__init__()

        self.text_encoder = AutoModel.from_pretrained(config.TEXT_MODEL_NAME)

        self.image_encoder = timm.create_model(
            config.IMAGE_MODEL_NAME, pretrained=True, num_classes=0
        )

        self.text_projection = nn.Linear(
            self.text_encoder.config.hidden_size, config.HIDDEN_DIM
        )

        self.image_projection = nn.Linear(
            self.image_encoder.num_features, config.HIDDEN_DIM
        )

        self.mass_projection = nn.Sequential(
            nn.Linear(1, config.HIDDEN_DIM // 4), nn.ReLU()
        )

        fusion_dim = config.HIDDEN_DIM + config.HIDDEN_DIM // 4

        self.classifier = nn.Sequential(
            nn.Linear(fusion_dim, config.HIDDEN_DIM),
            nn.LayerNorm(config.HIDDEN_DIM),
            nn.ReLU(),
            nn.Dropout(0.15),
            nn.Linear(config.HIDDEN_DIM, 1),
        )

    def forward(self, input_ids, attention_mask, image, total_mass):
        text_features = self.text_encoder(
            input_ids=input_ids, attention_mask=attention_mask
        ).last_hidden_state[:, 0, :]

        image_features = self.image_encoder(image)

        text_emb = self.text_projection(text_features)
        image_emb = self.image_projection(image_features)

        mass = total_mass.unsqueeze(1)
        mass_emb = self.mass_projection(mass)

        multimodal = text_emb * image_emb
        fused_emb = torch.cat([multimodal, mass_emb], dim=1)

        output = self.classifier(fused_emb)

        return output.squeeze(1)


def validate(model, val_loader, device, criterion, mae_metric):
    model.eval()

    total_loss = 0.0
    mae_metric.reset()

    with torch.no_grad():
        for batch in val_loader:
            inputs = {
                "input_ids": batch["input_ids"].to(device),
                "attention_mask": batch["attention_mask"].to(device),
                "image": batch["image"].to(device),
                "total_mass": batch["total_mass"].to(device),
            }

            targets = batch["total_calories"].to(device)

            preds = model(**inputs)
            loss = criterion(preds, targets)

            total_loss += loss.item()
            mae_metric.update(preds, targets)

    avg_loss = total_loss / len(val_loader)
    mae = mae_metric.compute().item()

    return avg_loss, mae


def train(config, device):
    seed_everything(config.SEED)

    model = MultimodalModel(config).to(device)
    tokenizer = AutoTokenizer.from_pretrained(config.TEXT_MODEL_NAME)

    set_requires_grad(
        model.text_encoder,
        unfreeze_pattern=config.TEXT_MODEL_UNFREEZE,
        verbose=True,
    )

    set_requires_grad(
        model.image_encoder,
        unfreeze_pattern=config.IMAGE_MODEL_UNFREEZE,
        verbose=True,
    )

    optimizer = AdamW(
        [
            {"params": model.text_encoder.parameters(), "lr": config.TEXT_LR},
            {
                "params": model.image_encoder.parameters(),
                "lr": config.IMAGE_LR,
            },
            {
                "params": model.text_projection.parameters(),
                "lr": config.CLASSIFIER_LR,
            },
            {
                "params": model.image_projection.parameters(),
                "lr": config.CLASSIFIER_LR,
            },
            {
                "params": model.mass_projection.parameters(),
                "lr": config.CLASSIFIER_LR,
            },
            {
                "params": model.classifier.parameters(),
                "lr": config.CLASSIFIER_LR,
            },
        ]
    )

    criterion = nn.L1Loss()

    train_transforms = get_transforms(config, ds_type="train")
    val_transforms = get_transforms(config, ds_type="val")

    train_dataset = MultimodalDataset(
        config, train_transforms, ds_type="train"
    )
    val_dataset = MultimodalDataset(config, val_transforms, ds_type="val")

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=True,
        collate_fn=partial(collate_fn, tokenizer=tokenizer),
        num_workers=0,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        collate_fn=partial(collate_fn, tokenizer=tokenizer),
        num_workers=0,
    )

    train_mae_metric = torchmetrics.MeanAbsoluteError().to(device)
    val_mae_metric = torchmetrics.MeanAbsoluteError().to(device)

    best_val_mae = float("inf")

    print("Training started")

    for epoch in range(config.EPOCHS):
        model.train()

        total_loss = 0.0
        train_mae_metric.reset()

        for batch in train_loader:
            inputs = {
                "input_ids": batch["input_ids"].to(device),
                "attention_mask": batch["attention_mask"].to(device),
                "image": batch["image"].to(device),
                "total_mass": batch["total_mass"].to(device),
            }

            targets = batch["total_calories"].to(device)

            optimizer.zero_grad()

            preds = model(**inputs)
            loss = criterion(preds, targets)

            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            train_mae_metric.update(preds.detach(), targets)

        train_loss = total_loss / len(train_loader)
        train_mae = train_mae_metric.compute().item()

        val_loss, val_mae = validate(
            model, val_loader, device, criterion, val_mae_metric
        )

        print(
            f"Epoch {epoch + 1}/{config.EPOCHS} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Train density MAE: {train_mae * 1000:.2f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val density MAE: {val_mae * 1000:.2f}"
        )

        if val_mae < best_val_mae:
            best_val_mae = val_mae
            torch.save(model.state_dict(), config.SAVE_PATH)
            print(
                f"Новая лучшая модель сохранена. "
                f"Значение MAE (в шкале ккал/г): {best_val_mae * 1000:.2f}"
            )

    return model
