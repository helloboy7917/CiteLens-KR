"""Train and evaluate an NLI classifier from prepared batches."""

from math import isfinite

import torch
from torch.utils.data import DataLoader

from .config import LABELS


def train_epoch(model, batches: DataLoader, optimizer, device: torch.device) -> dict:
    model.train()
    total_loss = 0.0
    count = 0

    for batch in batches:
        batch = batch.to(device)
        optimizer.zero_grad(set_to_none=True)
        loss = model(**batch).loss
        loss_value = loss.item()
        if not isfinite(loss_value):
            raise RuntimeError("Training loss became nonfinite")
        loss.backward()
        optimizer.step()

        batch_size = batch["labels"].numel()
        total_loss += loss_value * batch_size
        count += batch_size

    optimizer.zero_grad(set_to_none=True)
    return {"loss": total_loss / count, "optimizer_steps": len(batches)}


def classification_scores(confusion: torch.Tensor) -> dict[str, float]:
    """Compute accuracy and Macro-F1 over the three fixed NLI classes."""
    true_positives = confusion.diagonal()
    supports = confusion.sum(dim=1) + confusion.sum(dim=0)
    f1 = 2 * true_positives / supports.clamp_min(1)
    return {
        "accuracy": (true_positives.sum() / confusion.sum()).item(),
        "macro_f1": f1.mean().item(),
    }


@torch.no_grad()
def evaluate(model, batches: DataLoader, device: torch.device) -> dict[str, float]:
    model.eval()
    classes = len(LABELS)
    confusion = torch.zeros((classes, classes), dtype=torch.long)
    total_loss = 0.0

    for batch in batches:
        batch = batch.to(device)
        output = model(**batch)
        labels = batch["labels"]
        loss_value = output.loss.item()
        if not isfinite(loss_value):
            raise RuntimeError("Validation loss became nonfinite")
        total_loss += loss_value * labels.numel()

        predictions = output.logits.argmax(dim=1)
        indices = (labels * classes + predictions).cpu()
        confusion += torch.bincount(indices, minlength=classes**2).reshape(classes, classes)

    return {"loss": total_loss / confusion.sum().item(), **classification_scores(confusion)}
