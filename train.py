"""Train the classifier and evaluate on test set."""

from __future__ import annotations

import argparse

import torch
import torch.nn as nn
from torch.optim import Adam

from data_utils import MAX_PATCHES, make_dataloaders
from model import NaViTClassifier


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    # Accumulate on-device to avoid per-batch MPS syncs from .item()
    total_loss = torch.zeros((), device=device)
    correct = torch.zeros((), device=device)
    total = 0
    for patches, mask, labels in loader:
        patches = patches.to(device, non_blocking=True)
        mask = mask.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        preds = model(patches, mask)
        loss = criterion(preds, labels)
        total_loss += loss.detach() * labels.size(0)

        predicted = (preds >= 0.5).float()
        correct += (predicted == labels).sum()
        total += labels.size(0)

    return total_loss.item() / max(total, 1), correct.item() / max(total, 1)


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = torch.zeros((), device=device)
    correct = torch.zeros((), device=device)
    total = 0
    for patches, mask, labels in loader:
        patches = patches.to(device, non_blocking=True)
        mask = mask.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        preds = model(patches, mask)
        loss = criterion(preds, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.detach() * labels.size(0)
        predicted = (preds.detach() >= 0.5).float()
        correct += (predicted == labels).sum()
        total += labels.size(0)

    return total_loss.item() / max(total, 1), correct.item() / max(total, 1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--max-patches", type=int, default=MAX_PATCHES)
    parser.add_argument("--save-path", type=str, default="./model.pt")
    args = parser.parse_args()

    device = get_device()
    print(f"Using device: {device}", flush=True)

    train_loader, val_loader, test_loader = make_dataloaders(
        batch_size=args.batch_size,
        max_patches=args.max_patches,
    )
    print(
        f"Train batches: {len(train_loader)}, "
        f"Val batches: {len(val_loader)}, "
        f"Test batches: {len(test_loader)}",
        flush=True,
    )

    model = NaViTClassifier(max_patches=args.max_patches).to(device)
    criterion = nn.BCELoss()
    optimizer = Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device
        )
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)
        print(
            f"Epoch {epoch:02d}/{args.epochs} | "
            f"train loss {train_loss:.4f} acc {train_acc:.4f} | "
            f"val loss {val_loss:.4f} acc {val_acc:.4f}",
            flush=True,
        )

    test_loss, test_acc = evaluate(model, test_loader, criterion, device)
    print(f"Test loss {test_loss:.4f} | Test accuracy {test_acc:.4f}", flush=True)

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "max_patches": args.max_patches,
        },
        args.save_path,
    )
    print(f"Saved weights to {args.save_path}", flush=True)


if __name__ == "__main__":
    main()
