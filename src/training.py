"""Training entry points shared by the notebook and tests."""
import copy
from pathlib import Path

import torch
from torch import nn

from .dino import augmentation, update_teacher, dino_loss
from .modules.heads import ProjHead, LinearClassifier
from .probe import build_vit


def _schedule(optimizer, epochs, warmup):
    if epochs < 1:
        raise ValueError("epochs must be positive")
    if epochs <= warmup:
        return torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=0.1, total_iters=epochs)
    linear = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=0.1, total_iters=warmup)
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs - warmup, eta_min=1e-5)
    return torch.optim.lr_scheduler.SequentialLR(optimizer, [linear, cosine], [warmup])


def cross_view_loss(student_logits, teacher_logits, center):
    """Teacher sees the first two (global) views. Skip identical views."""
    if len(teacher_logits) != 2 or len(student_logits) not in (2, 4):
        raise ValueError("Expected two teacher views and two or four student views")
    terms = [dino_loss(s, t.detach(), center, 0.1, 0.04)
             for i, t in enumerate(teacher_logits)
             for j, s in enumerate(student_logits) if i != j]
    return torch.stack(terms).mean()


def pretrain_dino(unlabeled_dataloader, device, *, epochs=30, multi_crop=True, save_dir=None):
    student = build_vit().to(device).train()
    student_head = ProjHead(192, 768, 150).to(device).train()
    teacher = copy.deepcopy(student).requires_grad_(False).eval()
    teacher_head = copy.deepcopy(student_head).requires_grad_(False).eval()
    center = torch.zeros(150, device=device)
    optimizer = torch.optim.AdamW([*student.parameters(), *student_head.parameters()],
                                  lr=5e-4, weight_decay=1e-3)
    scheduler = _schedule(optimizer, epochs, 3)
    sizes = (84, 84, 36, 36) if multi_crop else (84, 84)
    for epoch in range(1, epochs + 1):
        total = 0.0
        for x, _ in unlabeled_dataloader:
            # Keep the original batch-shared transform parameters per view.
            views = [augmentation(x, size).to(device) for size in sizes]
            optimizer.zero_grad(set_to_none=True)
            with torch.no_grad():
                targets = [teacher_head(teacher(v)) for v in views[:2]]
            predictions = [student_head(student(v)) for v in views]
            loss = cross_view_loss(predictions, targets, center)
            loss.backward()
            optimizer.step()
            with torch.no_grad():
                update_teacher(teacher, student, 0.996)
                update_teacher(teacher_head, student_head, 0.996)
                center.lerp_(torch.cat(targets).mean(0), 0.1)
            total += loss.item()
        print(f"epoch {epoch} loss {total / len(unlabeled_dataloader):.6f}")
        scheduler.step()
        if save_dir is not None and (epoch in (1, 10, 20, 30) or epoch == epochs):
            Path(save_dir).mkdir(parents=True, exist_ok=True)
            torch.save(teacher.state_dict(), Path(save_dir) / f"teacher_{epoch}_weights.pth")
    return student, teacher, student_head, teacher_head


def pretrain_dino_global_only(unlabeled_dataloader, device, **kwargs):
    return pretrain_dino(unlabeled_dataloader, device, multi_crop=False, **kwargs)


def _supervised(model, loader, device, num_classes, *, frozen, epochs, seed):
    # The notebook recreates the loader with the same shuffle seed for each arm.
    torch.manual_seed(seed)
    head = LinearClassifier(model.d_model, num_classes).to(device)
    if frozen:
        model.to(device).eval()
        params = list(head.parameters())
    else:
        model.to(device).requires_grad_(True).train()
        params = [*model.parameters(), *head.parameters()]
    optimizer = torch.optim.AdamW(params, lr=5e-4, weight_decay=0.0 if frozen else 1e-3)
    scheduler = _schedule(optimizer, epochs, 4)
    for epoch in range(1, epochs + 1):
        total = 0.0
        for x, y in loader:
            optimizer.zero_grad(set_to_none=True)
            with torch.set_grad_enabled(not frozen):
                features = model(x.to(device))
            loss = nn.functional.cross_entropy(head(features), y.to(device))
            loss.backward()
            optimizer.step()
            total += loss.item()
        scheduler.step()
        if epoch % 10 == 0:
            print(f"epoch {epoch} loss {total / len(loader):.6f}")
    return model, head


def train_linear_probe(teacher, train_dataloader, device, num_classes, *, epochs=40, seed=0):
    return _supervised(teacher, train_dataloader, device, num_classes,
                       frozen=True, epochs=epochs, seed=seed)[1]


def fine_tune(teacher, train_dataloader, device, num_classes, *, epochs=40, seed=0):
    """Updates the supplied model in place, including a previously frozen teacher."""
    return _supervised(teacher, train_dataloader, device, num_classes,
                       frozen=False, epochs=epochs, seed=seed)


def train_random_vit(train_dataloader, device, num_classes, *, epochs=40, seed=0):
    torch.manual_seed(seed)
    return fine_tune(build_vit(), train_dataloader, device, num_classes, epochs=epochs, seed=seed)
