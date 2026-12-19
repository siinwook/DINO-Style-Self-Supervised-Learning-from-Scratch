"""Accuracy is a fraction over the examples actually visited by the loader."""
import torch
import torch.nn.functional as F


@torch.inference_mode()
def forward_features(model, dataloader, device):
    model.eval()
    features, labels = [], []
    for x, y in dataloader:
        features.append(model(x.to(device)))
        labels.append(y.to(device).long().reshape(-1))
    if not features:
        raise ValueError("Empty feature bank")
    return torch.cat(features), torch.cat(labels)


@torch.inference_mode()
def weighted_knn(bank, labels, queries, num_classes, k=20, temperature=0.07):
    """Cosine neighbors, with one independent weighted vote per query."""
    if not 1 <= k <= len(bank) or temperature <= 0:
        raise ValueError("Require 1 <= k <= bank size and positive temperature")
    labels = labels.long().reshape(-1)
    if len(labels) != len(bank) or labels.min() < 0 or labels.max() >= num_classes:
        raise ValueError("Expected one valid class ID per bank vector")
    similarities = F.normalize(queries.float(), dim=-1) @ F.normalize(bank.float(), dim=-1).T
    vals, idx = similarities.topk(k, dim=1)
    # Subtracting the row maximum scales all votes in that row equally.
    weights = ((vals - vals[:, :1]) / temperature).exp()
    scores = weights.new_zeros((len(queries), num_classes))
    scores.scatter_add_(1, labels[idx], weights)
    return scores.argmax(1)


@torch.inference_mode()
def _accuracy(predict, loader, device):
    correct = seen = 0
    for x, y in loader:
        target = y.to(device).reshape(-1)
        pred = predict(x.to(device))
        if pred.shape != target.shape:
            raise ValueError("Expected one prediction per label")
        correct += int((pred == target).sum())
        seen += len(target)
    if not seen:
        raise ValueError("Empty evaluation loader")
    return correct / seen


@torch.inference_mode()
def knn_eval(model, train_dataloader, test_dataloader, num_classes, device, k=20, temperature=0.07):
    bank, labels = forward_features(model, train_dataloader, device)

    def predict(x):
        return weighted_knn(bank, labels, model(x), num_classes, k, temperature)

    return _accuracy(predict, test_dataloader, device)


@torch.inference_mode()
def eval_classifier(model, classifier, test_dataloader, test_dataset=None, device="cpu"):
    """Keep the old test_dataset argument for callers using the original signature."""
    model.eval()
    classifier.eval()
    return _accuracy(lambda x: classifier(model(x)).argmax(1), test_dataloader, device)
