"""Evaluate a frozen teacher on STL-10. See results/README.md for data provenance."""
import argparse
import hashlib
import io
import json
from pathlib import Path

import torch
from torchvision.transforms import v2
from PIL import Image

from .vit import VisionTransformer


def build_vit():
    return VisionTransformer(84, 3, 6, 192, 6, 768, 0.1, 8)


def load_teacher(path, device):
    model = build_vit()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.to(device).eval().requires_grad_(False)


def eval_transform():
    return v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True),
                       v2.Resize((84, 84), antialias=True)])


def parquet_batches(path, batch_size):
    import pyarrow.parquet as pq
    transform = eval_transform()
    for batch in pq.ParquetFile(path).iter_batches(batch_size=batch_size):
        rows = batch.to_pylist()
        images = [transform(Image.open(io.BytesIO(r["image"]["bytes"])).convert("RGB"))
                  for r in rows]
        yield torch.stack(images), torch.tensor([r["label"] for r in rows])


def patch_counts(attention, mass=0.60):
    """Fewest patches covering the given share of non-CLS attention, per head."""
    patches = attention[:, :, 0, 1:].float()
    weights = patches / patches.sum(-1, keepdim=True).clamp_min(1e-12)
    return (weights.sort(descending=True).values.cumsum(-1) < mass).sum(-1) + 1


@torch.inference_mode()
def extract(model, batches, device, track_attention=False):
    features, labels, counts = [], [], []
    layer = model.Encoder.EncBlcockList[-1].Attention
    previous = layer.save_attention
    layer.save_attention = track_attention
    try:
        for x, y in batches:
            features.append(model(x.to(device)).cpu())
            labels.append(y.cpu())
            if track_attention:
                counts.append(patch_counts(layer.attention_map).cpu())
                layer.attention_map = None
    finally:
        layer.save_attention = previous
        layer.attention_map = None
    return torch.cat(features), torch.cat(labels), torch.cat(counts) if counts else None


REVISION = "49ae7f94508f7feae62baf836db284306eab0b0f"
DIGESTS = {
    "train": "b450f19e41454731be0bcddc7093fcf9793fe9b64ea795e6ef18ca77f34c353d",
    "test": "298b23e983c755dfba2c69dec181340221deb1a5ad6651990c7c5c559fb892be",
}


def data_path(folder, split):
    import urllib.request
    path = folder / f"{split}.parquet"
    if not path.exists():
        folder.mkdir(parents=True, exist_ok=True)
        url = (f"https://huggingface.co/datasets/tanganke/stl10/resolve/{REVISION}/"
               f"data/{split}-00000-of-00001.parquet")
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(url, tmp)
        if hashlib.sha256(tmp.read_bytes()).hexdigest() != DIGESTS[split]:
            raise ValueError(f"Unexpected file digest for {tmp}")
        tmp.replace(path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != DIGESTS[split]:
        raise ValueError(f"Unexpected file digest for {path}")
    return path


def score(train, test, path):
    import csv
    from .evaluation import weighted_knn

    bank, labels, _ = train
    queries, targets, counts = test
    if (len(bank), len(queries), tuple(counts.shape)) != (5000, 8000, (8000, 6)):
        raise ValueError("Expected the complete STL-10 splits and six attention heads")
    pred = torch.cat([weighted_knn(bank, labels, x, 10) for x in queries.split(192)])
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["index", "label", "prediction", *[f"head_{i+1}" for i in range(6)]])
        for i, (y, p, row) in enumerate(zip(targets.tolist(), pred.tolist(), counts.tolist())):
            writer.writerow([i, y, p, *row])
    correct = int((pred == targets).sum())
    return dict(correct=correct, total=len(pred), accuracy=correct / len(pred),
                mean_patches=counts.double().mean().item())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("data/stl10-parquet"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    model = load_teacher(args.checkpoint, args.device)
    splits = [extract(model, parquet_batches(data_path(args.data, split), args.batch_size),
                      args.device, track_attention=(split == "test"))
              for split in ("train", "test")]
    result = score(*splits, args.output)
    result["sha256"] = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
