"""Show CLS attention across all heads without selecting one by eye."""
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from .probe import patch_counts


@torch.inference_mode()
def attention_masks(model, image, device, mass=0.6):
    if not 0 < mass < 1:
        raise ValueError("mass must lie between 0 and 1")
    model.to(device).eval()
    layer = model.Encoder.EncBlcockList[-1].Attention
    previous = layer.save_attention
    try:
        layer.save_attention = True
        model(image.unsqueeze(0).to(device))
        weights = layer.attention_map[0, :, 0, 1:]
        counts = patch_counts(layer.attention_map, mass)[0]
        ranks = weights.argsort(-1, descending=True).argsort(-1)
        masks = (ranks < counts[:, None]).float()
        h, w = image.shape[-2:]
        masks = masks.reshape(-1, 1, h // model.patch_size, w // model.patch_size)
        pixels = F.interpolate(masks, size=(h, w), mode="nearest")
        return pixels[:, 0].cpu(), counts.cpu()
    finally:
        layer.attention_map = None
        layer.save_attention = previous


def visualize_attention_map(model, image, idx, device):
    masks, counts = attention_masks(model, image, device)
    fig, axes = plt.subplots(1, len(masks) + 1, figsize=(14, 2.5), layout="constrained")
    for i, ax in enumerate(axes):
        ax.imshow(image.permute(1, 2, 0).cpu())
        ax.set_axis_off()
        if i:
            ax.imshow(masks[i - 1], alpha=0.45, vmin=0, vmax=1, cmap="viridis")
            ax.set_title(f"Head {i} · {int(counts[i-1])}")
        else:
            ax.set_title(f"Image {idx}")
    return fig
