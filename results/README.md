# STL-10 · Evaluation notes

[Project overview](../README.md) · [Probe implementation](../src/probe.py) · [Predictions](predictions/) · [Training log](pretraining_loss.csv)

## Frozen teacher checkpoints

Each row uses a saved teacher from the same training run. The epoch numbers match the original attention gallery. These are four observations from one run, so the differences do not estimate variation across seeds.

| Epoch | Correct / 8,000 | Top-1 | Mean patches / 196 |
| ---: | ---: | ---: | ---: |
| [1](predictions/epoch_1.csv) | 2,223 | 27.79% | 105.14 |
| [10](predictions/epoch_10.csv) | 3,011 | 37.64% | 38.00 |
| [20](predictions/epoch_20.csv) | 3,557 | 44.46% | 27.33 |
| [30](predictions/epoch_30.csv) | 3,725 | 46.56% | 26.30 |

### How to read the two measurements

- **Classification.** Resize RGB images to 84 × 84 after scaling to float32 in [0, 1]. Apply the same deterministic transform to both splits. Extract the 192-dimensional CLS vector before the projection head. For each test image, retrieve the 20 nearest training vectors by cosine similarity and sum exp(similarity / 0.07) by class. Subtract the largest logit before exponentiation for numerical stability. Report top-1 accuracy over all 8,000 test images.
- **Attention concentration.** For each last-layer head, remove the CLS-to-CLS weight and renormalize the remaining 196 patch weights. Sort in descending order and count the fewest patches needed to reach 60% of the mass. Average over all six heads and all 8,000 images, giving 48,000 counts per checkpoint. A smaller count means more concentrated attention. It says nothing about whether those patches cover the correct object.
- **Scope.** Both measurements describe the same checkpoints. They cannot isolate the effect of local crops or establish a causal link between attention and classification. The test split is used for reporting at fixed epochs.

## Reproduce the table

From the repository root, run `python results/summarize.py` to recompute the table from the CSV files. Each row contains the zero-based test index, true label, predicted label and six per-head patch counts. Use `python results/summarize.py --plot results/trajectory.png` to redraw the chart.

For fresh inference, place the four teacher state dictionaries under `checkpoints/` as listed in [teachers.sha256](teachers.sha256). If the archive is available, extract `DINO_teachers.zip` at the project root. The script downloads the two labeled [STL-10 Parquet splits](https://huggingface.co/datasets/tanganke/stl10/tree/49ae7f94508f7feae62baf836db284306eab0b0f/data) and verifies SHA-256 hashes. They contain 500 training and 800 test images per class. The training labels are used only in the feature bank.

```bash
sha256sum -c results/teachers.sha256
for epoch in 1 10 20 30; do
  python -m src.probe --checkpoint "checkpoints/teacher_${epoch}_weights.pth" \
    --output "runs/epoch_${epoch}.csv"
done
python results/summarize.py --folder runs
```

The reported run used CPU float32, batches of 32 for extraction and 192 for voting. The final partial batch is included. Hardware and library versions can affect near-ties. The CSV check verifies arithmetic independently of model inference.

## Training setup

| Component | Setting |
| --- | --- |
| Data | STL-10 unlabeled split for 30 epochs, batch size 192 |
| Backbone | 8 transformer blocks, width 192, 6 heads, 6 × 6 patches, MLP width 768 |
| Views | Teacher sees two 84 × 84 crops. Student sees both and two 36 × 36 crops. |
| Objective | Six cross-view terms, 150 outputs, student / teacher temperatures 0.10 / 0.04 |
| Updates | Teacher EMA 0.996, center momentum 0.9 |
| Optimization | AdamW, weight decay 0.001, three warmup epochs to 0.0005, cosine decay to 0.00001 |

The [30 logged epoch losses](pretraining_loss.csv) were transcribed from the original notebook output. The training code applies each random transform to an entire batch, sharing parameters within that view. This is a small-scale implementation of the DINO idea. Its settings differ from the original paper.

## Selected historical attention maps

| Test image | Epoch 1 | Epoch 10 | Epoch 20 | Epoch 30 |
| --- | --- | --- | --- | --- |
| 1154 | ![Sample 1154 at epoch 1](attention_maps/1154_1.png) | ![Sample 1154 at epoch 10](attention_maps/1154_10.png) | ![Sample 1154 at epoch 20](attention_maps/1154_20.png) | ![Sample 1154 at epoch 30](attention_maps/1154_30.png) |
| 2143 | ![Sample 2143 at epoch 1](attention_maps/2143_1.png) | ![Sample 2143 at epoch 10](attention_maps/2143_10.png) | ![Sample 2143 at epoch 20](attention_maps/2143_20.png) | ![Sample 2143 at epoch 30](attention_maps/2143_30.png) |
| 2767 | ![Sample 2767 at epoch 1](attention_maps/2767_1.png) | ![Sample 2767 at epoch 10](attention_maps/2767_10.png) | ![Sample 2767 at epoch 20](attention_maps/2767_20.png) | ![Sample 2767 at epoch 30](attention_maps/2767_30.png) |

The original gallery uses manually selected heads. The overlay threshold was applied to patch weights after dropping CLS without renormalizing. The numerical analysis above uses all heads and renormalizes first. The two displays therefore use different conventions. The [notebook](../notebooks/DINO_Style_Self_Supervised_Learning_from_Scratch.ipynb) can display all six heads under the new convention.

## Why the earlier comparison is excluded

The original k-NN code allocated a single vote row per batch and used random transformations for the feature bank. The scratch baseline used an MLP while fine-tuning used a linear head. One notebook cell also divided test hits by the training-set size. These issues prevent a clean interpretation of the historical Mini-ImageNet comparison and the multi-crop ablation.

The revised training paths use the same linear head and optimization schedule for both initializations. The notebook rebuilds the shuffled loader with a fixed seed for each arm and explicitly unfreezes the fine-tuned backbone. A matched supervised rerun and a paired global-only run remain open experiments.
