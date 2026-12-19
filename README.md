# DINO from scratch on STL-10

**How do image features and patch attention change as a small Vision Transformer learns without labels?**

I trained a DINO-style ViT for 30 epochs on the unlabeled split of STL-10. I then evaluated four saved EMA teachers with the same frozen k-NN probe and measured how each attention head distributed its weight across image patches.

[Evaluation notes](results/README.md) · [Per-image results](results/predictions/) · [Training code](src/training.py) · [Notebook](notebooks/DINO_Style_Self_Supervised_Learning_from_Scratch.ipynb)

![STL-10 frozen k-NN accuracy and patch counts at epochs 1, 10, 20 and 30](results/trajectory.png)

| STL-10 test set | Epoch 1 | Epoch 30 |
| --- | ---: | ---: |
| Frozen 20-NN accuracy | 27.79% | **46.56%** |
| Mean patches covering 60% of attention | 105.1 | **26.3** |

By epoch 30, the k-NN classifier correctly labeled **3,725 of 8,000** test images using a bank of 5,000 training images. Across the six heads, the mean patch count fell from 105 to 26 out of 196.

These measurements come from a single training run. Attention concentration measures how broadly a head distributes its weight. It cannot establish object localization quality or explain the accuracy change.

## Implementation

- **Backbone** · An eight-block ViT with six heads, 192-dimensional tokens and 6 × 6 patches. Position embeddings are interpolated for local views.
- **Self-distillation** · The EMA teacher sees two global views. The student sees the same views and two local crops. The loss averages six cross-view terms with centered, sharpened teacher targets.
- **Evaluation** · The same deterministic preprocessing is used for both feature bank and queries. The attention statistic covers all six heads on all test images. The [original gallery](results/README.md#selected-historical-attention-maps) shows selected examples.

## Check the results

Recompute the table from the saved predictions with Python alone.

```bash
python results/summarize.py
```

For model inference or training, use Python 3.10+ with a compatible PyTorch and torchvision pair.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

See [inference instructions](results/README.md#reproduce-the-table) for the checkpoint layout and dataset checksums. The notebook defaults to an offline check. Training and downloads are opt-in.

## Follow-up

In [Amplified Gram Anchoring](https://github.com/siinwook/Amplified-Gram-Anchoring), I investigated a related question at the patch level. Can strengthening selected patch-to-patch similarities improve dense prediction?

Based on [Caron et al., *Emerging Properties in Self-Supervised Vision Transformers*, ICCV 2021](https://arxiv.org/abs/2104.14294).
