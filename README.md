# Teaching uStyle to See Clothes: Deep Auto-Tagging and "Find Similar" Search

Final project for CSC 4851/6851 Intro to Deep Learning (Georgia State University, Fall 2026). Ethan Fountain.

Trains image models to predict five labels for a clothing photo (article type, master category, colour, usage, season), as a replacement for the paid API call that [uStyle](https://ustyle.fashion) uses today, and uses the learned features for "find similar" search.

## What's in here

| File | Contents |
|---|---|
| `uStyle_DeepLearning.ipynb` | The whole pipeline: data loading, 17 training runs, retrieval evaluation, figures and a photo-upload demo |
| `results/results.json` | Every metric reported in the paper |
| `results/figs/` | All figures in the report |
| `report.pdf` | Final report |

## How to run

1. Open `uStyle_DeepLearning.ipynb` in [Google Colab](https://colab.research.google.com) (File, then Upload notebook).
2. Choose **Runtime, then Change runtime type, then T4 GPU**.
3. Choose **Runtime, then Run all**.

It takes about 17 minutes on a free T4. The dataset ([Fashion Product Images (small)](https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-small), 44,072 images) downloads automatically from the Hugging Face mirror `ashraq/fashion-product-images-small`, and no account is needed. At the end the notebook prints a results summary and downloads `results.zip`. The last cell lets you upload your own clothing photos to see predicted tags and the most similar catalogue items.

The notebook also runs on Kaggle (GPU T4, Internet on, with the dataset attached as input).

## Main results (test set, 6,611 images)

| Model | Article-type acc. | Article-type macro-F1 | Params | CPU ms/img |
|---|---|---|---|---|
| CNN from scratch | 68.6% | 0.29 | 1.2M | 19.0 |
| ResNet-18 (ImageNet) | 84.8% | 0.62 | 11.2M | 26.8 |
| DeiT-Tiny (ImageNet) | 83.4% | 0.59 | 5.5M | 18.1 |
| ResNet-18 + class-weighted CE (3 seeds) | 85.4% | 0.75 | 11.2M | 26.8 |

"Find similar" precision@5: ImageNet features 23.1%, fine-tuned features 43.5%, triplet head 40.8%.

## Settings

128×128 input, batch 256, 4 epochs, AdamW with a one-cycle schedule, mixed precision, seeds 0, 1 and 2 for the ablations. See Section 5 of the report for details.
