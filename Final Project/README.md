# Deepfake Video Detection Using a CNN–LSTM Hybrid Model

**ARTI 502 — Deep Learning | Group 3 | Imam Abdulrahman Bin Faisal University | November 2026**

**Team:** Mohammad Abdalrouf M. Alnaghmoush, Faisal Adel Mohammad Jahlan, Fahad Saad Saleh Almoeili, and Abdullah Raed Mohammed Aldalgan. **Supervisor:** Dr. Ito Wasito.

## What this repository contains

An executed **CNN–LSTM** deepfake video detector with a frame-level **ConvNeXt-Tiny CNN baseline** and a follow-up comparison against BiGRU, Transformer, and TemporalConv architectures.

- [Initial CNN and CNN–LSTM Colab experiment](notebooks/01_ConvNeXt_CNN_LSTM_Initial.ipynb) — full preprocessing/training/evaluation code and recorded outputs.
- [L4 Colab upgrade experiment](notebooks/02_ConvNeXt_Temporal_Upgrade_L4.ipynb) — corrected BF16/FP16, six CNN continuation epochs, 8 temporal configurations, validation selection, saved outputs and exploratory test analysis.
- [Final academic report (PDF)](report/ARTI502_Deepfake_Final_Project_Report_Group3.pdf) / [Word](report/ARTI502_Deepfake_Final_Project_Report_Group3.docx).
- [Initial experiment outputs](results/initial/) / [upgrade outputs](results/upgrade/) and [figures](figures/).
- [Verification script](verify_results.py) to recalculate published test results without the private videos/checkpoints.

## Actual experimental results

All results are on **280 video-level test samples** (140 real + 140 manipulated) from FaceForensics++ original/Deepfakes **c23**.

| Model | Test accuracy | Correct / 280 | F1 | ROC-AUC |
|---|---:|---:|---:|---:|
| CNN-only (initial) | 94.64% | 265 | 0.9477 | 0.9810 |
| **CNN–LSTM (main project)** | **95.36%** | **267** | **0.9550** | **0.9838** |
| CNN-only (upgraded) | 95.36% | 267 | 0.9547 | 0.9840 |
| CNN–BiLSTM (upgraded) | 95.36% | 267 | 0.9550 | 0.9868 |
| TemporalConv (exploratory upgrade) | **95.71%** | **268** | **0.9577** | **0.9876** |

**Essential limitation:** The **central project method** remains CNN–LSTM; the 95.71% score belongs to the *separate TemporalConv experiment*. The upgrade was evaluated on the **same previously inspected 280-video test set**; it is *exploratory* and **not an independent blind evaluation**. The one-video increase is not statistically persuasive (exact paired McNemar p = 1.0). **99% was not achieved**.

The exploratory TemporalConv confusion counts were TN 132, FP 8, FN 4, TP 136 (95% Wilson accuracy interval approximately 92.66–97.53%).

## Data and methods

- **2,000 authorized videos:** 1,000 real and 1,000 Deepfakes. Official **source-disjoint** train/validation/test partitions: 1,440 / 280 / 280; class counts are in [data_split_counts.csv](results/data_split_counts.csv).
- **16 sampled detected-face crops** per video, resized to **224×224**. ConvNeXt-Tiny extracts 768-dimensional features; bidirectional LSTM + attention provides the main temporal classifier.
- Experiment was run in Google Colab on **NVIDIA L4, 22 GiB VRAM**, using PyTorch **2.14.1+cu130**, Torchvision **0.29.1+cu130**, **BF16**, primary seed **42**.
- The upgrade continued ConvNeXt fine-tuning for **6 epochs** and compared **BiLSTM, BiGRU, Transformer and TemporalConv** under two seeds each.
- Checkpoints and selection thresholds were chosen from validation results; consult the frozen-selection JSON files for full details.

## How to reproduce

1. Obtain authorized **FaceForensics++** access from the dataset owners and follow the [official download instructions](https://github.com/ondyari/FaceForensics/blob/master/dataset/README.md). The approved server used here was `--server EU2`. Do not copy videos from this repository; they are intentionally absent.
2. Open notebook **01** in Google Colab on a CUDA GPU, mount your Google Drive, and follow its preprocessing/data download steps. It writes results and checkpoints to `MyDrive/ARTI502_Deepfake_Advanced/`.
3. Only after notebook **01** has saved the CNN weights, feature caches, processed manifest, and cropped sequences, run notebook **02** using the same Drive account. Notebook **02** writes the continuation and temporal models into `MyDrive/ARTI502_Deepfake_Upgrade99_Fixed/`.
4. The model checkpoints and cached embeddings are **not in GitHub**; rerunning depends on their presence in Drive or on redoing initial training with authorized data. Google Colab's torch/torchvision pair should be kept compatible with its GPU; the notebook uses FP16 for pre-Ampere cards such as T4 and BF16 for L4.
5. For a fast metrics-only verification, install the packages in `requirements.txt` and run `python verify_results.py`; no FF++ videos or CUDA are needed.

Do not rerun training merely to inspect the original figures and recorded results: those are already under `figures/` and `results/`.

![Initial CNN versus CNN-LSTM confusion](figures/initial_confusion_matrices.png)

![Exploratory upgraded models](figures/upgrade_confusion_matrices.png)

![Exploratory upgrade ROC](figures/upgrade_roc_curves.png)

## Data governance and limitations

We intentionally exclude FF++ original videos, face crops, large learned checkpoints, cached embeddings, credentials and manifests containing personal/local filesystem paths. The prediction CSVs contain *video IDs and numerical predictions*, not the source media. Scores are probabilistic research outputs, **not proof of authenticity**. There is no reported independent Celeb-DF or unseen-manipulation evaluation; a fresh external test is needed before making broader claims.

[Data access details](DATA_ACCESS.md) · [Result provenance](results/README.md)
