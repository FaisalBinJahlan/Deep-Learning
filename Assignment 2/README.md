# ARTI 502 Assignment 2

Training and testing convolutional neural networks on CIFAR-10 with PyTorch.

The validation-selected ensemble achieved **99.37% on the official 10,000-image test set** (9,937 correct). Its **validation accuracy was 99.62%** on 5,000 separate images. These are different evaluation sets. Results below are extracted from the saved outputs of the executed Google Colab notebook; packaging did not rerun training.

## Group 3

| Member | Academic ID |
|---|---|
| MOHAMMAD ABDALROUF M ALNAGHMOUS | 2230004028 |
| FAISAL ADEL MOHAMMAD JAHLAN | 2230004102 |
| FAHAD SAAD SALEH ALMOEILI | 2230004459 |
| ABDULLAH RAED MOHAMMED ALDALGAN | 2230003902 |

## Measured results

| Evaluation | Accuracy | Cross entropy | Correct / total |
|---|---:|---:|---:|
| Baseline test | 77.86% | 0.652656 | 7,786 / 10,000 |
| Validation-selected WideResNet scratch reference test | 97.02% | 0.133290 | 9,702 / 10,000 |
| Final ensemble validation | 99.62% | 0.069044 | 4,981 / 5,000 |
| Final ensemble clean training | 99.98% | 0.056043 | 44,991 / 45,000 |
| **Final ensemble test** | **99.37%** | **0.074159** | **9,937 / 10,000** |

The recomputed 95% Wilson interval for test accuracy is 99.19%-99.51%. The train minus validation gap is 0.36 percentage points; the train minus test gap is 0.61 points. These observations do not prove the absence of overfitting. Losses in this table retain the six decimals printed in the notebook.

![Official test confusion matrix](evidence/dark/confusion_matrix.png)

## Method and evaluation policy

- The official 50,000-image training set is split into 45,000 training and 5,000 validation images, stratified with seed 42. The official 10,000-image test split is reserved for final evaluation.
- Scratch normalization statistics use training pixels only. Random training augmentation is excluded from validation and test.
- BasicCNN explicitly implements convolution and max pooling. Six short comparisons use 15 epochs each. WideResNet uses 200 epochs; each transfer recipe uses 40 epochs. These longer extensions are not equal-budget architecture ablations.
- The transfer models use ConvNeXt-Base weights pretrained on ImageNet-22K then fine-tuned on ImageNet-1K. The final ensemble is not a from-scratch CIFAR-only result.
- Validation selects checkpoints, inference size, horizontal-flip averaging and ensemble weights. The code freezes selection before official test evaluation. Test curves are retrospective diagnostics and must not be used to change the winner.
- Saved component curves identify transfer model 08 at 224 pixels without flip averaging and model 09 at 224 pixels with flip averaging. The notebook does not print the exact blend weights. The original `selection_frozen.json` in Drive is needed to reconstruct that exact blend.

## Experiment findings

| Experiment | Best validation accuracy |
|---|---:|
| BasicCNN without augmentation | 77.90% |
| BasicCNN with basic augmentation | 76.52% |
| Lower learning rate | 73.10% |
| Deeper CNN | 88.12% |
| Smaller batch | 77.56% |
| All suggested augmentations | 70.36% |
| WideResNet from scratch | 97.38% |
| ConvNeXt moderate recipe | 99.60% |
| ConvNeXt stronger recipe and seed 123 | 99.54% |

Within the short comparisons, deeper architecture improved validation accuracy by 11.60 points over the basic-augmentation reference. Basic augmentation reduced accuracy by 1.38 points versus the no-augmentation baseline; stacking all suggested augmentations reduced it by 6.16 points versus basic augmentation. These findings apply to this budget and recipe, not to augmentation in general. The two transfer recipes change both seed and augmentation strength, so they are not a seed-only comparison.

## Files

- `ARTI_502_Assignment_2_Colab.ipynb`: executed notebook with introductory and handoff Markdown refreshed; code, metadata and saved outputs unchanged. The original is preserved byte for byte in `evidence/original_executed_notebook.ipynb`.
- `assignment_2_cifar.py`: source export with identical notebook function and class definitions; no automatic training on import.
- `REPORT.md` and `reports/ARTI502_Assignment2_Report.pdf`: completed report and printable version.
- `figures/`: PNG outputs extracted directly from the notebook.
- `evidence/`: saved textual outputs and code images. The original user-supplied dataset screenshot and dark notebook-style renderings of recorded code and outputs are in `evidence/dark/`. Renderings are distinguished from original screenshots in `reports/DESIGN_PROVENANCE.json`.
- `results/`: metrics, leaderboard, plan, environment and provenance extracted from saved outputs.
- `VERIFICATION.json`: packaging checks and their limits.
- `tools/verify_submission.py`: verification without importing PyTorch or executing training.
- `tools/import_colab_evidence.py`: safe optional import of the original results ZIP when available.

## Run in Google Colab

1. Upload the notebook to Colab and select a GPU runtime. It is self-contained.
2. Review the settings. The recorded run used `maximum`, external pretraining enabled and fast mode enabled on an A100 40 GB GPU.
3. Keep Drive enabled. Existing results in the original run directory are reused. Read saved results before starting any expensive new training.
4. To reproduce training, run the notebook cells in order. The maximum plan can require multiple sessions. No runtime or exact accuracy is guaranteed.
5. Keep the validation-selected predictor fixed after accessing test results. For a new study, use an appropriately independent evaluation protocol.

The notebook uses Colab's matched PyTorch/Torchvision pair. `requirements.txt` lists supporting libraries, and `requirements-observed.txt` records the versions printed in the measured run. Fast mode permits nondeterministic kernels; seeds do not guarantee bitwise or cross-device reproducibility.

## Verification and evidence limits

From the repository root, run `python tools/verify_submission.py`. It checks notebook code syntax, definition parity, preserved output metrics, confusion-matrix totals, embedded figure hashes and the file manifest. It does not rerun model training or certify historical execution order.

The original Drive `results_for_review.zip`, exact frozen ensemble weights, checkpoint hashes, prediction arrays and per-epoch histories were not supplied with this notebook. Their absence is recorded in `results/provenance.json`. Reconstructed metrics files are clearly identified and are not presented as the original Drive JSON files. The final evaluation output and confusion matrix agree, but predictions cannot be independently recomputed without the original evidence and weights.

For the optional original ZIP: `python tools/import_colab_evidence.py PATH_TO_RESULTS_ZIP`. The importer verifies the notebook metrics and places the archive's lightweight evidence in `original-evidence/`, which is ignored by Git. It never loads checkpoint binaries.

Known robustness limitation retained for source fidelity: prediction caches in the measured notebook do not store the checkpoint hash that generated them. Do not replace weights or reuse caches for a changed model in the same run directory. Packaging did not alter the executed model logic or attach old outputs to modified code.

## Repository and submission

Public course repository: [Deep-Learning](https://github.com/FaisalBinJahlan/Deep-Learning).

Direct assignment folder: [Deep-Learning / Assignment 2](https://github.com/FaisalBinJahlan/Deep-Learning/tree/main/Assignment%202).

The report cover includes the same clickable assignment-folder URL. Submit that folder URL with the report through the course system. Assignment 1 is available in the adjacent `Assignment 1` folder. Datasets, virtual environments, model checkpoints and delivery ZIP archives are excluded from the public source repository.

The saved notebook includes code and outputs. The report uses the original course cover and Times New Roman typography, with a completed five-row group table and dark notebook evidence for Tasks 1-6. The original dataset screenshot and rendered code/output images are distinguished in `reports/DESIGN_PROVENANCE.json`.

## References

See [REFERENCES.md](REFERENCES.md) for dataset, architecture and method attribution.
