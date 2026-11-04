# ARTI 502 Assignment 2

## Training and testing CNNs on CIFAR 10

Imam Abdulrahman Bin Faisal University

College of Computer Science and Information Technology

Deep Learning | Year 2026 Term 1 | Group 3

| Member | Academic ID |
|---|---|
| MOHAMMAD ABDALROUF M ALNAGHMOUS | 2230004028 |
| FAISAL ADEL MOHAMMAD JAHLAN | 2230004102 |
| FAHAD SAAD SALEH ALMOEILI | 2230004459 |
| ABDULLAH RAED MOHAMMED ALDALGAN | 2230003902 |

Repository folder: https://github.com/FaisalBinJahlan/Deep-Learning/tree/main/Assignment%202

## Overview

We implemented the required convolution and max-pooling network, data inspection, image augmentation, training and evaluation functions, and model comparisons in PyTorch. The final validation-selected ensemble achieved 99.37% accuracy on the official CIFAR-10 test set. A separate from-scratch WideResNet reference achieved 97.02%. We report these tracks separately because the ensemble uses external ImageNet pretraining.

## Task 1 Getting the CIFAR dataset

We used CIFAR-10 as the interpretation of the brief's CIFAR dataset: ten RGB classes with 32 by 32 pixel images. The official 50,000 training images were split into 45,000 training images and 5,000 validation images with stratification and seed 42. Each class has 4,500 training and 500 validation images. The official test set contains 10,000 images. Scratch-model channel statistics were computed from training pixels only.

The recorded environment used an NVIDIA A100-SXM4-40GB GPU, Python 3.13.16, PyTorch 2.11.0+cu130, Torchvision 0.26.0+cu130 and BF16 autocast. Fast mode permits nondeterministic kernels. Data were downloaded to the Colab runtime, while results were persisted to Drive. Printed environment and successful dataset loading are retained in `evidence/`.

![Successful dataset loading output](evidence/dark/dataset_output.png)

## Task 2 Defining the network

BasicCNN maps RGB inputs to ten output logits. It uses two 3 by 3 convolution layers with 32 and 64 output channels, batch normalization and ReLU, two max-pooling operations, spatial dropout, adaptive average pooling to 4 by 4, and a 256-unit classifier with dropout. The printed network has 284,458 trainable parameters, and an input of shape [2, 3, 32, 32] produces logits of shape [2, 10]. Cross entropy receives logits, rather than an extra softmax layer in the classifier.

The deeper CNN has 2,197,706 parameters. The WideResNet-28-10 scratch reference has 36,479,194 parameters. The two ConvNeXt-Base transfer recipes each have 87,576,714 parameters with the ten-class head. ConvNeXt weights originate from ImageNet-22K pretraining and ImageNet-1K fine-tuning.

![BasicCNN source](evidence/dark/basic_cnn_source.png)

## Training and evaluation functions

The training function clears gradients, performs the forward pass, computes cross entropy, backpropagates, clips gradients and updates the optimizer. Advanced recipes add label smoothing, Mixup or CutMix, EMA, warmup and cosine learning-rate decay. Accumulation normalizes each window by its number of samples, including a partial final window. Batch normalization still sees the physical mini-batch.

![Training function source first section](evidence/dark/train_one_epoch_part1.png)

![Training function source continued](evidence/dark/train_one_epoch_part2.png)

## Evaluation function

The evaluation function uses evaluation mode and inference mode. It computes sample-weighted loss and accuracy without updating model weights. Optional horizontal-flip averaging combines probability predictions. Training objective loss can include smoothing and mixed targets, so it is not directly equivalent to clean evaluation cross entropy.

![Evaluation function source](evidence/dark/evaluate_source.png)

## Task 3 Loading data

The inspection batch had image shape [32, 3, 32, 32] and label shape [32]. Image tensors were float32 with values from 0 to 1 before normalization. The figure shows labeled training examples before normalization, using the channel-first tensor layout required by PyTorch.

![Tensor inspection output](evidence/dark/tensor_output.png)

![Training examples](evidence/dark/training_samples.png)

## Task 4 Dataset augmentation

We demonstrated ToPILImage, ToTensor, horizontal flipping, random resized cropping, color jitter, rotation, normalization, Gaussian noise and salt-and-pepper noise. We also demonstrated random erasing and RandAugment. Because CIFAR supplies PIL-compatible images, ToPILImage is shown as a tensor round trip. Normalization is reversed for display in the gallery. The printed normalized range for the demonstration image was approximately -1.99 to 2.03; it is not expected to stay within 0 to 1.

The basic recipe uses padded random crops and horizontal flips. The all-suggested recipe adds resized crops, jitter, rotation and optional noise. Advanced recipes use RandAugment and erasing; batch-level Mixup or CutMix is applied during training. Validation and test use deterministic preprocessing, with pretrained-model normalization obtained from the model configuration.

![Augmentation gallery](evidence/dark/augmentation_gallery.png)

## Task 5 Training and tuning

The six short comparisons each used 15 epochs. Their reference settings were SGD, learning rate 0.05, momentum 0.9, weight decay 0.0005, batch size 128, dropout 0.3 and seed 42. The lower learning-rate experiment used 0.01, and the smaller-batch experiment used 64. The deeper architecture is the strongest short-run variant. A smaller batch also changes updates per epoch, so this is a batch-size recipe comparison rather than a constant-update comparison.

| Experiment | Best validation accuracy | Best epoch |
|---|---:|---:|
| BasicCNN no augmentation | 77.90% | 15 |
| BasicCNN basic augmentation | 76.52% | 15 |
| Lower learning rate | 73.10% | 15 |
| Deeper CNN | 88.12% | 15 |
| Smaller batch | 77.56% | 15 |
| All suggested augmentations | 70.36% | 14 |
| WideResNet from scratch | 97.38% | 183 |
| ConvNeXt moderate | 99.60% | 17 |
| ConvNeXt stronger seed 123 | 99.54% | 8 |

The deeper CNN improved accuracy by 11.60 percentage points over the basic-augmentation reference. Basic augmentation decreased accuracy by 1.38 points versus no augmentation; all suggested augmentation decreased it by 6.16 points versus basic augmentation. More augmentation did not help this short training recipe. We do not generalize that conclusion to longer training or other settings.

![Validation comparisons](evidence/dark/validation_comparison.png)

## Advanced training recipes

The WideResNet extension used 200 epochs, SGD with learning rate 0.1, physical and effective batch size 128, dropout 0.1, label smoothing 0.05, Mixup alpha 0.2, CutMix alpha 1.0, EMA decay 0.998, five warmup epochs, RandAugment magnitude 9 and erasing probability 0.2. Its longer training budget differs from the short comparisons.

Each transfer recipe used 40 epochs, AdamW, backbone learning rate 0.00005 and head learning rate 0.0005, weight decay 0.05, physical batch 32 and accumulation 4 for an effective batch of 128. Other settings included 224 pixel inputs, label smoothing 0.05, Mixup alpha 0.2, CutMix alpha 0.8, EMA decay 0.998 and three warmup epochs. The moderate recipe used seed 42, RandAugment magnitude 6 and erasing probability 0.15. The stronger recipe used seed 123, magnitude 9 and erasing probability 0.25. These recipes change more than the seed.

## Validation selection and final test results

Checkpoint selection used validation accuracy, with validation loss as the tie-breaker. Validation also selected inference size, flip averaging and probability-blend weights from the prescribed grid. Selection was frozen before official test evaluation in the implemented workflow. Saved component curve titles identify the moderate transfer model at 224 pixels without flip averaging and the stronger model at 224 pixels with flip averaging. The run's frozen selection file records the exact blend weights and checkpoint hashes.

| Evaluation | Accuracy | Cross entropy | Correct / total |
|---|---:|---:|---:|
| Baseline test | 77.86% | 0.652656 | 7786 / 10000 |
| Scratch reference test | 97.02% | 0.133290 | 9702 / 10000 |
| Final validation | 99.62% | 0.069044 | 4981 / 5000 |
| Final clean training | 99.98% | 0.056043 | 44991 / 45000 |
| Final test | 99.37% | 0.074159 | 9937 / 10000 |

The final ensemble improved test accuracy by 2.35 percentage points over the separately selected scratch reference. The recomputed 95% Wilson interval is 99.19% to 99.51%. The clean training minus validation gap is 0.36 percentage points, and the clean training minus test gap is 0.61 points. The small gaps support good observed generalization but do not prove that overfitting is absent. The interval describes test-sample uncertainty rather than variability across retraining seeds or all sources of selection uncertainty.

## Required learning curves

The following plots show training objective loss, test cross entropy and test accuracy at archived checkpoints. Test checkpoints were evaluated retrospectively after freezing the predictor, not used to select a different epoch. Each member has its own curves; the ensemble is reported through its final endpoint metrics rather than a fabricated shared training history.

![Moderate transfer learning curves](evidence/dark/test_curves_transfer_moderate.png)

![Stronger transfer learning curves](evidence/dark/test_curves_transfer_stronger.png)

The sharp reduction in training objective loss near the end coincides with disabling Mixup and CutMix during the final 15 percent of epochs. Image augmentation and label smoothing remain active. Because the target construction changes, the loss reduction is not solely evidence of a sudden improvement in model performance. Later test checkpoints must not replace the validation-selected checkpoints based on these diagnostic plots.

## Error analysis

The confusion matrix contains 63 test errors and 9,937 correct predictions. Cats were the weakest class by recall at 98.0 percent. Cat to dog errors numbered 14 and dog to cat errors numbered 10. Automobile to truck errors numbered four and truck to automobile errors numbered eleven. Airplanes and frogs each had 1,000 correct predictions in this particular test set. These class-specific results do not imply perfect performance on all future images.

![Confusion matrix](evidence/dark/confusion_matrix.png)

![Example test errors](evidence/dark/test_errors.png)

Some wrong predictions have high reported confidence, so high aggregate accuracy should not be interpreted as calibrated or infallible predictions. Similar low-resolution object appearances explain several visually ambiguous examples. The gallery displays the first 24 errors in dataset order, rather than a random sample of all errors.

## Task 6 Source code and reproducibility

The submission includes the executed notebook, a Python source export, supporting dependency specifications, environment records, extracted figures, metric tables and this report. Notebook function and class definitions are preserved in the Python export. Model weights, optimizer checkpoints and CIFAR images remain outside the normal source upload. Source code and the report are published in the public Deep-Learning repository under Assignment 2. The exact folder URL is linked on the cover.

The maximum recipe is computationally more expensive than the educational baseline. Checkpoints allow resuming completed epochs, while fast mode trades strict repeatability for throughput. Validation was reused for many model and blend choices, so its 99.62 percent score may be optimistic; the separately reported 99.37 percent test result is the final holdout measurement. The observed result belongs to this run and is not a guarantee for a fresh training run.

## Conclusion

The project implements all core CNN training tasks and shows that architecture and training recipe have substantial effects. The deeper short-run CNN outperformed the simpler short-run alternatives. WideResNet achieved 97.02 percent test accuracy without external pretraining, while the validation-selected transfer ensemble achieved 99.37 percent. Reporting the two tracks separately, retaining the validation and test distinction, and interpreting the loss curves according to their objectives are necessary for an accurate account of these results.

## References

1. Supplied ARTI 502 Assignment 2 Training CNN brief.
2. Krizhevsky. CIFAR datasets. https://www.cs.toronto.edu/~kriz/cifar.html
3. PyTorch. Conv2d, MaxPool2d and automatic mixed precision documentation. https://docs.pytorch.org/docs/stable/
4. Zagoruyko and Komodakis. Wide Residual Networks. https://arxiv.org/abs/1605.07146
5. Liu et al. A ConvNet for the 2020s. https://arxiv.org/abs/2201.03545
6. timm ConvNeXt Base model card. https://huggingface.co/timm/convnext_base.fb_in22k_ft_in1k
7. Zhang et al. mixup Beyond Empirical Risk Minimization. https://arxiv.org/abs/1710.09412
8. Yun et al. CutMix. https://arxiv.org/abs/1905.04899
9. Cubuk et al. RandAugment. https://arxiv.org/abs/1909.13719

The dataset-loading image is the supplied original Colab dark-mode screenshot. Other source and output evidence images use a dark notebook-style rendering of the recorded code and outputs, with visual wrapping for readability. Saved plots retain their original content inside dark cell frames. Original notebook figures and textual outputs are retained under `figures/` and `evidence/`.
