# Primary references

These primary sources document the dataset, architectures, APIs and methods. The measured CIFAR-10 results come from the executed notebook in this repository.

1. Assignment brief: `ARTI 502Assignment 2 - TrainingCNN.pdf`, supplied by the user, five pages. The brief says CIFAR without specifying CIFAR-10 or CIFAR-100.
2. CIFAR-10 dataset and official split: https://cave.cs.toronto.edu/kriz/cifar.html
3. PyTorch convolution API: https://docs.pytorch.org/docs/stable/generated/torch.nn.Conv2d.html
4. PyTorch max-pooling API: https://docs.pytorch.org/docs/stable/generated/torch.nn.MaxPool2d.html
5. Automatic mixed precision: https://docs.pytorch.org/docs/stable/amp.html
6. Transfer learning tutorial: https://docs.pytorch.org/tutorials/beginner/transfer_learning_tutorial.html
7. Zagoruyko and Komodakis, *Wide Residual Networks* (2016): https://arxiv.org/abs/1605.07146
8. Liu et al., *A ConvNet for the 2020s* (2022): https://arxiv.org/abs/2201.03545
9. Selected optional pretrained model: https://huggingface.co/timm/convnext_base.fb_in22k_ft_in1k (ImageNet-22K pretraining, ImageNet-1K fine-tuning; model-card provenance, not CIFAR-trained weights).
10. Lighter optional pretrained model: https://huggingface.co/timm/convnext_tiny.fb_in22k_ft_in1k
11. timm model API: https://huggingface.co/docs/timm/reference/models
12. timm data and normalization API: https://huggingface.co/docs/timm/reference/data
13. Zhang et al., *mixup: Beyond Empirical Risk Minimization*: https://arxiv.org/abs/1710.09412
14. Yun et al., *CutMix*: https://arxiv.org/abs/1905.04899

Implementation note: this is an original course workflow implementing the named techniques. The from-scratch and external-pretraining tracks are explicitly distinguished in the results.
