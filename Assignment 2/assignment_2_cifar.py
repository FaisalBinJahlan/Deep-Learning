"""ARTI 502 Assignment 2 measured v2 source.

Definitions are extracted without alteration from the executed notebook.
Importing this module does not start training. Execute only in Google Colab.
The notebook retains its original saved outputs; this file is its source export.
"""

PROFILE = "maximum"                 # Strongest plan: can require several GPU sessions
ALLOW_EXTERNAL_PRETRAINING = True    # Disclosed ImageNet-pretrained CNN extension
SESSION_BUDGET_HOURS = 10.5          # Epoch-boundary budget; not a billing/runtime guarantee
USE_DRIVE = True                    # Required for recovery across Colab disconnects
PROJECT_NAME = "ARTI502_Assignment2_HighAccuracy_v2"
FAST_MODE = True                    # Faster kernels; seeds retained, bitwise repeatability not promised


# Notebook cell 7 (one based)
import os
import sys
import json
import math
import time
import random
import hashlib
import platform
import shutil
import zipfile
import gc
import copy
from pathlib import Path
from datetime import datetime, timezone
from dataclasses import dataclass, asdict, replace
import importlib.metadata

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader
import torchvision
from torchvision import transforms as T
from torchvision.transforms import InterpolationMode
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report

VERSION = "arti502-cifar10-v2-high-accuracy"
CLASSES = ["airplane", "automobile", "bird", "cat", "deer",
           "dog", "frog", "horse", "ship", "truck"]
GROUP = {"number": 3, "members": [
    ["MOHAMMAD ABDALROUF M ALNAGHMOUS", "2230004028"],
    ["FAISAL ADEL MOHAMMAD JAHLAN", "2230004102"],
    ["FAHAD SAAD SALEH ALMOEILI", "2230004459"],
    ["ABDULLAH RAED MOHAMMED ALDALGAN", "2230003902"],
]}

def utc_now():
    return datetime.now(timezone.utc).isoformat()

def fingerprint(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()[:16]

def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    os.replace(temporary, path)

def save_torch(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    torch.save(obj, temporary)
    os.replace(temporary, path)

def load_own_checkpoint(path):
    # Only load checkpoints created by this notebook, inside your own run folder.
    return torch.load(path, map_location="cpu", weights_only=False)

def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def worker_seed(worker_id):
    seed = torch.initial_seed() % (2**32)
    np.random.seed(seed)
    random.seed(seed)

def setup_runtime(profile="maximum", allow_external_pretraining=True, session_hours=10.5,
                  use_drive=True, project_name="ARTI502_Assignment2_HighAccuracy_v2", fast_mode=True):
    if "google.colab" not in sys.modules:
        raise RuntimeError("Run this assignment in Google Colab; local training is disabled.")
    if not torch.cuda.is_available():
        raise RuntimeError("Select Runtime > Change runtime type > GPU, then run again.")
    if profile not in {"free", "quality", "maximum"}:
        raise ValueError("PROFILE must be free, quality, or maximum.")
    if use_drive:
        from google.colab import drive
        drive.mount("/content/drive")
        root = Path("/content/drive/MyDrive") / project_name
    else:
        root = Path("/content") / project_name
        print("Temporary storage: progress will be lost if the runtime is deleted.")
    seed_everything(42)
    torch.backends.cudnn.benchmark = bool(fast_mode)
    torch.backends.cudnn.deterministic = not fast_mode
    torch.use_deterministic_algorithms(not fast_mode, warn_only=True)
    torch.set_float32_matmul_precision("high")
    major, minor = torch.cuda.get_device_capability()
    native_bf16 = major >= 8 and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if native_bf16 else torch.float16
    try:
        available_cpus = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        available_cpus = os.cpu_count() or 2
    workers = max(1, min(4, available_cpus))
    gpu_gb = torch.cuda.get_device_properties(0).total_memory / 2**30
    protocol = {"version": VERSION, "dataset": "CIFAR-10", "profile": profile,
                "external_pretraining": bool(allow_external_pretraining), "split_seed": 42,
                "validation_size": 5000, "fast_mode": bool(fast_mode),
                "selection": "validation_accuracy_then_validation_loss",
                "tta_resolutions": [224, 288], "ensemble_weight_step": 0.1}
    run = root / (profile + "_" + fingerprint(protocol))
    run.mkdir(parents=True, exist_ok=True)
    ctx = {"root": root, "run": run, "device": torch.device("cuda"),
           "data": Path("/content/arti502_cifar_data"), "protocol": protocol,
           "profile": profile, "allow_pretraining": allow_external_pretraining,
           "deadline": time.monotonic() + float(session_hours) * 3600,
           "num_workers": workers, "started_at": utc_now(),
           "amp_dtype": dtype, "gpu_memory_gb": gpu_gb, "fast_mode": bool(fast_mode)}
    ctx["data"].mkdir(parents=True, exist_ok=True)
    write_json(run / "protocol.json", protocol)
    env = {"recorded_at": utc_now(), "python": platform.python_version(),
           "torch": torch.__version__, "torchvision": torchvision.__version__,
           "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0),
           "gpu_memory_GB": round(gpu_gb, 2), "amp_dtype": str(dtype),
           "gradient_scaling": dtype == torch.float16, "data_workers": workers,
           "fast_mode": bool(fast_mode), "profile": profile, "group": GROUP}
    for package in ["timm", "numpy", "pandas", "matplotlib", "scikit-learn"]:
        env[package] = importlib.metadata.version(package)
    write_json(run / "environment.json", env)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f")
    write_json(run / "sessions" / (stamp + ".json"), env)
    (run / "requirements_observed.txt").write_text("\n".join(
        f"{d.metadata['Name']}=={d.version}" for d in importlib.metadata.distributions()
        if d.metadata.get("Name")), encoding="utf-8")
    print(json.dumps(env, indent=2))
    print("Persistent results folder:", run)
    print("Maximum is a substantial multi-session run. Watch your Colab resource panel.")
    print("Accuracy is not assumed. Test labels remain unopened until selection is frozen.")
    return ctx

def check_budget(ctx):
    if time.monotonic() >= ctx["deadline"]:
        raise SessionBudgetReached("Session budget reached at an epoch boundary. Progress is saved. "
                                   "Rerun the notebook with the same settings for a fresh session budget.")

def save_figure(ctx, name, fig):
    directory = ctx["run"] / "figures"
    directory.mkdir(exist_ok=True)
    fig.savefig(directory / (name + ".png"), dpi=180, bbox_inches="tight")
    plt.show()
    plt.close(fig)


class SessionBudgetReached(RuntimeError):
    """Intentional epoch-boundary stop; resume with the same settings."""
    pass

# Notebook cell 10 (one based)
class ImageSubset(Dataset):
    """Independent transforms over the same immutable image array; no split leakage."""
    def __init__(self, images, labels, indices, transform):
        self.images, self.labels = images, np.asarray(labels)
        self.indices = np.asarray(indices, dtype=np.int64)
        self.transform = transform

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, position):
        i = int(self.indices[position])
        return self.transform(Image.fromarray(self.images[i])), int(self.labels[i])

def prepare_data(ctx):
    raw = torchvision.datasets.CIFAR10(root=str(ctx["data"]), train=True, download=True)
    labels = np.asarray(raw.targets)
    train_idx, val_idx = train_test_split(np.arange(len(labels)), test_size=5000,
                                        random_state=42, stratify=labels)
    assert len(set(train_idx) & set(val_idx)) == 0
    assert len(train_idx) + len(val_idx) == 50000
    split_path = ctx["run"] / "split_indices.npz"
    if split_path.exists():
        saved = np.load(split_path)
        assert np.array_equal(saved["train"], train_idx)
        assert np.array_equal(saved["validation"], val_idx)
    else:
        np.savez_compressed(split_path, train=train_idx, validation=val_idx)
    # Statistics use only the training split, never validation/test pixels.
    means, second_moments = [], []
    for batch in np.array_split(train_idx, 90):
        x = raw.data[batch].astype(np.float64) / 255.0
        means.append(x.mean(axis=(0, 1, 2)))
        second_moments.append((x*x).mean(axis=(0, 1, 2)))
    mean = np.mean(means, axis=0)
    std = np.sqrt(np.mean(second_moments, axis=0) - mean**2)
    ctx.update(images=raw.data, labels=labels, train_idx=train_idx, val_idx=val_idx,
               mean=mean.tolist(), std=std.tolist())
    manifest = {"dataset": "CIFAR-10", "train": len(train_idx), "validation": len(val_idx),
                "official_test": 10000, "classes": CLASSES, "mean_training_only": mean.tolist(),
                "std_training_only": std.tolist(), "split_seed": 42,
                "test_policy": "Official test objects/labels are created only after selection is frozen."}
    write_json(ctx["run"] / "dataset_manifest.json", manifest)
    print("Dataset loaded successfully:", raw.data.shape, raw.data.dtype)
    print(pd.DataFrame({"class": CLASSES,
                        "train": np.bincount(labels[train_idx], minlength=10),
                        "validation": np.bincount(labels[val_idx], minlength=10)}).to_string(index=False))
    return manifest

def make_loader(dataset, batch_size, ctx, shuffle=False, seed=42):
    generator = torch.Generator().manual_seed(seed)
    kwargs = dict(batch_size=batch_size, shuffle=shuffle,
                  num_workers=ctx["num_workers"], pin_memory=True,
                  worker_init_fn=worker_seed, generator=generator, drop_last=False)
    if ctx["num_workers"] > 0:
        kwargs["prefetch_factor"] = 2
    return DataLoader(dataset, **kwargs)

def show_data(ctx):
    dataset = ImageSubset(ctx["images"], ctx["labels"], ctx["train_idx"], T.ToTensor())
    images, labels = next(iter(make_loader(dataset, 32, ctx)))
    print("Images tensor:", tuple(images.shape), "| labels:", tuple(labels.shape))
    print("dtype:", images.dtype, "| range:", (float(images.min()), float(images.max())))
    assert tuple(images.shape) == (32, 3, 32, 32)
    fig, axes = plt.subplots(4, 8, figsize=(14, 7))
    for ax, image, label in zip(axes.flat, images, labels):
        ax.imshow(image.permute(1, 2, 0)); ax.set_title(CLASSES[int(label)], fontsize=9); ax.axis("off")
    fig.suptitle("Task 3 | CIFAR-10 training images: RGB, 32 x 32")
    fig.tight_layout()
    save_figure(ctx, "task3_training_samples", fig)

# Notebook cell 13 (one based)
class BasicCNN(nn.Module):
    """Task 2: explicit convolution, ReLU, max-pooling and classifier."""
    def __init__(self, deep=False, dropout=0.3):
        super().__init__()
        layers = []
        previous = 3
        for width in ([64, 128, 256] if deep else [32, 64]):
            layers += [nn.Conv2d(previous, width, 3, padding=1, bias=False),
                       nn.BatchNorm2d(width), nn.ReLU(inplace=True)]
            if deep:
                layers += [nn.Conv2d(width, width, 3, padding=1, bias=False),
                           nn.BatchNorm2d(width), nn.ReLU(inplace=True)]
            layers += [nn.MaxPool2d(2), nn.Dropout2d(dropout / 2)]
            previous = width
        self.features = nn.Sequential(*layers)
        self.classifier = nn.Sequential(nn.AdaptiveAvgPool2d((4, 4)), nn.Flatten(),
                                        nn.Linear(previous * 16, 256), nn.ReLU(inplace=True),
                                        nn.Dropout(dropout), nn.Linear(256, 10))

    def forward(self, x):
        return self.classifier(self.features(x))

# Notebook cell 14 (one based)
class WideBlock(nn.Module):
    """Pre-activation residual block, following Wide Residual Networks."""
    def __init__(self, incoming, outgoing, stride, dropout):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(incoming)
        self.conv1 = nn.Conv2d(incoming, outgoing, 3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(outgoing)
        self.conv2 = nn.Conv2d(outgoing, outgoing, 3, padding=1, bias=False)
        self.dropout = dropout
        self.equal = incoming == outgoing and stride == 1
        self.shortcut = nn.Identity() if self.equal else nn.Conv2d(incoming, outgoing, 1, stride=stride, bias=False)

    def forward(self, x):
        activated = F.relu(self.bn1(x), inplace=False)
        shortcut = x if self.equal else self.shortcut(activated)
        out = self.conv1(activated)
        out = F.relu(self.bn2(out), inplace=True)
        out = F.dropout(out, p=self.dropout, training=self.training)
        return shortcut + self.conv2(out)

# Notebook cell 15 (one based)
class WideResNet(nn.Module):
    def __init__(self, depth=28, width=10, dropout=0.1):
        super().__init__()
        if (depth - 4) % 6:
            raise ValueError("WideResNet depth must be 6n+4.")
        n = (depth - 4) // 6
        channels = [16, 16 * width, 32 * width, 64 * width]
        self.stem = nn.Conv2d(3, 16, 3, padding=1, bias=False)
        groups = []
        for group in range(3):
            for i in range(n):
                incoming = channels[group] if i == 0 else channels[group + 1]
                groups.append(WideBlock(incoming, channels[group + 1],
                                        2 if group > 0 and i == 0 else 1, dropout))
        self.blocks = nn.Sequential(*groups)
        self.bn = nn.BatchNorm2d(channels[-1])
        self.fc = nn.Linear(channels[-1], 10)
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(module, nn.BatchNorm2d):
                # Explicitly document PyTorch's usual BN initialization.
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, x):
        x = F.relu(self.bn(self.blocks(self.stem(x))), inplace=True)
        return self.fc(F.adaptive_avg_pool2d(x, 1).flatten(1))

# Notebook cell 16 (one based)
@dataclass(frozen=True)
class Experiment:
    name: str
    arch: str = "basic"
    epochs: int = 12
    batch_size: int = 128
    accumulation: int = 1
    lr: float = 0.05
    head_lr: float = 0.05
    optimizer: str = "sgd"
    momentum: float = 0.9
    weight_decay: float = 5e-4
    dropout: float = 0.3
    augmentation: str = "basic"
    label_smoothing: float = 0.0
    mixup_alpha: float = 0.0
    cutmix_alpha: float = 0.0
    warmup_epochs: int = 1
    ema_decay: float = 0.0
    patience: int = 0
    seed: int = 42
    image_size: int = 32
    snapshot_count: int = 10
    grad_clip: float = 5.0
    randaugment_magnitude: int = 0
    erasing_probability: float = 0.0
    hard_target_tail_ratio: float = 0.15
    gradient_checkpointing: bool = False

def build_model(cfg, initialize_pretrained=False):
    if cfg.arch in {"basic", "deep"}:
        return BasicCNN(deep=cfg.arch == "deep", dropout=cfg.dropout)
    if cfg.arch == "wrn16_4":
        return WideResNet(16, 4, cfg.dropout)
    if cfg.arch == "wrn28_10":
        return WideResNet(28, 10, cfg.dropout)
    if cfg.arch.startswith("convnext"):
        import timm
        model = timm.create_model(cfg.arch, pretrained=initialize_pretrained,
                                  num_classes=10, drop_path_rate=0.1)
        if cfg.gradient_checkpointing:
            model.set_grad_checkpointing(True)
        return model
    raise ValueError("Unknown architecture: " + cfg.arch)

def experiment_id(cfg):
    return cfg.name + "_" + fingerprint({"version": VERSION, **asdict(cfg)})

def experiment_dir(ctx, cfg):
    return ctx["run"] / "experiments" / experiment_id(cfg)

def preview_network(ctx):
    cfg = Experiment("architecture_preview")
    model = build_model(cfg).eval().to(ctx["device"])
    with torch.inference_mode():
        result = model(torch.zeros(2, 3, 32, 32, device=ctx["device"]))
    print(model)
    print("Input: [2, 3, 32, 32] -> logits:", list(result.shape))
    print("Parameters:", sum(p.numel() for p in model.parameters()))
    assert list(result.shape) == [2, 10]
    (ctx["run"] / "baseline_architecture.txt").write_text(str(model), encoding="utf-8")
    del model
    torch.cuda.empty_cache()

# Notebook cell 21 (one based)
class GaussianNoise:
    def __init__(self, std=0.03):
        self.std = std

    def __call__(self, x):
        return (x + torch.randn_like(x) * self.std).clamp(0, 1)

class SaltPepperNoise:
    def __init__(self, probability=0.02):
        self.probability = probability

    def __call__(self, x):
        x = x.clone()
        mask = torch.rand((1, x.shape[1], x.shape[2]))
        return torch.where(mask < self.probability / 2, 0.0,
                           torch.where(mask > 1 - self.probability / 2, 1.0, x))

def show_augmentations(ctx):
    seed_everything(42)
    original = Image.fromarray(ctx["images"][int(ctx["train_idx"][0])])
    tensor = T.ToTensor()(original)
    variants = {
        "Original": tensor,
        "ToPILImage -> ToTensor": T.ToTensor()(T.ToPILImage()(tensor)),
        "Horizontal flip": T.ToTensor()(T.RandomHorizontalFlip(p=1)(original)),
        "Random resized crop": T.ToTensor()(T.RandomResizedCrop(32, scale=(0.7, 1.0))(original)),
        "Color jitter": T.ToTensor()(T.ColorJitter(0.3, 0.3, 0.3, 0.05)(original)),
        "Rotation": T.ToTensor()(T.RandomRotation(15)(original)),
        "Gaussian noise": GaussianNoise(0.08)(tensor),
        "Salt & pepper noise": SaltPepperNoise(0.06)(tensor),
        "Normalize (undo for display)": T.Normalize(ctx["mean"], ctx["std"])(tensor),
        "Random erasing": T.RandomErasing(p=1, scale=(0.05, 0.15))(tensor.clone()),
        "RandAugment M=6": T.ToTensor()(T.RandAugment(2, 6)(original)),
        "RandAugment M=9": T.ToTensor()(T.RandAugment(2, 9)(original)),
    }
    print("Normalized tensor range:", float(variants["Normalize (undo for display)"].min()),
          float(variants["Normalize (undo for display)"].max()))
    fig, axes = plt.subplots(2, 6, figsize=(18, 6))
    for ax, (name, image) in zip(axes.flat, variants.items()):
        if name.startswith("Normalize"):
            image = image * torch.tensor(ctx["std"])[:, None, None] + torch.tensor(ctx["mean"])[:, None, None]
        ax.imshow(image.permute(1, 2, 0).clamp(0, 1)); ax.set_title(name, fontsize=9); ax.axis("off")
    fig.suptitle("Task 4 | Augmentation examples on training data only")
    fig.tight_layout()
    save_figure(ctx, "task4_augmentation_gallery", fig)
    print("ToPILImage is demonstrated separately: CIFAR already yields PIL images.")
    print("Normalization is applied to validation/test too. Random noise/crops/jitter are training-only.")

def make_transforms(ctx, cfg, training):
    if cfg.arch.startswith("convnext"):
        import timm
        data_cfg = timm.get_pretrained_cfg(cfg.arch).to_dict()
        mean, std = data_cfg["mean"], data_cfg["std"]
        fill = tuple(round(255 * v) for v in mean)
        if training:
            # CIFAR crop at native resolution; RandAugment after resizing gives
            # its spatial operations the chosen fine-tuning resolution.
            ops = [T.RandomCrop(32, padding=4, padding_mode="reflect"), T.RandomHorizontalFlip(),
                   T.Resize((cfg.image_size, cfg.image_size), interpolation=InterpolationMode.BICUBIC)]
            if cfg.randaugment_magnitude > 0:
                ops += [T.RandAugment(num_ops=2, magnitude=cfg.randaugment_magnitude,
                                     interpolation=InterpolationMode.BICUBIC, fill=fill)]
            else:
                ops += [T.ColorJitter(0.1, 0.1, 0.1, 0.02)]
        else:
            ops = [T.Resize((cfg.image_size, cfg.image_size), interpolation=InterpolationMode.BICUBIC)]
        ops += [T.ToTensor(), T.Normalize(mean, std)]
    else:
        ops = []
        if training and cfg.augmentation != "none":
            ops += [T.RandomCrop(32, padding=4, padding_mode="reflect"), T.RandomHorizontalFlip()]
            if cfg.augmentation == "strong":
                if cfg.randaugment_magnitude > 0:
                    fill = tuple(round(255*v) for v in ctx["mean"])
                    ops += [T.RandAugment(num_ops=2, magnitude=cfg.randaugment_magnitude,
                                         interpolation=InterpolationMode.BILINEAR, fill=fill)]
                else:
                    ops += [T.ColorJitter(0.15, 0.15, 0.15, 0.03)]
            elif cfg.augmentation == "all_demo":
                ops += [T.RandomResizedCrop(32, scale=(0.8, 1.0)),
                        T.ColorJitter(0.15, 0.15, 0.15, 0.03), T.RandomRotation(10)]
        ops += [T.ToTensor()]
        if training and cfg.augmentation == "all_demo":
            ops += [T.RandomApply([GaussianNoise(0.03)], p=0.3),
                    T.RandomApply([SaltPepperNoise(0.01)], p=0.1)]
        ops += [T.Normalize(ctx["mean"], ctx["std"])]
    if training and cfg.erasing_probability > 0:
        ops += [T.RandomErasing(p=cfg.erasing_probability, scale=(0.02, 0.15), value="random")]
    return T.Compose(ops)

# Notebook cell 24 (one based)
class ExponentialAverage:
    def __init__(self, model, decay):
        self.model = copy.deepcopy(model).eval()
        if hasattr(self.model, "set_grad_checkpointing"):
            self.model.set_grad_checkpointing(False)
        self.model.requires_grad_(False)
        self.decay = decay
        self.updates = 0

    @torch.no_grad()
    def update(self, model):
        self.updates += 1
        decay = min(self.decay, (1 + self.updates) / (10 + self.updates))
        source_state = model.state_dict()
        for key, target in self.model.state_dict().items():
            source = source_state[key].detach()
            if target.is_floating_point():
                target.mul_(decay).add_(source, alpha=1 - decay)
            else:
                target.copy_(source)

def amp_context(ctx):
    return torch.autocast(device_type="cuda", dtype=ctx["amp_dtype"])

def mixed_batch(images, labels, cfg, enabled=True):
    if not enabled or (cfg.mixup_alpha <= 0 and cfg.cutmix_alpha <= 0):
        return images, labels, labels, 1.0
    order = torch.randperm(len(labels), device=labels.device)
    use_cutmix = cfg.cutmix_alpha > 0 and (cfg.mixup_alpha <= 0 or random.random() < 0.5)
    alpha = cfg.cutmix_alpha if use_cutmix else cfg.mixup_alpha
    lam = float(np.random.beta(alpha, alpha))
    if not use_cutmix:
        return lam * images + (1 - lam) * images[order], labels, labels[order], lam
    h, w = images.shape[-2:]
    ratio = math.sqrt(1 - lam)
    cy, cx = np.random.randint(h), np.random.randint(w)
    y1, y2 = max(0, cy - int(h*ratio)//2), min(h, cy + int(h*ratio)//2)
    x1, x2 = max(0, cx - int(w*ratio)//2), min(w, cx + int(w*ratio)//2)
    mixed = images.clone()
    mixed[:, :, y1:y2, x1:x2] = images[order, :, y1:y2, x1:x2]
    lam = 1 - ((y2-y1)*(x2-x1)/(h*w))
    return mixed, labels, labels[order], lam

def make_optimizer(model, cfg):
    decay, no_decay, head_decay, head_no_decay = [], [], [], []
    transfer = cfg.arch.startswith("convnext")
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        is_head = transfer and name.startswith("head.")
        if is_head:
            (head_no_decay if parameter.ndim <= 1 else head_decay).append(parameter)
        else:
            (no_decay if parameter.ndim <= 1 else decay).append(parameter)
    groups = []
    for parameters, lr, wd in [(decay, cfg.lr, cfg.weight_decay), (no_decay, cfg.lr, 0),
                               (head_decay, cfg.head_lr, cfg.weight_decay), (head_no_decay, cfg.head_lr, 0)]:
        if parameters:
            groups.append({"params": parameters, "lr": lr, "base_lr": lr, "weight_decay": wd})
    if cfg.optimizer == "adamw":
        return torch.optim.AdamW(groups, betas=(0.9, 0.999))
    return torch.optim.SGD(groups, momentum=cfg.momentum, nesterov=cfg.momentum > 0)

def learning_rate_at(optimizer, cfg, epoch, fraction):
    progress = epoch + fraction
    if progress < cfg.warmup_epochs:
        factor = max(1e-3, (progress + 1e-3) / max(1, cfg.warmup_epochs))
    else:
        cosine = (progress - cfg.warmup_epochs) / max(1, cfg.epochs - cfg.warmup_epochs)
        factor = 0.01 + 0.99 * (1 + math.cos(math.pi * min(1.0, cosine))) / 2
    for group in optimizer.param_groups:
        group["lr"] = group["base_lr"] * factor

# Notebook cell 25 (one based)
def train_one_epoch(model, loader, optimizer, scaler, criterion, cfg, ctx, epoch, ema=None):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    loss_sum = correct = count = 0.0
    started = time.monotonic()
    batches = len(loader)
    for step, (images, labels) in enumerate(loader):
        images = images.to(ctx["device"], non_blocking=True)
        labels = labels.to(ctx["device"], non_blocking=True)
        n = len(labels)
        # Last 15% use unmixed hard targets. Image augmentation remains enabled.
        tail = min(cfg.epochs, max(3, math.ceil(cfg.epochs * cfg.hard_target_tail_ratio)))
        images, labels_a, labels_b, lam = mixed_batch(images, labels, cfg, epoch < cfg.epochs - tail)
        learning_rate_at(optimizer, cfg, epoch, step / batches)
        # Normalize by samples in this accumulation window, including the last
        # partial window and smaller last mini-batch.
        first = (step // cfg.accumulation) * cfg.accumulation
        end = min(first + cfg.accumulation, batches)
        window_samples = min(len(loader.dataset), end * cfg.batch_size) - first * cfg.batch_size
        with amp_context(ctx):
            logits = model(images)
            loss = lam * criterion(logits, labels_a) + (1-lam) * criterion(logits, labels_b)
            scaled_loss = loss * (n / window_samples)
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite loss. Last completed epoch remains saved.")
        scaler.scale(scaled_loss).backward()
        if (step + 1) % cfg.accumulation == 0 or step + 1 == batches:
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            scale_before = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            if ema is not None and scaler.get_scale() >= scale_before:
                ema.update(model)
        predicted = logits.detach().argmax(1)
        correct += float((lam*(predicted == labels_a).float() + (1-lam)*(predicted == labels_b).float()).sum())
        loss_sum += float(loss.detach()) * n
        count += n
        if step == 0 or (step + 1) % 200 == 0 or step + 1 == batches:
            print(f"  epoch {epoch+1:03d}/{cfg.epochs} | batch {step+1:04d}/{batches} | "
                  f"objective loss {loss_sum/count:.4f} | mixed-target acc {100*correct/count:.2f}%", flush=True)
    return {"train_objective_loss": loss_sum/count, "train_mixed_target_accuracy": correct/count,
            "train_seconds": time.monotonic()-started, "learning_rate": optimizer.param_groups[0]["lr"],
            "physical_batch_size": cfg.batch_size, "gradient_accumulation": cfg.accumulation,
            "effective_batch_size": cfg.batch_size * cfg.accumulation, "hard_target_tail_epochs": tail}

# Notebook cell 26 (one based)
@torch.inference_mode()
def evaluate(model, loader, ctx, flip=False, return_probabilities=False):
    model.eval()
    total_loss, correct, count = 0.0, 0, 0
    probabilities, targets = [], []
    for images, labels in loader:
        images = images.to(ctx["device"], non_blocking=True)
        labels = labels.to(ctx["device"], non_blocking=True)
        with amp_context(ctx):
            logits = model(images)
            probs = logits.float().softmax(1)
            if flip:
                probs = (probs + model(torch.flip(images, dims=[3])).float().softmax(1)) / 2
        log_probs = probs.clamp_min(1e-12).log()
        total_loss += float(F.nll_loss(log_probs, labels, reduction="sum"))
        correct += int((probs.argmax(1) == labels).sum())
        count += len(labels)
        if return_probabilities:
            probabilities.append(probs.cpu().numpy())
            targets.append(labels.cpu().numpy())
    result = {"loss": total_loss/count, "accuracy": correct/count, "correct": correct, "n": count}
    if return_probabilities:
        result.update(probabilities=np.concatenate(probabilities), targets=np.concatenate(targets))
    return result

# Notebook cell 27 (one based)
def cpu_state(model):
    return {k: v.detach().cpu() for k, v in model.state_dict().items()}

def snapshot_payload(model, cfg, epoch):
    # Exact float32 weights and buffers, not quantized approximations.
    return {"state_dict": cpu_state(model), "config": asdict(cfg), "epoch": epoch,
            "precision": "float32", "version": VERSION}

def dataset_for(ctx, cfg, indices, training=False):
    return ImageSubset(ctx["images"], ctx["labels"], indices, make_transforms(ctx, cfg, training))

# Notebook cell 28 (one based)
def _train_experiment_once(ctx, cfg, physical_batch, accumulation):
    directory = experiment_dir(ctx, cfg)
    directory.mkdir(parents=True, exist_ok=True)
    summary_path = directory / "summary.json"
    if summary_path.exists():
        print("Already completed:", cfg.name)
        return json.loads(summary_path.read_text())
    if (ctx["run"] / "selection_frozen.json").exists():
        raise RuntimeError("Selection is frozen. Do not add experiments after opening test labels.")
    check_budget(ctx)
    seed_everything(cfg.seed)
    last_path = directory / "last.pt"
    model = build_model(cfg, initialize_pretrained=not last_path.exists()).to(ctx["device"])
    optimizer = make_optimizer(model, cfg)
    scaler = torch.amp.GradScaler("cuda", enabled=ctx["amp_dtype"] == torch.float16)
    runtime_cfg = replace(cfg, batch_size=physical_batch, accumulation=accumulation)
    ema = ExponentialAverage(model, cfg.ema_decay) if cfg.ema_decay else None
    start, history, best_accuracy, best_loss, best_epoch, stale = 0, [], -1.0, float("inf"), 0, 0
    if last_path.exists():
        checkpoint = load_own_checkpoint(last_path)
        if checkpoint["config"] != asdict(cfg):
            raise ValueError("Checkpoint configuration mismatch.")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        if checkpoint.get("scaler_enabled", True) == scaler.is_enabled():
            scaler.load_state_dict(checkpoint["scaler"])
        else:
            print("AMP format changed with the GPU; optimizer restored, gradient scaler restarted.")
        if ema is not None:
            ema.model.load_state_dict(checkpoint["ema"])
            ema.updates = checkpoint["ema_updates"]
        start, history = checkpoint["epoch"], checkpoint["history"]
        best_accuracy, best_loss = checkpoint["best_accuracy"], checkpoint["best_loss"]
        best_epoch, stale = checkpoint["best_epoch"], checkpoint["stale"]
        del checkpoint
        print(f"Resuming {cfg.name} after epoch {start}.")
    write_json(directory / "config.json", asdict(cfg))
    (directory / "architecture.txt").write_text(str(model), encoding="utf-8")
    validation_loader = make_loader(dataset_for(ctx, cfg, ctx["val_idx"]), physical_batch, ctx)
    criterion = nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)
    interval = max(1, math.ceil(cfg.epochs / max(1, cfg.snapshot_count)))
    print("Experiment:", json.dumps(asdict(cfg)))
    print("Parameters:", sum(p.numel() for p in model.parameters()))
    if cfg.arch.startswith("convnext"):
        write_json(directory / "pretrained_config.json", model.pretrained_cfg)
    for epoch in range(start, cfg.epochs):
        if cfg.patience and stale >= cfg.patience:
            break
        check_budget(ctx)
        epoch_started = time.monotonic()
        seed_everything(cfg.seed + epoch * 1009)
        train_loader = make_loader(dataset_for(ctx, cfg, ctx["train_idx"], True), physical_batch,
                                   ctx, shuffle=True, seed=cfg.seed + epoch * 1009)
        row = train_one_epoch(model, train_loader, optimizer, scaler, criterion, runtime_cfg, ctx, epoch, ema)
        evaluated_model = ema.model if ema is not None else model
        metrics = evaluate(evaluated_model, validation_loader, ctx)
        row.update(epoch=epoch+1, validation_loss=metrics["loss"], validation_accuracy=metrics["accuracy"],
                   epoch_compute_seconds=time.monotonic()-epoch_started)
        history.append(row)
        improved = (metrics["accuracy"] > best_accuracy or
                    (metrics["accuracy"] == best_accuracy and metrics["loss"] < best_loss))
        if improved:
            best_accuracy, best_loss, best_epoch, stale = metrics["accuracy"], metrics["loss"], epoch+1, 0
            save_torch(directory / "best.pt", snapshot_payload(evaluated_model, cfg, epoch+1))
        else:
            stale += 1
        if epoch == 0 or (epoch+1) % interval == 0 or epoch+1 == cfg.epochs:
            save_torch(directory / "snapshots" / f"epoch_{epoch+1:04d}.pt",
                       snapshot_payload(evaluated_model, cfg, epoch+1))
        save_torch(last_path, {"config": asdict(cfg), "epoch": epoch+1, "model": cpu_state(model),
                              "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
                              "scaler_enabled": scaler.is_enabled(), "amp_dtype": str(ctx["amp_dtype"]),
                              "ema": cpu_state(ema.model) if ema else None,
                              "ema_updates": ema.updates if ema else 0, "history": history,
                              "best_accuracy": best_accuracy, "best_loss": best_loss,
                              "best_epoch": best_epoch, "stale": stale, "version": VERSION})
        pd.DataFrame(history).to_csv(directory / "history.csv", index=False)
        print(f"{cfg.name} | epoch {epoch+1}: val loss={metrics['loss']:.4f}, "
              f"val accuracy={100*metrics['accuracy']:.2f}%, best epoch={best_epoch}", flush=True)
        remaining_hours = (cfg.epochs-epoch-1) * row["epoch_compute_seconds"] / 3600
        print(f"Observed compute: {row['epoch_compute_seconds']:.0f} s/epoch; "
              f"rough remaining time for this model: {remaining_hours:.2f} h, "
              "excluding checkpoint writes and later stages.", flush=True)
        del train_loader
    summary = {"experiment_id": experiment_id(cfg), "name": cfg.name, "config": asdict(cfg),
               "best_validation_accuracy": best_accuracy, "best_validation_loss": best_loss,
               "best_epoch": best_epoch, "epochs_completed": len(history),
               "parameters": sum(p.numel() for p in model.parameters()),
               "evaluated_weights": "EMA" if ema else "raw", "completed_at": utc_now(),
               "final_train_objective_loss": history[-1]["train_objective_loss"],
               "best_epoch_train_objective_loss": history[best_epoch-1]["train_objective_loss"],
               "last_physical_batch_size": physical_batch, "last_gradient_accumulation": accumulation,
               "effective_batch_size": physical_batch * accumulation}
    write_json(summary_path, summary)
    plot_training_history(ctx, directory, cfg.name)
    del model, optimizer, scaler, ema, validation_loader
    gc.collect(); torch.cuda.empty_cache()
    return summary


def train_experiment(ctx, cfg):
    directory = experiment_dir(ctx, cfg)
    runtime_path = directory / "runtime_batch.json"
    if runtime_path.exists():
        policy = json.loads(runtime_path.read_text())
    else:
        policy = {"physical_batch": cfg.batch_size, "effective_batch": cfg.batch_size*cfg.accumulation,
                  "oom_adjustments": [], "note": "BN uses the physical batch, not the accumulated batch."}
    physical_batch = int(policy["physical_batch"])
    effective_batch = int(policy["effective_batch"])
    while True:
        assert effective_batch % physical_batch == 0
        accumulation = effective_batch // physical_batch
        write_json(runtime_path, policy)
        budget_exhausted = False
        try:
            return _train_experiment_once(ctx, cfg, physical_batch, accumulation)
        except torch.cuda.OutOfMemoryError:
            # The failed helper frame is freed when this except block ends.
            failed_batch = physical_batch
        except SessionBudgetReached:
            budget_exhausted = True
        gc.collect()
        torch.cuda.empty_cache()
        if budget_exhausted:
            # Raise only after releasing the helper traceback and its model tensors.
            raise SessionBudgetReached("Session budget reached. Completed epochs are saved and GPU model "
                                       "references were released. Rerun with the same settings to resume.") from None
        if failed_batch <= 2:
            raise RuntimeError("GPU memory is still insufficient at batch 2. Progress is saved; "
                               "reconnect to a larger GPU and rerun with the same settings.")
        physical_batch = max(2, failed_batch // 2)
        policy["physical_batch"] = physical_batch
        policy["oom_adjustments"].append({"at": utc_now(), "from": failed_batch,
                                          "to": physical_batch, "gpu": torch.cuda.get_device_name(0)})
        write_json(runtime_path, policy)
        print(f"GPU memory recovery: physical batch {failed_batch} -> {physical_batch}, "
              f"accumulation -> {effective_batch // physical_batch}. "
              "Reloading the last completed epoch; the interrupted epoch will repeat.", flush=True)

# Notebook cell 29 (one based)
def plot_training_history(ctx, directory, name):
    history = pd.read_csv(directory / "history.csv")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    axes[0].plot(history.epoch, history.train_objective_loss, label="Train objective")
    axes[0].plot(history.epoch, history.validation_loss, label="Validation clean CE")
    axes[0].set_ylabel("Loss"); axes[0].legend()
    axes[1].plot(history.epoch, history.validation_accuracy*100, label="Validation")
    axes[1].set_ylabel("Accuracy (%)"); axes[1].legend()
    axes[2].plot(history.epoch, history.learning_rate)
    axes[2].set_ylabel("Backbone learning rate")
    for ax in axes:
        ax.set_xlabel("Epoch"); ax.grid(alpha=0.25)
    fig.suptitle(name + " | Selection uses validation only; train objective may include mixed targets")
    fig.tight_layout()
    save_figure(ctx, "history_" + directory.name, fig)

# Notebook cell 31 (one based)
def build_experiment_plan(ctx):
    saved = ctx["run"] / "experiment_plan.json"
    if saved.exists():
        # Keep the original plan when resuming on another type of GPU.
        return [Experiment(**config) for config in json.loads(saved.read_text())]
    profile = ctx["profile"]
    comparison_epochs = {"free": 8, "quality": 12, "maximum": 15}[profile]
    base = Experiment("01_baseline_no_augmentation", epochs=comparison_epochs,
                      augmentation="none", snapshot_count=4)
    plan = [base,
            replace(base, name="02_basic_augmentation", augmentation="basic"),
            replace(base, name="03_lower_learning_rate", augmentation="basic", lr=0.01),
            replace(base, name="04_deeper_cnn", augmentation="basic", arch="deep"),
            replace(base, name="05_smaller_batch", augmentation="basic", batch_size=64),
            replace(base, name="06_all_suggested_augmentations", augmentation="all_demo")]
    roomy = ctx["gpu_memory_gb"] >= 22
    wide_batch = 128 if roomy else 64
    wide = Experiment("07_wide_resnet_randaugment", arch="wrn16_4" if profile == "free" else "wrn28_10",
                      epochs={"free": 60, "quality": 160, "maximum": 200}[profile],
                      batch_size=wide_batch, accumulation=128//wide_batch, lr=0.1, head_lr=0.1,
                      dropout=0.1, augmentation="strong", label_smoothing=0.05,
                      mixup_alpha=0.2, cutmix_alpha=1.0, warmup_epochs=5,
                      ema_decay=0.998, snapshot_count=10, randaugment_magnitude=9,
                      erasing_probability=0.2, hard_target_tail_ratio=0.15)
    plan.append(wide)
    if ctx["allow_pretraining"]:
        name = "convnext_tiny.fb_in22k_ft_in1k" if profile == "free" else "convnext_base.fb_in22k_ft_in1k"
        transfer_batch = 32 if roomy else 16
        transfer = Experiment("08_imagenet_transfer_moderate", arch=name,
                              epochs={"free": 15, "quality": 30, "maximum": 40}[profile],
                              batch_size=transfer_batch, accumulation=128//transfer_batch,
                              lr=5e-5, head_lr=5e-4, optimizer="adamw", weight_decay=0.05,
                              dropout=0.0, augmentation="strong", label_smoothing=0.05,
                              mixup_alpha=0.2, cutmix_alpha=0.8, warmup_epochs=3,
                              ema_decay=0.998, image_size=224, snapshot_count=10, grad_clip=1.0,
                              randaugment_magnitude=6, erasing_probability=0.15,
                              hard_target_tail_ratio=0.15, gradient_checkpointing=not roomy)
        plan.append(transfer)
        if profile == "maximum":
            # Different seed AND augmentation strength for predictive diversity.
            # This is a performance extension, not a seed-only controlled ablation.
            plan.append(replace(transfer, name="09_imagenet_transfer_stronger_seed123", seed=123,
                                randaugment_magnitude=9, erasing_probability=0.25))
    return plan

def show_plan(ctx, plan):
    table = pd.DataFrame([{"name": c.name, "architecture": c.arch, "epochs": c.epochs,
                           "batch": c.batch_size, "effective_batch": c.batch_size*c.accumulation,
                           "LR": c.lr, "augmentation": c.augmentation,
                           "external_pretraining": c.arch.startswith("convnext"),
                           "RandAugment_M": c.randaugment_magnitude,
                           "gradient_checkpointing": c.gradient_checkpointing} for c in plan])
    print(table.to_string(index=False))
    table.to_csv(ctx["run"] / "experiment_plan.csv", index=False)
    write_json(ctx["run"] / "experiment_plan.json", [asdict(c) for c in plan])
    # Approximate weights-only storage, excluding optimizer and current training copies.
    print("Maximum: two transfer recipes plus a long scratch run; multiple GPU sessions and several GB in Drive may be needed.")
    print("Physical batch follows GPU memory and can back off after OOM. Effective batch stays fixed; changes are recorded.")
    print("No runtime or score is promised. Check epoch timing and your Colab resource panel.")
    return table

def run_experiments(ctx, plan):
    summaries = []
    for cfg in plan:
        summaries.append(train_experiment(ctx, cfg))
        pd.DataFrame([{k: v for k, v in s.items() if k != "config"} for s in summaries]).to_csv(
            ctx["run"] / "validation_leaderboard.csv", index=False)
    table = pd.read_csv(ctx["run"] / "validation_leaderboard.csv")
    print(table.sort_values("best_validation_accuracy", ascending=False).to_string(index=False))
    fig, ax = plt.subplots(figsize=(11, 5))
    ranked = table.sort_values("best_validation_accuracy")
    ax.barh(ranked.name, ranked.best_validation_accuracy*100, color="#286b9b")
    ax.set_xlabel("Best validation accuracy (%)"); ax.set_title("Task 5 | Validation-only experiment comparison")
    ax.grid(axis="x", alpha=0.25)
    save_figure(ctx, "task5_validation_comparison", fig)
    return summaries

# Notebook cell 36 (one based)
def load_model_at(ctx, cfg, path):
    check_budget(ctx)
    checkpoint = load_own_checkpoint(path)
    if checkpoint["config"] != asdict(cfg):
        raise ValueError("Model configuration differs from its checkpoint.")
    model = build_model(cfg, initialize_pretrained=False)
    model.load_state_dict(checkpoint["state_dict"])
    model = model.to(ctx["device"]).eval()
    if hasattr(model, "set_grad_checkpointing"):
        model.set_grad_checkpointing(False)
    del checkpoint
    return model

def probability_metrics(probabilities, targets):
    probabilities = np.asarray(probabilities, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.int64)
    assert probabilities.shape == (len(targets), 10)
    assert np.isfinite(probabilities).all()
    predicted = probabilities.argmax(1)
    return {"loss": float(-np.log(np.maximum(probabilities[np.arange(len(targets)), targets], 1e-12)).mean()),
            "accuracy": float((predicted == targets).mean()),
            "correct": int((predicted == targets).sum()), "n": int(len(targets))}

def selection_key(result):
    return (result["accuracy"], -result["loss"])

def freeze_selection(ctx, plan, summaries):
    frozen_path = ctx["run"] / "selection_frozen.json"
    if frozen_path.exists():
        frozen = json.loads(frozen_path.read_text())
        if frozen["plan_hash"] != fingerprint([asdict(c) for c in plan]):
            raise RuntimeError("The plan changed after final selection. Restore original settings.")
        print("Using existing frozen selection:", frozen["kind"], frozen["validation_metrics"])
        return frozen
    by_id = {experiment_id(c): c for c in plan}
    ranked = sorted(summaries, key=lambda s: (s["best_validation_accuracy"], -s["best_validation_loss"]), reverse=True)
    baseline_id = experiment_id(plan[0])
    best_scratch = next(s for s in ranked if not s["config"]["arch"].startswith("convnext"))
    shortlist = [s["experiment_id"] for s in ranked if s["experiment_id"] != baseline_id][:3]
    if best_scratch["experiment_id"] not in shortlist and best_scratch["experiment_id"] != baseline_id:
        shortlist = shortlist[:2] + [best_scratch["experiment_id"]]
    selected_ids = list(dict.fromkeys([baseline_id] + shortlist))
    candidates, members, target_reference, prob_by_key = [], {}, None, {}
    for identifier in selected_ids:
        cfg = by_id[identifier]
        directory = experiment_dir(ctx, cfg)
        model = load_model_at(ctx, cfg, directory / "best.pt")
        # Resolution is another validation-only inference choice, never chosen on test.
        sizes = [cfg.image_size, 288] if cfg.arch.startswith("convnext") else [cfg.image_size]
        checkpoint_hash = file_sha256(directory / "best.pt")
        for size in sizes:
            eval_cfg = replace(cfg, image_size=size)
            loader = evaluation_loader(ctx, eval_cfg, dataset_for(ctx, eval_cfg, ctx["val_idx"]))
            for flip in [False, True]:
                suffix = f"r{size}_" + ("flip" if flip else "plain")
                cache_path = directory / ("validation_" + suffix + ".npz")
                if cache_path.exists():
                    cache = np.load(cache_path)
                    probs, targets = cache["probabilities"], cache["targets"]
                else:
                    result = evaluate(model, loader, ctx, flip=flip, return_probabilities=True)
                    probs, targets = result["probabilities"], result["targets"]
                    np.savez_compressed(cache_path, probabilities=probs, targets=targets)
                metrics = probability_metrics(probs, targets)
                if target_reference is None:
                    target_reference = targets
                assert np.array_equal(target_reference, targets)
                key = identifier + "__" + suffix
                members[key] = {"id": key, "experiment_id": identifier, "config": asdict(cfg),
                                "flip": flip, "eval_size": size, "validation_metrics": metrics,
                                "checkpoint_sha256": checkpoint_hash}
                prob_by_key[key] = probs
                candidates.append({"kind": "single", "members": [key], "weights": [1.0], **metrics})
            del loader
        del model; gc.collect(); torch.cuda.empty_cache()
    # Keep one validation-selected TTA/resolution variant per distinct model.
    ensemble_keys = []
    for identifier in shortlist:
        options = [c for c in candidates if members[c["members"][0]]["experiment_id"] == identifier]
        ensemble_keys.append(max(options, key=selection_key)["members"][0])
    for i, left in enumerate(ensemble_keys):
        for right in ensemble_keys[i+1:]:
            for numerator in range(1, 10):
                weight = numerator / 10
                probs = weight*prob_by_key[left] + (1-weight)*prob_by_key[right]
                candidates.append({"kind": "ensemble", "members": [left, right],
                                   "weights": [weight, 1-weight], **probability_metrics(probs, target_reference)})
    if len(ensemble_keys) == 3:
        # Actual three-member simplex grid: positive weights that sum to one.
        for a in range(1, 9):
            for b in range(1, 10-a):
                weights = [a/10, b/10, (10-a-b)/10]
                probs = sum(w*prob_by_key[k] for w, k in zip(weights, ensemble_keys))
                candidates.append({"kind": "ensemble", "members": list(ensemble_keys),
                                   "weights": weights, **probability_metrics(probs, target_reference)})
        weights = [1/3]*3
        probs = sum(prob_by_key[k] for k in ensemble_keys)/3
        candidates.append({"kind": "ensemble", "members": list(ensemble_keys),
                           "weights": weights, **probability_metrics(probs, target_reference)})
    winner = max(candidates, key=selection_key)
    baseline_key = baseline_id + "__r32_plain"
    scratch_key = best_scratch["experiment_id"] + "__r32_plain"
    frozen = {"version": VERSION, "created_at": utc_now(), "plan_hash": fingerprint([asdict(c) for c in plan]),
              "kind": winner["kind"], "members": [members[k] for k in winner["members"]],
              "weights": winner["weights"], "validation_metrics": {k: winner[k] for k in ["loss", "accuracy", "correct", "n"]},
              "baseline": members[baseline_key], "scratch_reference": members[scratch_key],
              "search_candidates": len(candidates), "ensemble_grid_step": 0.1,
              "selection_data": "5000 held-out validation images; no official test labels",
              "validation_caution": "More validation choices can increase selection optimism. Only official test measures final holdout performance.",
              "test_curve_policy": "Retrospective evaluation of saved checkpoints after this selection is frozen. "
                                   "Test curves never select epochs, hyperparameters, weights, TTA or resolution."}
    write_json(ctx["run"] / "validation_selection_candidates.json", candidates)
    write_json(frozen_path, frozen)
    print("SELECTION FROZEN BEFORE TEST ACCESS")
    print(json.dumps(frozen, indent=2))
    return frozen

def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(8*1024*1024), b""):
            h.update(block)
    return h.hexdigest()


def evaluation_loader(ctx, cfg, dataset):
    # Conservative inference batch for 288px evaluation on a small GPU.
    limit = (32 if ctx["gpu_memory_gb"] >= 22 else 16) if cfg.arch.startswith("convnext") else 128
    if cfg.arch.startswith("convnext") and cfg.image_size > 224:
        limit = max(4, limit // 2)
    return make_loader(dataset, min(cfg.batch_size, limit), ctx)

def member_eval_config(member):
    cfg = Experiment(**member["config"])
    return replace(cfg, image_size=int(member.get("eval_size", cfg.image_size)))

# Notebook cell 39 (one based)
def open_test_after_freeze(ctx):
    if not (ctx["run"] / "selection_frozen.json").exists():
        raise RuntimeError("Freeze validation selection before test access.")
    return torchvision.datasets.CIFAR10(root=str(ctx["data"]), train=False, download=True)

def infer_member(ctx, member, split, raw_test=None):
    cfg = Experiment(**member["config"])
    eval_cfg = member_eval_config(member)
    directory = experiment_dir(ctx, cfg)
    model_path = directory / "best.pt"
    if file_sha256(model_path) != member["checkpoint_sha256"]:
        raise RuntimeError("Frozen model file changed. Do not continue final evaluation.")
    if split == "test":
        dataset = ImageSubset(raw_test.data, raw_test.targets, np.arange(len(raw_test)), make_transforms(ctx, eval_cfg, False))
    elif split == "train_clean":
        dataset = dataset_for(ctx, eval_cfg, ctx["train_idx"])
    else:
        raise ValueError(split)
    suffix = f"_r{eval_cfg.image_size}_" + ("flip" if member["flip"] else "plain")
    cache_path = directory / (split + suffix + ".npz")
    if cache_path.exists():
        cache = np.load(cache_path)
        return cache["probabilities"], cache["targets"]
    model = load_model_at(ctx, cfg, model_path)
    result = evaluate(model, evaluation_loader(ctx, eval_cfg, dataset), ctx,
                      flip=member["flip"], return_probabilities=True)
    np.savez_compressed(cache_path, probabilities=result["probabilities"], targets=result["targets"])
    del model; gc.collect(); torch.cuda.empty_cache()
    return result["probabilities"], result["targets"]

def wilson_interval(correct, n, z=1.96):
    p = correct / n
    center = (p + z*z/(2*n)) / (1+z*z/n)
    half = z*math.sqrt(p*(1-p)/n + z*z/(4*n*n)) / (1+z*z/n)
    return [center-half, center+half]

def final_evaluation(ctx, frozen):
    raw_test = open_test_after_freeze(ctx)
    test_probs = train_probs = test_targets = train_targets = None
    for weight, member in zip(frozen["weights"], frozen["members"]):
        p_test, y_test = infer_member(ctx, member, "test", raw_test)
        p_train, y_train = infer_member(ctx, member, "train_clean")
        if test_probs is None:
            test_probs, train_probs = weight*p_test, weight*p_train
            test_targets, train_targets = y_test, y_train
        else:
            assert np.array_equal(test_targets, y_test) and np.array_equal(train_targets, y_train)
            test_probs += weight*p_test
            train_probs += weight*p_train
    baseline_probs, baseline_targets = infer_member(ctx, frozen["baseline"], "test", raw_test)
    scratch_probs, scratch_targets = infer_member(ctx, frozen["scratch_reference"], "test", raw_test)
    assert np.array_equal(test_targets, baseline_targets)
    assert np.array_equal(test_targets, scratch_targets)
    test = probability_metrics(test_probs, test_targets)
    train = probability_metrics(train_probs, train_targets)
    baseline = probability_metrics(baseline_probs, baseline_targets)
    scratch = probability_metrics(scratch_probs, scratch_targets)
    interval = wilson_interval(test["correct"], test["n"])
    gap = train["accuracy"] - frozen["validation_metrics"]["accuracy"]
    final = {"created_at": utc_now(), "status": "measured_in_colab", "dataset": "CIFAR-10",
             "baseline_test": baseline, "scratch_reference_test": scratch, "final_test": test,
             "final_validation": frozen["validation_metrics"], "clean_train": train,
             "train_minus_validation_accuracy": gap, "test_accuracy_95_percent_wilson_interval": interval,
             "target_99_percent_achieved": bool(test["accuracy"] >= 0.99),
             "external_pretraining_used": any(m["config"]["arch"].startswith("convnext") for m in frozen["members"]),
             "overfitting_note": "A small observed generalization gap is evidence, not proof of no overfitting. "
                                 "Mixed-target objective loss is not the clean training cross-entropy.",
             "selection": frozen}
    write_json(ctx["run"] / "final_results.json", final)
    np.savez_compressed(ctx["run"] / "final_predictions.npz", probabilities=test_probs, targets=test_targets)
    rows = [{"evaluation": "Baseline test", **baseline},
            {"evaluation": "Validation-selected scratch model test", **scratch},
            {"evaluation": "Selected validation", **frozen["validation_metrics"]},
            {"evaluation": "Selected full clean training set", **train},
            {"evaluation": "Selected final test", **test}]
    pd.DataFrame(rows).to_csv(ctx["run"] / "final_metrics.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False))
    print(f"Final test accuracy: {100*test['accuracy']:.2f}% ({test['correct']}/{test['n']})")
    print(f"95% Wilson interval: [{100*interval[0]:.2f}%, {100*interval[1]:.2f}%]")
    print(f"Clean full training minus validation gap: {100*gap:.2f} percentage points.")
    if gap > 0.03:
        print("Generalization gap is noticeable; report it honestly. Do not retune using test results.")
    final_diagnostics(ctx, raw_test, test_probs, test_targets)
    return final

def final_diagnostics(ctx, raw_test, probabilities, targets):
    predicted = probabilities.argmax(1)
    cm = confusion_matrix(targets, predicted, labels=np.arange(10))
    pd.DataFrame(cm, index=CLASSES, columns=CLASSES).to_csv(ctx["run"] / "confusion_matrix.csv")
    report = classification_report(targets, predicted, target_names=CLASSES, output_dict=True, zero_division=0)
    write_json(ctx["run"] / "classification_report.json", report)
    pd.DataFrame(report).transpose().to_csv(ctx["run"] / "classification_report.csv")
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(cm, cmap="Blues")
    for i in range(10):
        for j in range(10):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max()/2 else "black", fontsize=8)
    ax.set_xticks(range(10), CLASSES, rotation=45, ha="right")
    ax.set_yticks(range(10), CLASSES)
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); ax.set_title("Frozen final model | Official test set")
    fig.colorbar(im, ax=ax); fig.tight_layout()
    save_figure(ctx, "final_confusion_matrix", fig)
    for name, indices in [("predictions", np.arange(24)),
                          ("errors", np.flatnonzero(predicted != targets)[:24])]:
        if not len(indices):
            continue
        fig, axes = plt.subplots(math.ceil(len(indices)/6), 6, figsize=(15, 2.7*math.ceil(len(indices)/6)), squeeze=False)
        for ax in axes.flat:
            ax.axis("off")
        for ax, i in zip(axes.flat, indices):
            ax.imshow(raw_test.data[i])
            ax.set_title(f"Actual: {CLASSES[targets[i]]}\nPred: {CLASSES[predicted[i]]} "
                         f"({100*probabilities[i,predicted[i]]:.1f}%)", fontsize=8,
                         color="green" if predicted[i] == targets[i] else "darkred")
        fig.suptitle("Official test " + name + " | Diagnostic only, after selection freeze")
        fig.tight_layout(); save_figure(ctx, "final_" + name, fig)

# Notebook cell 42 (one based)
def retrospective_test_curves(ctx, frozen):
    """Evaluate archived checkpoints after selection; never choose a new winner."""
    raw_test = open_test_after_freeze(ctx)
    # For an ensemble, each component has its own learning curve. They can have
    # different architectures/epoch counts, so do not invent a common ensemble epoch.
    component_curves = []
    seen = set()
    for member in frozen["members"]:
        identifier = member["experiment_id"]
        if identifier in seen:
            continue
        seen.add(identifier)
        cfg = Experiment(**member["config"])
        eval_cfg = member_eval_config(member)
        directory = experiment_dir(ctx, cfg)
        history = pd.read_csv(directory / "history.csv").set_index("epoch")
        selected_epoch = json.loads((directory / "summary.json").read_text())["best_epoch"]
        dataset = ImageSubset(raw_test.data, raw_test.targets, np.arange(len(raw_test)),
                              make_transforms(ctx, eval_cfg, False))
        loader = evaluation_loader(ctx, eval_cfg, dataset)
        csv_path = directory / "retrospective_test_curve.csv"
        rows = pd.read_csv(csv_path).to_dict("records") if csv_path.exists() else []
        done = {int(row["epoch"]) for row in rows}
        paths = list(sorted((directory / "snapshots").glob("epoch_*.pt"))) + [directory / "best.pt"]
        for path in paths:
            checkpoint = load_own_checkpoint(path)
            epoch = checkpoint["epoch"]
            del checkpoint
            if epoch in done:
                continue
            model = load_model_at(ctx, cfg, path)
            result = evaluate(model, loader, ctx, flip=member["flip"])
            rows.append({"epoch": epoch, "train_objective_loss": float(history.loc[epoch, "train_objective_loss"]),
                         "validation_loss_at_training_resolution": float(history.loc[epoch, "validation_loss"]),
                         "test_eval_size": eval_cfg.image_size, "test_flip_averaging": member["flip"],
                         "test_loss": result["loss"], "test_accuracy": result["accuracy"],
                         "is_validation_selected_checkpoint": epoch == selected_epoch})
            done.add(epoch)
            pd.DataFrame(rows).sort_values("epoch").to_csv(csv_path, index=False)
            del model; gc.collect(); torch.cuda.empty_cache()
        table = pd.DataFrame(rows).sort_values("epoch")
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        axes[0].plot(table.epoch, table.train_objective_loss, "o-", color="#286b9b")
        axes[0].set_ylabel("Training objective loss")
        axes[1].plot(table.epoch, table.test_loss, "o-", color="#bc4b36")
        axes[1].set_ylabel("Test cross-entropy loss")
        axes[2].plot(table.epoch, table.test_accuracy*100, "o-", color="#2a8754")
        axes[2].set_ylabel("Test accuracy (%)")
        for ax in axes:
            ax.set_xlabel("Saved checkpoint epoch"); ax.grid(alpha=0.25)
        fig.suptitle(cfg.name + f" | {eval_cfg.image_size}px, flip={member['flip']} | Test curves after selection freeze")
        fig.tight_layout(); save_figure(ctx, "task5_required_test_curves_" + identifier, fig)
        component_curves.append({"experiment": identifier, "points": len(table)})
    write_json(ctx["run"] / "test_curve_manifest.json", {
        "policy": frozen["test_curve_policy"], "component_curves": component_curves,
        "ensemble_note": "Final ensemble loss/accuracy are reported in final_results.json. "
                         "Per-component epoch curves are labeled explicitly; no common ensemble epoch is fabricated."})
    return component_curves

# Notebook cell 45 (one based)
def export_results(ctx, frozen, final):
    run = ctx["run"]
    notes = ["# Results evidence for ARTI 502 Assignment 2", "",
             "Measured in Google Colab. This is a results handoff, not the final README or report.", "",
             f"- Final test accuracy: {100*final['final_test']['accuracy']:.2f}%",
             f"- Final test loss: {final['final_test']['loss']:.6f}",
             f"- Full clean training loss (n=45000): {final['clean_train']['loss']:.6f}",
             f"- Validation accuracy: {100*final['final_validation']['accuracy']:.2f}%",
             f"- External ImageNet pretraining used: {final['external_pretraining_used']}",
             f"- Frozen predictor: {frozen['kind']}", "",
             "## Interpretation", "",
             "All tuning, checkpoint selection, TTA, inference resolution and ensemble weights used validation data.",
             "Test checkpoint curves were produced retrospectively after the selection freeze.",
             "No claim of 99% or absence of overfitting is made without measured evidence.",
             "The training objective can contain smoothing and mixed targets; use full clean training CE for direct comparison.",
             "For an ensemble, report each member's training objective separately and the ensemble's clean training loss.",
             "Clean training metrics use the full 45000-image training split, with deterministic evaluation transforms.", "",
             "## Screenshots to capture from the executed notebook", "",
             "1. Environment, GPU, and successful dataset loading.",
             "2. BasicCNN code, printed architecture and shape verification.",
             "3. train_one_epoch and evaluate source code.",
             "4. Tensor dimensions, image grid and augmentation gallery.",
             "5. Experiment plan, progress output and validation comparison.",
             "6. Frozen selection, final metrics, required test curves and confusion matrix.", "",
             "Submit screenshots of actual executed code/output. Generated charts do not replace code screenshots.",
             "Save the executed .ipynb with outputs and send it together with results_for_review.zip.", "",
             "Do not upload checkpoint binaries to a normal GitHub source repository."]
    (run / "RESULTS_HANDOFF.md").write_text("\n".join(notes), encoding="utf-8")
    write_json(run / "notebook_revision.json", {"version": VERSION, "source_of_truth": "executed v2 notebook",
                                               "other_preparation_files": "not updated; update after results review"})
    # Include lightweight evidence; exclude large weights, optimizer states and source data.
    archive = run / "results_for_review.zip"
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for path in sorted(run.rglob("*")):
            if path.is_file() and path.suffix.lower() in {".json", ".csv", ".png", ".txt", ".md"}:
                z.write(path, path.relative_to(run))
    print("Results saved in:", run)
    print("Send results_for_review.zip and your executed notebook for the final report/README.")
    print("Evidence ZIP:", archive)
    return archive

def run_all(profile="maximum", allow_external_pretraining=True, session_hours=10.5):
    ctx = setup_runtime(profile, allow_external_pretraining, session_hours)
    prepare_data(ctx)
    show_data(ctx)
    show_augmentations(ctx)
    preview_network(ctx)
    plan = build_experiment_plan(ctx)
    show_plan(ctx, plan)
    summaries = run_experiments(ctx, plan)
    frozen = freeze_selection(ctx, plan, summaries)
    final = final_evaluation(ctx, frozen)
    retrospective_test_curves(ctx, frozen)
    return export_results(ctx, frozen, final)


def main():
    """Run the notebook workflow explicitly in Google Colab."""
    ctx = setup_runtime(
        profile=PROFILE,
        allow_external_pretraining=ALLOW_EXTERNAL_PRETRAINING,
        session_hours=SESSION_BUDGET_HOURS,
        use_drive=USE_DRIVE,
        project_name=PROJECT_NAME,
        fast_mode=FAST_MODE,
    )
    prepare_data(ctx)
    show_data(ctx)
    show_augmentations(ctx)
    preview_network(ctx)
    plan = build_experiment_plan(ctx)
    show_plan(ctx, plan)
    summaries = run_experiments(ctx, plan)
    frozen = freeze_selection(ctx, plan, summaries)
    final = final_evaluation(ctx, frozen)
    retrospective_test_curves(ctx, frozen)
    return export_results(ctx, frozen, final)


if __name__ == "__main__":
    main()
