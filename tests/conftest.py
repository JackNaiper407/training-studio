"""Shared test fixtures: a tiny synthetic COCO dataset and a tiny random detector, both made offline.

Nothing here downloads anything, so the suite runs on any machine, on CPU, without network.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import pytest

CLASSES = ["cigarette", "smoking"]


def make_coco_dataset(root: Path, counts=None, size=(96, 72), seed=0, val_folder="valid") -> Path:
    """Roboflow-style COCO export: train/ valid/ test/, each with _annotations.coco.json.

    Category 0 is Roboflow's empty "parent" category (no boxes) and must be ignored.
    The last image of each split has no boxes (a "hard negative").
    """
    from PIL import Image, ImageDraw

    counts = counts or {"train": 6, val_folder: 3, "test": 3}
    rng = random.Random(seed)
    w, h = size
    categories = [{"id": 0, "name": "smoking-parent", "supercategory": "none"}] + [
        {"id": i + 1, "name": n, "supercategory": "smoking-parent"} for i, n in enumerate(CLASSES)
    ]
    for split, n in counts.items():
        folder = root / split
        folder.mkdir(parents=True, exist_ok=True)
        images, anns = [], []
        for i in range(n):
            img = Image.new("RGB", (w, h), (rng.randint(0, 60),) * 3)
            draw = ImageDraw.Draw(img)
            if i < n - 1:
                for k in range(rng.randint(1, 2)):
                    cat = 1 + (i + k) % len(CLASSES)
                    bw, bh = rng.randint(12, 30), rng.randint(10, 24)
                    x, y = rng.randint(0, w - bw - 1), rng.randint(0, h - bh - 1)
                    draw.rectangle([x, y, x + bw, y + bh], fill=(230, 40, 40) if cat == 1 else (40, 200, 40))
                    anns.append({"id": len(anns) + 1, "image_id": i, "category_id": cat,
                                 "bbox": [x, y, bw, bh], "area": bw * bh, "iscrowd": 0})
            name = f"img_{i:03d}.jpg"
            img.save(folder / name)
            images.append({"id": i, "file_name": name, "width": w, "height": h})
        (folder / "_annotations.coco.json").write_text(
            json.dumps({"images": images, "annotations": anns, "categories": categories}), encoding="utf-8")
    return root


def make_tiny_detector(folder: Path) -> Path:
    """An ~90k-parameter random RT-DETRv2 + its image processor, saved like a Hub checkpoint."""
    from transformers import RTDetrImageProcessor, RTDetrResNetConfig, RTDetrV2Config, RTDetrV2ForObjectDetection

    backbone = RTDetrResNetConfig(embedding_size=8, hidden_sizes=[8, 16, 24, 32], depths=[1, 1, 1, 1],
                                  layer_type="basic", out_features=["stage2", "stage3", "stage4"])
    config = RTDetrV2Config(
        backbone_config=backbone, use_pretrained_backbone=False,
        encoder_hidden_dim=16, encoder_in_channels=[16, 24, 32], decoder_in_channels=[16, 16, 16],
        d_model=16, encoder_ffn_dim=32, decoder_ffn_dim=32, encoder_layers=1, decoder_layers=2,
        encoder_attention_heads=2, decoder_attention_heads=2, num_queries=20, num_denoising=4,
        num_labels=3,  # deliberately different from the dataset, like a COCO-pretrained checkpoint
    )
    RTDetrV2ForObjectDetection(config).save_pretrained(folder)
    RTDetrImageProcessor().save_pretrained(folder)
    return folder


@pytest.fixture
def coco_dataset(tmp_path) -> Path:
    return make_coco_dataset(tmp_path / "data")


@pytest.fixture(scope="session")
def tiny_detector(tmp_path_factory) -> Path:
    return make_tiny_detector(tmp_path_factory.mktemp("tiny-rtdetr"))


SHAPES = {"red": (220, 40, 40), "green": (40, 200, 40), "blue": (40, 60, 220)}


def make_folder_dataset(root: Path, counts=None, size=(48, 40), seed=0, val_folder="valid") -> Path:
    """Folder-per-class dataset: train/<class>/*.jpg, valid/..., test/...; each class is a colour, so it's learnable."""
    from PIL import Image

    counts = counts or {"train": 4, val_folder: 2, "test": 2}
    rng = random.Random(seed)
    for split, n in counts.items():
        for name, rgb in SHAPES.items():
            folder = root / split / name
            folder.mkdir(parents=True, exist_ok=True)
            for i in range(n):
                jitter = tuple(max(0, min(255, c + rng.randint(-20, 20))) for c in rgb)
                Image.new("RGB", size, jitter).save(folder / f"{name}_{i:02d}.jpg")
    return root


def make_tiny_vit(folder: Path) -> Path:
    """A ~10k-parameter random ViT for 32x32 images (so 224 training also tests position-embedding interpolation)."""
    from transformers import ViTConfig, ViTForImageClassification, ViTImageProcessor

    ViTForImageClassification(ViTConfig(image_size=32, patch_size=8, hidden_size=16, num_hidden_layers=1,
                                         num_attention_heads=2, intermediate_size=32, num_labels=5)).save_pretrained(folder)
    ViTImageProcessor(size={"height": 32, "width": 32}).save_pretrained(folder)
    return folder


def make_tiny_timm(folder: Path) -> Path:
    """A random timm resnet10t saved the way the Hub stores timm models (transformers' timm wrapper)."""
    from transformers import TimmWrapperConfig, TimmWrapperForImageClassification, TimmWrapperImageProcessor

    pre = {"input_size": [3, 64, 64], "mean": [0.5, 0.5, 0.5], "std": [0.25, 0.25, 0.25], "num_classes": 7}
    config = TimmWrapperConfig(architecture="resnet10t", num_labels=7, pretrained_cfg=pre)
    TimmWrapperForImageClassification(config).save_pretrained(folder)
    TimmWrapperImageProcessor(pretrained_cfg=pre).save_pretrained(folder)
    return folder


@pytest.fixture
def folder_dataset(tmp_path) -> Path:
    return make_folder_dataset(tmp_path / "cls-data")


@pytest.fixture(scope="session")
def tiny_vit(tmp_path_factory) -> Path:
    return make_tiny_vit(tmp_path_factory.mktemp("tiny-vit"))


@pytest.fixture(scope="session")
def tiny_timm(tmp_path_factory) -> Path:
    return make_tiny_timm(tmp_path_factory.mktemp("tiny-timm"))
