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
