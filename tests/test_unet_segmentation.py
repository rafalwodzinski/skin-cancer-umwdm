import json

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from src.models.unet_segmentation import (
    SegmentationDataset,
    _mean_dice,
    _resize_and_pad,
    _restore_probability_map,
    build_comparison_table,
    create_segmentation_examples,
    dilate_binary_mask,
    generate_masks,
    load_unet_checkpoint,
    segmentation_loss,
)


def test_dilate_binary_mask_expands_edge_and_validates_inputs():
    probability = np.zeros((9, 9), dtype=np.float32)
    probability[4, 4] = 1.0

    mask = dilate_binary_mask(probability, kernel_size=3, iterations=1)

    assert mask.dtype == np.uint8
    assert np.count_nonzero(mask) == 9
    assert mask[3:6, 3:6].min() == 255
    with pytest.raises(ValueError, match="nieparzystą"):
        dilate_binary_mask(probability, kernel_size=2)


def test_resize_and_restore_preserves_non_square_image_geometry():
    image = np.zeros((60, 120, 3), dtype=np.uint8)
    mask = np.zeros((60, 120), dtype=np.uint8)
    mask[20:40, 40:80] = 1

    _, padded_mask, geometry = _resize_and_pad(image, mask, img_size=64)
    restored = _restore_probability_map(padded_mask.astype(np.float32), 60, 120, geometry)

    assert padded_mask.shape == (64, 64)
    assert restored.shape == (60, 120)
    assert restored[25:35, 50:70].min() == 1.0


def test_segmentation_dataset_uses_synchronized_mask_preprocessing(tmp_path):
    images_dir = tmp_path / "images"
    masks_dir = tmp_path / "masks"
    images_dir.mkdir()
    masks_dir.mkdir()
    image_path = images_dir / "ISIC_001.jpg"
    mask_path = masks_dir / "ISIC_001_segmentation.png"

    image = np.full((48, 96, 3), 120, dtype=np.uint8)
    mask = np.zeros((48, 96), dtype=np.uint8)
    mask[12:36, 24:72] = 255
    Image.fromarray(image).save(image_path)
    Image.fromarray(mask).save(mask_path)

    dataset = SegmentationDataset([(image_path, mask_path)], img_size=64)
    image_tensor, mask_tensor = dataset[0]

    assert image_tensor.shape == (3, 64, 64)
    assert mask_tensor.shape == (1, 64, 64)
    assert set(torch.unique(mask_tensor).tolist()) <= {0.0, 1.0}
    assert mask_tensor.sum() > 0


def test_segmentation_loss_has_gradients_and_mean_dice():
    logits = torch.zeros((2, 1, 16, 16), requires_grad=True)
    targets = torch.zeros_like(logits)
    targets[:, :, 4:12, 4:12] = 1.0

    loss = segmentation_loss(logits, targets)
    loss.backward()

    assert torch.isfinite(loss)
    assert logits.grad is not None
    assert 0.0 <= _mean_dice(logits.detach(), targets) <= 1.0


class _CenterLesionModel(torch.nn.Module):
    def forward(self, images):
        logits = torch.full(
            (images.shape[0], 1, images.shape[2], images.shape[3]),
            -20.0,
            device=images.device,
        )
        height, width = images.shape[-2:]
        logits[:, :, height // 4 : 3 * height // 4, width // 4 : 3 * width // 4] = 20.0
        return logits


def test_generate_masks_covers_test_rows_and_saves_original_shape(tmp_path):
    images_dir = tmp_path / "images"
    masks_dir = tmp_path / "unet_masks"
    images_dir.mkdir()
    records = []
    for image_id, split in (("ISIC_A", "train_val"), ("ISIC_B", "test")):
        image = np.full((40, 80, 3), 160, dtype=np.uint8)
        Image.fromarray(image).save(images_dir / f"{image_id}.jpg")
        records.append({"isic_id": image_id, "split": split})

    saved = generate_masks(
        metadata=pd.DataFrame(records),
        images_dir=images_dir,
        masks_dir=masks_dir,
        model=_CenterLesionModel(),
        device=torch.device("cpu"),
        img_size=64,
        batch_size=2,
        num_workers=0,
    )

    assert {path.name for path in saved} == {"ISIC_A.png", "ISIC_B.png"}
    for path in saved:
        with Image.open(path) as mask:
            assert mask.size == (80, 40)
            assert np.asarray(mask).max() == 255


def test_create_examples_grid_writes_png(tmp_path):
    images_dir = tmp_path / "images"
    masks_dir = tmp_path / "masks"
    images_dir.mkdir()
    masks_dir.mkdir()
    image = np.full((32, 48, 3), 150, dtype=np.uint8)
    Image.fromarray(image).save(images_dir / "ISIC_X.jpg")
    Image.fromarray(np.full((32, 48), 255, dtype=np.uint8)).save(masks_dir / "ISIC_X.png")
    output = tmp_path / "figures" / "unet_segmentation_examples.png"

    saved = create_segmentation_examples(
        metadata=pd.DataFrame([{"isic_id": "ISIC_X"}]),
        images_dir=images_dir,
        masks_dir=masks_dir,
        output_path=output,
        img_size=64,
    )

    assert saved.is_file()
    with Image.open(saved) as figure:
        assert figure.format == "PNG"
        assert figure.info["dpi"][0] >= 299


def test_load_unet_checkpoint_requires_full_state_when_requested(tmp_path):
    source = torch.nn.Sequential(torch.nn.Linear(3, 4), torch.nn.ReLU())
    checkpoint_path = tmp_path / "unet.pth"
    torch.save({"state_dict": source.state_dict()}, checkpoint_path)
    target = torch.nn.Sequential(torch.nn.Linear(3, 4), torch.nn.ReLU())

    matched = load_unet_checkpoint(
        target,
        checkpoint_path,
        torch.device("cpu"),
        require_complete=True,
    )

    assert matched == len(target.state_dict())
    for expected, actual in zip(source.parameters(), target.parameters()):
        assert torch.equal(expected, actual)


def test_comparison_csv_has_per_fold_and_aggregate_metrics(tmp_path):
    baseline_dir = tmp_path / "baseline" / "fold_0"
    masked_dir = tmp_path / "masked" / "fold_0"
    baseline_dir.mkdir(parents=True)
    masked_dir.mkdir(parents=True)
    payload = {
        "class_names": ["Benign", "MEL"],
        "y_true": [0, 1, 0, 1],
        "y_prob": [[0.8, 0.2], [0.2, 0.8], [0.7, 0.3], [0.4, 0.6]],
    }
    baseline_path = baseline_dir / "DenseNet-121_predykcje_fold_0.json"
    masked_path = masked_dir / "DenseNet-121_predykcje_fold_0.json"
    baseline_path.write_text(json.dumps(payload), encoding="utf-8")
    masked = dict(payload)
    masked["y_prob"] = [[0.7, 0.3], [0.1, 0.9], [0.6, 0.4], [0.2, 0.8]]
    masked_path.write_text(json.dumps(masked), encoding="utf-8")

    csv_path = tmp_path / "reports" / "comparison.csv"
    result = build_comparison_table(
        baseline_dir=tmp_path / "baseline",
        masked_dir=tmp_path / "masked",
        folds=[0],
        output_path=csv_path,
    )

    assert csv_path.is_file()
    assert result["fold"].tolist() == [0, "mean", "std"]
    assert "delta_mcc" in result.columns
    assert result.loc[0, "delta_f1_macro"] == 0.0


def test_comparison_table_supports_flat_baseline_dir_and_mask_resume(tmp_path):
    """Sprawdza odczyt płaskiego katalogu baseline (np. models/) i wznawianie masek."""
    flat_baseline_dir = tmp_path / "models_flat"
    masked_fold_dir = tmp_path / "masked" / "fold_0"
    flat_baseline_dir.mkdir(parents=True)
    masked_fold_dir.mkdir(parents=True)

    payload = {
        "class_names": ["Benign", "MEL"],
        "y_true": [0, 1, 0, 1],
        "y_prob": [[0.8, 0.2], [0.2, 0.8], [0.7, 0.3], [0.4, 0.6]],
    }
    (flat_baseline_dir / "DenseNet-121_predykcje_fold_0.json").write_text(
        json.dumps(payload), encoding="utf-8"
    )
    (masked_fold_dir / "DenseNet-121_predykcje_fold_0.json").write_text(
        json.dumps(payload), encoding="utf-8"
    )

    csv_path = tmp_path / "reports" / "comparison_flat.csv"
    result = build_comparison_table(
        baseline_dir=flat_baseline_dir,
        masked_dir=tmp_path / "masked",
        folds=[0],
        output_path=csv_path,
    )
    assert csv_path.is_file()
    assert result.loc[0, "delta_mcc"] == 0.0

    # Test wznawiania masek (istniejąca maska nie jest nadpisywana bez overwrite=True)
    images_dir = tmp_path / "images"
    masks_dir = tmp_path / "masks"
    images_dir.mkdir()
    masks_dir.mkdir()
    Image.fromarray(np.full((32, 32, 3), 100, dtype=np.uint8)).save(images_dir / "ISIC_Z.jpg")
    existing_mask = np.full((32, 32), 123, dtype=np.uint8)
    Image.fromarray(existing_mask).save(masks_dir / "ISIC_Z.png")

    saved = generate_masks(
        metadata=pd.DataFrame([{"isic_id": "ISIC_Z"}]),
        images_dir=images_dir,
        masks_dir=masks_dir,
        model=_CenterLesionModel(),
        device=torch.device("cpu"),
        img_size=64,
        batch_size=1,
        num_workers=0,
        overwrite=False,
    )
    assert [p.name for p in saved] == ["ISIC_Z.png"]
    assert int(np.asarray(Image.open(masks_dir / "ISIC_Z.png")).mean()) == 123
