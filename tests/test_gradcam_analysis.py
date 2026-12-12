import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn as nn
from PIL import Image

from src.models.gradcam_analysis import (
    denormalize_image,
    make_gradcam_overlay,
    make_side_by_side_pair,
    resolve_fold_weights_path,
    resolve_mel_index,
    resolve_target_layers,
    run_analysis,
    shorten_class_name,
)


def test_denormalize_image_restores_rgb_range():
    normalized = torch.zeros(1, 3, 2, 2)
    rgb = denormalize_image(normalized)
    assert rgb.shape == (2, 2, 3)
    assert rgb.dtype == np.float32
    assert rgb.min() >= 0.0
    assert rgb.max() <= 1.0


def test_resolve_mel_index_supports_long_name():
    assert resolve_mel_index(["Benign", "Malignant melanocytic proliferations (Melanoma)"]) == 1


def test_resolve_mel_index_prefers_melanoma_over_benign_melanocytic():
    names = ["Benign melanocytic proliferations", "Malignant melanocytic proliferations (Melanoma)"]
    assert resolve_mel_index(names) == 1


def test_resolve_mel_index_rejects_missing_mel():
    with pytest.raises(ValueError, match="MEL/Melanoma"):
        resolve_mel_index(["AK", "BCC", "NV"])


def test_shorten_class_name_maps_long_isic2024_labels():
    assert shorten_class_name("Malignant melanocytic proliferations (Melanoma)") == "Melanoma (MEL)"
    assert shorten_class_name("Malignant adnexal epithelial proliferations - Follicular") == "Malignant (BCC)"
    assert len(shorten_class_name("Very long custom lesion class label exceeding limit", max_len=20)) <= 20


def test_resolve_target_layers_supports_densenet_and_efficientnet():
    from src.models.densenet import get_model

    dn = get_model(num_classes=3, device="cpu", pretrained=False, model_name="densenet121")
    assert resolve_target_layers(dn) == [dn.features.norm5]

    ef = get_model(num_classes=3, device="cpu", pretrained=False, model_name="efficientnet_b4")
    layers = resolve_target_layers(ef)
    assert len(layers) == 1 and isinstance(layers[0], nn.Module)

    with pytest.raises(ValueError, match="target_layer"):
        resolve_target_layers(nn.Linear(4, 2))


def test_resolve_fold_weights_path_matches_densenet_and_efficientnet_layouts(tmp_path: Path):
    dn_ckpt = tmp_path / "DenseNet-121_fold2.pth"
    dn_ckpt.write_bytes(b"weights")
    assert resolve_fold_weights_path(2, "densenet121", tmp_path) == dn_ckpt

    ef_dir = tmp_path / "eff" / "fold_3"
    ef_dir.mkdir(parents=True)
    ef_ckpt = ef_dir / "EfficientNet-B4_fold3.pth"
    ef_ckpt.write_bytes(b"weights")
    assert resolve_fold_weights_path(3, "efficientnet_b4", tmp_path / "eff") == ef_ckpt


def test_make_gradcam_overlay_and_side_by_side_pair():
    from src.models.densenet import get_model

    model = get_model(num_classes=3, device="cpu", pretrained=False, model_name="densenet121")
    tensor = torch.randn(1, 3, 64, 64)
    overlay, heatmap = make_gradcam_overlay(model, tensor, target_category=1)
    assert overlay.shape == (64, 64, 3)
    assert overlay.dtype == np.uint8
    assert heatmap.shape == (64, 64)

    pair = make_side_by_side_pair(denormalize_image(tensor), overlay, divider_px=4)
    assert pair.shape == (64, 64 * 2 + 4, 3)
    assert pair.dtype == np.uint8


def test_run_analysis_end_to_end_per_fold_zero_leakage(tmp_path: Path):
    from src.models.densenet import get_model

    # Przygotowanie 2 klas (Benign, Melanoma), 2 foldów (0 i 1) i odpowiadających checkpointów per-fold
    class_names = ["Benign (unspecified)", "Malignant melanocytic proliferations (Melanoma)"]
    weights_dir = tmp_path / "models"
    weights_dir.mkdir()
    model = get_model(num_classes=2, device="cpu", pretrained=False, model_name="densenet121")
    for fold in (0, 1):
        torch.save(model.state_dict(), weights_dir / f"DenseNet-121_fold{fold}.pth")

    images_dir = tmp_path / "images"
    images_dir.mkdir()
    meta_rows = []
    oof_rows = []
    for idx in range(6):
        img_id = f"ISIC_TEST_{idx:03d}"
        Image.fromarray(np.full((48, 48, 3), 120 + idx * 10, dtype=np.uint8)).save(images_dir / f"{img_id}.jpg")
        fold = idx % 2
        if idx < 2:
            y_true, pred, p0, p1 = 0, 0, 0.92, 0.08
        elif idx < 4:
            y_true, pred, p0, p1 = 1, 1, 0.15, 0.85
        else:
            # 2 przypadki FN_MEL
            y_true, pred, p0, p1 = 1, 0, 0.91, 0.09
        meta_rows.append(
            {
                "isic_id": img_id,
                "fold": fold,
                "split": "train_val",
                "target": y_true,
                "age_approx": 55.0 + idx,
                "sex": "female" if idx % 2 == 0 else "male",
                "clin_size_long_diam_mm": 4.5,
                "anatom_site_general": "posterior torso",
            }
        )
        oof_rows.append(
            {
                "image_id": img_id,
                "fold": fold,
                "y_true": y_true,
                "pred_class": pred,
                "prob_Benign_unspecified": p0,
                "prob_Malignant_melanocytic_proliferations_Melanoma": p1,
            }
        )

    meta_path = tmp_path / "splits_metadata.csv"
    pd.DataFrame(meta_rows).to_csv(meta_path, index=False)
    (tmp_path / "class_weights.json").write_text(
        json.dumps({"class_to_idx": {name: i for i, name in enumerate(class_names)}}),
        encoding="utf-8",
    )
    oof_path = tmp_path / "oof_all.parquet"
    pd.DataFrame(oof_rows).to_parquet(oof_path, index=False)

    out_dir = tmp_path / "xai"
    report_path = tmp_path / "reports" / "error_analysis.md"
    correct_grid, error_grid = run_analysis(
        weights_path=None,
        weights_dir=weights_dir,
        metadata_path=meta_path,
        oof_path=oof_path,
        images_dir=images_dir,
        output_dir=out_dir,
        report_path=report_path,
        architecture="densenet121",
        img_size=64,
        device=torch.device("cpu"),
        errors_limit=2,
    )

    assert correct_grid.is_file() and correct_grid.stat().st_size > 0
    assert error_grid.is_file() and error_grid.stat().st_size > 0
    assert report_path.is_file()
    report_text = report_path.read_text(encoding="utf-8")
    assert "strict Out-Of-Fold per-fold (2 modeli foldowych" in report_text
    assert "ISIC_TEST_004" in report_text
    assert "ISIC_TEST_005" in report_text
