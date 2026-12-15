import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from src.models.pad_ufes_eval import (
    compute_pad_ufes_metrics,
    index_pad_ufes_images,
    load_pad_ufes_metadata,
    map_pad_to_isic2024_indices,
    run_pad_ufes_evaluation,
)


ISIC2024_7_CLASSES = [
    "Benign (unspecified)",
    "Benign epidermal proliferations",
    "Benign melanocytic proliferations",
    "Indeterminate melanocytic proliferations",
    "Malignant adnexal epithelial proliferations - Follicular",
    "Malignant epidermal proliferations",
    "Malignant melanocytic proliferations (Melanoma)",
]


def test_map_pad_to_isic2024_indices_maps_all_five_shared_classes():
    mapping = map_pad_to_isic2024_indices(ISIC2024_7_CLASSES)
    assert mapping == {"SEK": 1, "NEV": 2, "BCC": 4, "SCC": 5, "MEL": 6}


def test_index_and_load_pad_ufes_metadata_handles_nested_dirs(tmp_path: Path):
    img_dir = tmp_path / "imgs_part_1" / "imgs_part_1"
    img_dir.mkdir(parents=True)
    for name in ("PAT_1.png", "PAT_2.png"):
        Image.fromarray(np.full((32, 32, 3), 150, dtype=np.uint8)).save(img_dir / name)

    pd.DataFrame(
        [
            {"img_id": "PAT_1.png", "diagnostic": "MEL", "biopsed": True},
            {"img_id": "PAT_2.png", "diagnostic": "NEV", "biopsed": False},
        ]
    ).to_csv(tmp_path / "metadata.csv", index=False)

    idx = index_pad_ufes_images(tmp_path)
    assert "PAT_1.png" in idx and "PAT_2.png" in idx

    df = load_pad_ufes_metadata(tmp_path)
    assert df["is_malignant"].tolist() == [1, 0]
    assert df["is_melanoma"].tolist() == [1, 0]


def test_compute_pad_ufes_metrics_perfect_separation():
    rows = [
        {"diagnostic": "NEV", "is_malignant": 0, "is_melanoma": 0, "biopsed": False},
        {"diagnostic": "SEK", "is_malignant": 0, "is_melanoma": 0, "biopsed": False},
        {"diagnostic": "ACK", "is_malignant": 0, "is_melanoma": 0, "biopsed": True},
        {"diagnostic": "BCC", "is_malignant": 1, "is_melanoma": 0, "biopsed": True},
        {"diagnostic": "SCC", "is_malignant": 1, "is_melanoma": 0, "biopsed": True},
        {"diagnostic": "MEL", "is_malignant": 1, "is_melanoma": 1, "biopsed": True},
    ] * 4
    df = pd.DataFrame(rows)
    probs = np.full((len(df), 7), 0.02, dtype=np.float64)
    target_col = {"NEV": 2, "SEK": 1, "ACK": 0, "BCC": 4, "SCC": 5, "MEL": 6}
    for i, diag in enumerate(df["diagnostic"]):
        probs[i, target_col[diag]] = 0.88

    metrics = compute_pad_ufes_metrics(df, probs, ISIC2024_7_CLASSES)
    assert metrics["malignant_roc_auc"] == pytest.approx(1.0, abs=1e-5)
    assert metrics["malignant_pauc_80_tpr"] == pytest.approx(0.20, abs=1e-4)
    assert metrics["mel_roc_auc"] == pytest.approx(1.0, abs=1e-5)
    assert metrics["shared5"] is not None
    assert metrics["shared5"]["n_samples"] == 20.0
    assert metrics["shared5"]["mcc"] == pytest.approx(1.0, abs=1e-4)


def test_run_pad_ufes_evaluation_end_to_end(tmp_path: Path):
    from src.models.densenet import get_model

    pad_dir = tmp_path / "pad"
    img_dir = pad_dir / "imgs_part_1" / "imgs_part_1"
    img_dir.mkdir(parents=True)

    meta_rows = []
    diags = ["NEV", "SEK", "ACK", "BCC", "SCC", "MEL"] * 2
    for i, diag in enumerate(diags):
        fname = f"IMG_{i:02d}.png"
        Image.fromarray(np.full((48, 48, 3), 100 + i * 5, dtype=np.uint8)).save(img_dir / fname)
        meta_rows.append({"img_id": fname, "diagnostic": diag, "biopsed": diag in {"BCC", "SCC", "MEL", "ACK"}})
    pd.DataFrame(meta_rows).to_csv(pad_dir / "metadata.csv", index=False)

    models_dir = tmp_path / "models"
    models_dir.mkdir()
    model = get_model(num_classes=7, device="cpu", pretrained=False, model_name="densenet121")
    for fold in (0, 1):
        torch.save(model.state_dict(), models_dir / f"DenseNet-121_fold{fold}.pth")

    proc_dir = tmp_path / "processed"
    proc_dir.mkdir()
    (proc_dir / "class_weights.json").write_text(
        json.dumps({"class_to_idx": {name: i for i, name in enumerate(ISIC2024_7_CLASSES)}}),
        encoding="utf-8",
    )
    isic_meta = proc_dir / "splits_metadata.csv"
    pd.DataFrame([{"isic_id": "ISIC_1", "target": 0}]).to_csv(isic_meta, index=False)

    out_report = tmp_path / "reports" / "pad_ufes_20_domain_shift.md"
    out_fig = tmp_path / "figures" / "pad_ufes_20_domain_shift.png"
    out_csv = tmp_path / "reports" / "pad_ufes_20_metrics.csv"

    artifacts = run_pad_ufes_evaluation(
        pad_dir=pad_dir,
        metadata_path=isic_meta,
        densenet_dir=models_dir,
        efficientnet_dir=None,
        densenet_oof_path=None,
        efficientnet_oof_path=None,
        output_report=out_report,
        output_figure=out_fig,
        output_csv=out_csv,
        img_size=64,
        batch_size=4,
        num_workers=0,
        device=torch.device("cpu"),
    )

    assert artifacts["report"].is_file()
    assert artifacts["csv"].is_file()
    assert artifacts["figure"].is_file() and artifacts["figure"].stat().st_size > 0
    text = out_report.read_text(encoding="utf-8")
    assert "Covariate / Domain Shift" in text
    assert "DenseNet-121" in text
    assert "Ograniczenia Modelu" in text
