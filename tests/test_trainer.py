import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np
import pandas as pd

from src.data.dataset import ISICDataset, get_val_transforms
from src.models.densenet import get_model, NUM_CLASSES
from src.models.trainer import Trainer, get_loss


def test_get_loss_weights_and_label_smoothing():
    # Przygotowanie ramki danych z niezbalansowanymi klasami
    targets = [0, 0, 0, 0, 1, 1, 2]
    df = pd.DataFrame({'target': targets})
    device = torch.device('cpu')

    # Test dla 3 klas
    criterion = get_loss(df, device, num_classes=3)
    assert isinstance(criterion, nn.CrossEntropyLoss)
    assert criterion.label_smoothing == 0.1

    # Sprawdzenie obliczeń wag: w = 1 / sqrt(count), normalizowane przez średnią
    counts = np.array([4, 2, 1])
    raw_weights = 1.0 / np.sqrt(counts)
    expected_weights = raw_weights / np.mean(raw_weights)

    actual_weights = criterion.weight.cpu().numpy()
    assert np.allclose(actual_weights, expected_weights, atol=1e-5)


def test_trainer_setup_stages():
    model = get_model(num_classes=NUM_CLASSES, weights=None)
    dummy_loader = DataLoader([1], batch_size=1)
    criterion = nn.CrossEntropyLoss()

    trainer = Trainer(
        model=model,
        train_loader=dummy_loader,
        val_loader=dummy_loader,
        criterion=criterion,
        device="cpu"
    )

    # Etap 1: Trening klasyfikatora
    opt1, sched1, epochs1, pat1 = trainer.setup_stage('trening klasyfikatora')
    assert sched1 is None
    for param in model.features.parameters():
        assert not param.requires_grad
    for param in model.classifier.parameters():
        assert param.requires_grad

    # Etap 2: Dostrajanie modelu
    opt2, sched2, epochs2, pat2 = trainer.setup_stage('dostrajanie modelu')
    assert sched2 is not None
    assert any(p.requires_grad for p in model.features.denseblock4.parameters())
    assert any(p.requires_grad for p in model.features.denseblock3.parameters())


def test_trainer_train_and_evaluate_step(mock_dataset_dir, tmp_path):
    img_dir, df = mock_dataset_dir
    transform = get_val_transforms(img_size=100)

    dataset = ISICDataset(dataframe=df, root_dir=str(img_dir), transform=transform)
    loader = DataLoader(dataset, batch_size=4, shuffle=False)

    model = get_model(num_classes=NUM_CLASSES, weights=None)
    criterion = nn.CrossEntropyLoss()

    trainer = Trainer(
        model=model,
        train_loader=loader,
        val_loader=loader,
        criterion=criterion,
        device="cpu",
        num_classes=NUM_CLASSES,
        save_dir=str(tmp_path),
        warmup_epochs=1,
        finetune_epochs=1,
        use_amp=False
    )

    opt, _, _, _ = trainer.setup_stage('trening klasyfikatora')
    loss = trainer.train_one_epoch(opt)
    assert isinstance(loss, float)
    assert loss > 0.0

    val_metrics = trainer.evaluate()
    assert 'strata' in val_metrics
    assert 'mcc' in val_metrics
    assert 'dokładność' in val_metrics


def test_cli_train_dry_run(mock_dataset_dir, tmp_path):
    """
    Weryfikuje uruchomienie skryptu train.py z poziomu interpretera CLI w trybie dry-run.
    """
    import subprocess
    import sys

    img_dir, df = mock_dataset_dir
    csv_path = tmp_path / "metadata.csv"
    df.to_csv(csv_path, index=False)

    out_dir = tmp_path / "results"

    cmd = [
        sys.executable,
        "train.py",
        "--metadata-path", str(csv_path),
        "--images-dir", str(img_dir),
        "--output-dir", str(out_dir),
        "--fold", "0",
        "--batch-size", "2",
        "--num-workers", "0",
        "--dry-run",
        "--no-pretrained",
        "--device", "cpu"
    ]

    result = subprocess.run(cmd, capture_output=True, text=True)
    assert result.returncode == 0, f"Błąd wykonania CLI train.py: {result.stderr}"

    # Weryfikacja czy powstały pliki wynikowe
    history_file = out_dir / "DenseNet-121_wyniki_treningu_fold_0.json"
    preds_file = out_dir / "DenseNet-121_predykcje_fold_0.json"
    model_file = out_dir / "densenet121.pth"
    csv_log_file = out_dir / "metrics_history_fold_0.csv"
    oof_file = out_dir / "oof_densenet121_fold_0.parquet"
    assert history_file.exists()
    assert preds_file.exists()
    assert model_file.exists()
    assert csv_log_file.exists()
    assert oof_file.exists()


def test_get_loss_loads_fold_weights_from_json(tmp_path):
    """
    Weryfikuje ładowanie fold-specyficznych wag klas z `class_weights.json`
    do `CrossEntropyLoss(weight=...)` (zarówno surowych, jak i łagodzonych `json_sqrt`).
    """
    import json
    from src.models.trainer import load_class_weights_from_json

    weights_json = tmp_path / "class_weights.json"
    payload = {
        "strategy": "balanced",
        "class_to_idx": {"Benign": 0, "Indeterminate": 1, "Malignant": 2},
        "weights_by_class": {"Benign": 0.4, "Indeterminate": 100.0, "Malignant": 25.0},
        "weights_by_index": {"0": 0.4, "1": 100.0, "2": 25.0},
        "weights_per_fold": {
            "fold_0": {"Benign": 0.5, "Indeterminate": 64.0, "Malignant": 16.0},
        },
    }
    weights_json.write_text(json.dumps(payload), encoding="utf-8")

    w_tensor, names = load_class_weights_from_json(weights_json, fold_idx=0)
    assert names == ["Benign", "Indeterminate", "Malignant"]
    assert np.allclose(w_tensor.numpy(), [0.5, 64.0, 16.0], atol=1e-5)

    train_df = pd.DataFrame({"target": [0, 0, 1, 2]})
    criterion = get_loss(
        train_df=train_df,
        device="cpu",
        num_classes=3,
        class_weights_path=weights_json,
        fold_idx=0,
        weight_strategy="json",
    )
    assert isinstance(criterion, nn.CrossEntropyLoss)
    assert np.allclose(criterion.weight.cpu().numpy(), [0.5, 64.0, 16.0], atol=1e-5)

    criterion_sqrt = get_loss(
        train_df=train_df,
        device="cpu",
        num_classes=3,
        class_weights_path=weights_json,
        fold_idx=0,
        weight_strategy="json_sqrt",
    )
    expected_sqrt = np.sqrt([0.5, 64.0, 16.0])
    expected_sqrt = expected_sqrt / np.mean(expected_sqrt)
    assert np.allclose(criterion_sqrt.weight.cpu().numpy(), expected_sqrt, atol=1e-5)


def test_cli_train_isic2024_schema_and_oof_parquet_dod(tmp_path):
    """
    Weryfikuje pełny przepływ treningowy na schemacie ISIC 2024 (3 klasy, splits_metadata.csv,
    class_weights.json, 3-krotkowy ISICDataset, CSVLogger, densenet121.pth, OOF .parquet z 1024 cechami).
    """
    import csv
    import json
    import subprocess
    import sys
    from PIL import Image

    img_dir = tmp_path / "images"
    img_dir.mkdir()

    rng = np.random.default_rng(42)
    class_names = ["Benign", "Indeterminate", "Malignant"]
    rows = []
    for i in range(18):
        isic_id = f"ISIC_2024_{i:06d}"
        arr = rng.integers(20, 230, size=(120, 150, 3), dtype=np.uint8)
        Image.fromarray(arr).save(img_dir / f"{isic_id}.jpg")
        cls_idx = i % 3
        group_id = i // 2  # 2 zdjęcia na tego samego pacjenta/zmianę -> zawsze w jednym foldzie
        is_test = group_id >= 6
        rows.append({
            "isic_id": isic_id,
            "patient_id": f"PAT_{group_id:03d}",
            "lesion_id": f"LES_{group_id:03d}",
            "iddx_1": class_names[cls_idx],
            "target": cls_idx,
            "age_approx": 55.0 if i % 4 != 0 else np.nan,
            "age_is_missing": 1 if i % 4 == 0 else 0,
            "sex": "male" if i % 2 == 0 else "female",
            "sex_is_missing": 0,
            "split": "test" if is_test else "train_val",
            "fold": -1 if is_test else (group_id % 3),
        })

    meta_path = tmp_path / "splits_metadata.csv"
    pd.DataFrame(rows).to_csv(meta_path, index=False)

    weights_path = tmp_path / "class_weights.json"
    weights_payload = {
        "strategy": "balanced",
        "class_to_idx": {"Benign": 0, "Indeterminate": 1, "Malignant": 2},
        "weights_by_class": {"Benign": 1.0, "Indeterminate": 2.0, "Malignant": 3.0},
        "weights_by_index": {"0": 1.0, "1": 2.0, "2": 3.0},
        "weights_per_fold": {
            "fold_0": {"Benign": 1.0, "Indeterminate": 2.0, "Malignant": 3.0},
        },
    }
    weights_path.write_text(json.dumps(weights_payload), encoding="utf-8")

    out_dir = tmp_path / "models_out"
    cmd = [
        sys.executable,
        "train.py",
        "--metadata-path", str(meta_path),
        "--class-weights-path", str(weights_path),
        "--images-dir", str(img_dir),
        "--output-dir", str(out_dir),
        "--fold", "0",
        "--img-size", "128",
        "--batch-size", "4",
        "--num-workers", "0",
        "--dry-run",
        "--no-pretrained",
        "--device", "cpu",
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    assert result.returncode == 0, f"Błąd CLI train.py (ISIC 2024): {result.stderr}\n{result.stdout}"

    # 1. Plik modelu densenet121.pth (DoD)
    model_file = out_dir / "densenet121.pth"
    assert model_file.exists() and model_file.stat().st_size > 0

    # 2. CSVLogger z metrykami dla 2 epok (1 warmup + 1 finetune)
    csv_log = out_dir / "metrics_history_fold_0.csv"
    assert csv_log.exists()
    with open(csv_log, mode="r", encoding="utf-8") as f:
        csv_rows = list(csv.DictReader(f))
    assert len(csv_rows) == 2
    assert "train_loss" in csv_rows[0]
    assert "mcc" in csv_rows[0]
    assert "pr_auc_macro" in csv_rows[0]

    # 3. Macierz pomyłek PNG
    assert (out_dir / "confusion_matrix_fold_0.png").exists()

    # 4. Plik OOF .parquet z image_id, prawdopodobieństwami i 1024 cechami
    oof_path = out_dir / "oof_densenet121_fold_0.parquet"
    assert oof_path.exists()
    oof_df = pd.read_parquet(oof_path)
    assert len(oof_df) == 4  # 12 próbek train_val (6 pacjentów x 2) -> 4 próbki w foldzie 0
    assert "image_id" in oof_df.columns
    assert "fold" in oof_df.columns
    assert "y_true" in oof_df.columns
    assert "pred_class" in oof_df.columns
    prob_cols = ["prob_Benign", "prob_Indeterminate", "prob_Malignant"]
    assert all(c in oof_df.columns for c in prob_cols)
    assert np.allclose(oof_df[prob_cols].sum(axis=1).to_numpy(), 1.0, atol=1e-4)
    feat_cols = [f"feat_{i}" for i in range(1024)]
    assert all(c in oof_df.columns for c in feat_cols)
    assert not oof_df[feat_cols].isna().any().any()


def test_generate_mock_oof_parquet_cli(tmp_path):
    """
    Weryfikuje generowanie gotowego mock pliku OOF `.parquet` przez CLI `src.models.extract_features --mock`.
    """
    import subprocess
    import sys

    out_file = tmp_path / "oof_densenet121_mock.parquet"
    cmd = [
        sys.executable,
        "-m", "src.models.extract_features",
        "--mock",
        "--mock-samples", "30",
        "--class-names", "Benign", "Indeterminate", "Malignant",
        "--output-path", str(out_file),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    assert result.returncode == 0, f"Błąd CLI extract_features --mock: {result.stderr}"

    df = pd.read_parquet(out_file)
    assert len(df) == 30
    assert "image_id" in df.columns
    prob_cols = ["prob_Benign", "prob_Indeterminate", "prob_Malignant"]
    assert np.allclose(df[prob_cols].sum(axis=1).to_numpy(), 1.0, atol=1e-4)
    assert len([c for c in df.columns if c.startswith("feat_")]) == 1024


def test_balanced_epoch_sampler_and_effective_weights():
    """
    Weryfikuje, że BalancedEpochSampler:
    - zachowuje 100% próbek wszystkich klas mniejszościowych w każdej epoce,
    - losuje inny podzbiór klasy dominującej w kolejnych epokach bez zwracania,
    - zwraca spójne efektywne liczności klas dla get_loss (bez podwójnego ważenia).
    """
    from src.models.trainer import BalancedEpochSampler

    targets = [0] * 1000 + [1] * 10 + [2] * 5
    sampler = BalancedEpochSampler(targets, max_majority_ratio=10.0, minority_repeat=2, seed=42)

    assert sampler.is_active is True
    assert sampler.majority_class == 0
    assert sampler.n_minority == 15
    assert sampler.n_minority_epoch == 30
    assert sampler.n_majority_epoch == 300
    assert len(sampler) == 330

    epoch1 = list(sampler)
    epoch2 = list(sampler)
    assert len(epoch1) == 330
    assert len(epoch2) == 330

    maj_ep1 = {idx for idx in epoch1 if targets[idx] == 0}
    maj_ep2 = {idx for idx in epoch2 if targets[idx] == 0}
    assert len(maj_ep1) == 300
    assert maj_ep1 != maj_ep2  # świeża losowa podpróbka klasy dominującej w każdej epoce

    # Wszystkie próbki mniejszościowe obecne w obu epokach (powtórzone 2x)
    min_ep1 = [idx for idx in epoch1 if targets[idx] != 0]
    assert len(min_ep1) == 30
    assert set(min_ep1) == set(range(1000, 1015))

    eff_counts = sampler.effective_class_counts(num_classes=3)
    assert np.allclose(eff_counts, [300.0, 20.0, 10.0])

    criterion = get_loss(
        train_df=pd.DataFrame({"target": targets}),
        device="cpu",
        num_classes=3,
        weight_strategy="auto",
        label_smoothing=0.0,
        effective_class_counts=eff_counts,
    )
    expected_w = 1.0 / np.sqrt(eff_counts)
    expected_w = expected_w / np.mean(expected_w)
    assert np.allclose(criterion.weight.cpu().numpy(), expected_w, atol=1e-5)
    assert criterion.label_smoothing == 0.0


def test_select_stratified_val_indices_and_full_oof_loader(tmp_path):
    """
    Weryfikuje, że szybka walidacja pośrednia (--val-max-majority) zachowuje 100% klas rzadkich,
    a Trainer używa osobnego oof_loader do wygenerowania 100% predykcji OOF po treningu.
    """
    import train as train_module
    from torch.utils.data import TensorDataset

    # 1. Sprawdzenie domyślnych flag akceleracji i jakości w train.py
    args = train_module.parse_args([])
    assert args.img_size == 160
    assert args.val_max_majority == 10000
    assert args.normalize_illumination is False

    # 2. Sprawdzenie _select_stratified_val_indices: 100% klas mniejszościowych + limit większości
    targets = np.array([0] * 500 + [1] * 12 + [2] * 8)
    selected = train_module._select_stratified_val_indices(targets, val_max_majority=50, seed=42)
    assert selected is not None
    assert len(selected) == 70
    assert set(range(500, 520)).issubset(set(selected))
    assert int(np.sum(targets[selected] == 0)) == 50

    # 3. Trainer waliduje na mniejszym val_loader (4 próbki), ale eksportuje 100% OOF z oof_loader (10 próbek)
    class TinyNet(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.features = torch.nn.Conv2d(3, 8, kernel_size=3, padding=1)
            self.classifier = torch.nn.Linear(8, 2)

        def forward(self, x):
            f = torch.nn.functional.adaptive_avg_pool2d(self.features(x), (1, 1)).flatten(1)
            return self.classifier(f)

    X_tr = torch.randn(6, 3, 8, 8)
    y_tr = torch.tensor([0, 1, 0, 1, 0, 1])
    X_val = torch.randn(4, 3, 8, 8)
    y_val = torch.tensor([0, 1, 0, 1])
    X_oof = torch.randn(10, 3, 8, 8)
    y_oof = torch.tensor([0, 1, 0, 1, 0, 1, 0, 1, 0, 1])

    tr_loader = DataLoader(TensorDataset(X_tr, y_tr), batch_size=2)
    val_loader = DataLoader(TensorDataset(X_val, y_val), batch_size=2)
    oof_loader = DataLoader(TensorDataset(X_oof, y_oof), batch_size=2)

    trainer = Trainer(
        model=TinyNet(),
        train_loader=tr_loader,
        val_loader=val_loader,
        oof_loader=oof_loader,
        criterion=torch.nn.CrossEntropyLoss(),
        device="cpu",
        num_classes=2,
        class_names=["Benign", "Malignant"],
        save_dir=str(tmp_path),
        model_name="TinyNet",
        fold_idx=0,
        warmup_epochs=1,
        finetune_epochs=0,
    )
    _, preds_out = trainer.train()
    assert len(preds_out["y_true"]) == 10
    assert len(preds_out["y_prob"]) == 10


