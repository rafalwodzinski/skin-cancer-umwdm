import copy
import json

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.models.densenet import extract_embeddings_and_logits, get_embedding_dim, get_model
from src.models.efficientnet_b4 import build_architecture_comparison, parse_args as parse_effnet_args
from src.models.extract_features import (
    build_oof_dataframe,
    combine_oof_parquet_folds,
    parse_args as parse_extract_args,
)
from src.models.trainer import Trainer


def test_efficientnet_b4_forward_and_finetuning_stages():
    model = get_model(
        num_classes=3,
        pretrained=False,
        model_name="efficientnet_b4",
    )
    model.eval()
    assert get_embedding_dim(model) == model.num_features
    # Brak podwójnego dropoutu na głowicy EfficientNet-B4 (drop_rate=0 w timm, Dropout(0.5) w classifier)
    assert model.drop_rate == 0.0

    with torch.no_grad():
        embeddings, logits = extract_embeddings_and_logits(model, torch.randn(1, 3, 64, 64))
    assert embeddings.shape == (1, model.num_features)
    assert logits.shape == (1, 3)

    loader = DataLoader(TensorDataset(torch.zeros(1, 3, 64, 64), torch.zeros(1, dtype=torch.long)))
    trainer = Trainer(
        model=model,
        train_loader=loader,
        val_loader=loader,
        criterion=nn.CrossEntropyLoss(),
        device="cpu",
    )
    trainer.setup_stage("trening klasyfikatora")
    assert all(not parameter.requires_grad for parameter in model.blocks.parameters())
    assert all(parameter.requires_grad for parameter in model.classifier.parameters())

    trainer.setup_stage("dostrajanie modelu")
    assert any(parameter.requires_grad for parameter in model.blocks[-1].parameters())
    assert any(parameter.requires_grad for parameter in model.conv_head.parameters())


def test_gradient_accumulation_matches_large_batch_with_partial_window():
    torch.manual_seed(7)
    inputs = torch.randn(6, 2)
    labels = torch.tensor([0, 1, 2, 1, 0, 2])
    model_large = nn.Linear(2, 3)
    model_accumulated = copy.deepcopy(model_large)
    criterion = nn.CrossEntropyLoss()

    large_loader = DataLoader(TensorDataset(inputs, labels), batch_size=6, shuffle=False)
    micro_loader = DataLoader(TensorDataset(inputs, labels), batch_size=2, shuffle=False)
    large_trainer = Trainer(
        model_large, large_loader, large_loader, criterion, device="cpu", use_amp=False
    )
    accumulated_trainer = Trainer(
        model_accumulated,
        micro_loader,
        micro_loader,
        criterion,
        device="cpu",
        use_amp=False,
        gradient_accumulation_steps=4,
    )

    large_loss = large_trainer.train_one_epoch(torch.optim.SGD(model_large.parameters(), lr=0.1))
    accumulated_loss = accumulated_trainer.train_one_epoch(
        torch.optim.SGD(model_accumulated.parameters(), lr=0.1)
    )
    assert accumulated_loss == pytest.approx(large_loss)
    for expected, actual in zip(model_large.parameters(), model_accumulated.parameters()):
        assert torch.allclose(actual, expected, atol=1e-7)


def test_oof_embedding_dimension_is_architecture_independent(tmp_path):
    class_names = ["Benign", "MEL"]
    first = build_oof_dataframe(
        image_ids=["one"],
        y_true=[0],
        y_prob=np.array([[0.8, 0.2]], dtype=np.float32),
        embeddings=np.ones((1, 5), dtype=np.float32),
        class_names=class_names,
        fold_idx=0,
    )
    second = build_oof_dataframe(
        image_ids=["two"],
        y_true=[1],
        y_prob=np.array([[0.1, 0.9]], dtype=np.float32),
        embeddings=np.ones((1, 5), dtype=np.float32) * 2,
        class_names=class_names,
        fold_idx=1,
    )
    first_path = tmp_path / "fold_0.parquet"
    second_path = tmp_path / "fold_1.parquet"
    first.to_parquet(first_path, index=False)
    second.to_parquet(second_path, index=False)

    combined_path = combine_oof_parquet_folds(
        [first_path, second_path],
        tmp_path / "combined.parquet",
    )
    combined = pd.read_parquet(combined_path)
    assert len([column for column in combined if column.startswith("feat_")]) == 5
    assert combined["image_id"].tolist() == ["one", "two"]

    with pytest.raises(ValueError, match="więcej niż jednym pliku OOF"):
        combine_oof_parquet_folds([first_path, first_path], tmp_path / "duplicate.parquet")


def test_architecture_comparison_writes_csv_and_markdown(tmp_path):
    class_names = ["Benign", "MEL", "BCC"]
    y_true = [0, 1, 2, 0, 1, 2]
    y_prob = [
        [0.8, 0.1, 0.1],
        [0.1, 0.8, 0.1],
        [0.1, 0.1, 0.8],
        [0.7, 0.2, 0.1],
        [0.2, 0.7, 0.1],
        [0.2, 0.1, 0.7],
    ]
    paths = {}
    for architecture in ("densenet", "efficientnet"):
        path = tmp_path / f"{architecture}.json"
        path.write_text(
            json.dumps(
                {
                    "class_names": class_names,
                    "y_true": y_true,
                    "y_pred": np.argmax(y_prob, axis=1).tolist(),
                    "y_prob": y_prob,
                }
            ),
            encoding="utf-8",
        )
        paths[architecture] = path

    csv_path, markdown_path = build_architecture_comparison(
        {0: paths["densenet"]},
        {0: paths["efficientnet"]},
        tmp_path / "reports",
    )
    comparison = pd.read_csv(csv_path)
    assert comparison["architecture"].tolist() == [
        "DenseNet-121",
        "EfficientNet-B4",
        "DenseNet-121",
        "DenseNet-121",
        "EfficientNet-B4",
        "EfficientNet-B4",
    ]
    assert {"mcc", "roc_auc_ovr", "sensitivity_MEL"}.issubset(comparison.columns)
    assert "Porównanie DenseNet-121 i EfficientNet-B4" in markdown_path.read_text(encoding="utf-8")


def test_efficientnet_and_extract_features_cli_flags():
    eff_args = parse_effnet_args([])
    assert eff_args.max_majority_ratio == 15.0
    assert eff_args.minority_repeat == 2
    assert eff_args.img_size == 160
    assert eff_args.val_max_majority == 10000
    assert eff_args.normalize_illumination is False
    assert eff_args.batch_size is None
    assert eff_args.gradient_accumulation_steps is None
    assert eff_args.warmup_epochs == 3
    assert eff_args.finetune_epochs == 12
    assert eff_args.warmup_patience == 2
    assert eff_args.finetune_patience == 4

    ext_args = parse_extract_args(["--architecture", "efficientnet_b4", "--fold", "2"])
    assert ext_args.architecture == "efficientnet_b4"
    assert ext_args.fold == 2
