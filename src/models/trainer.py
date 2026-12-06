import json
import os
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.models.densenet import extract_embeddings_and_logits
from src.utils.logger import CSVLogger
from src.utils.metrics import calculate_metrics, compute_medical_metrics

NUM_CLASSES = 8
WARMUP_EPOCHS = 10
WARMUP_LR = 1e-3
WARMUP_PATIENCE = 5

FINETUNE_EPOCHS = 60
FINETUNE_LR = 3e-5
FINETUNE_PATIENCE = 12

WEIGHT_DECAY = 1e-2


def load_class_weights_from_json(
    weights_path: Union[str, Path],
    fold_idx: Optional[int] = None,
    num_classes: Optional[int] = None,
    dampen_sqrt: bool = False,
) -> Tuple[torch.Tensor, Optional[List[str]]]:
    """
    Wczytuje wagi klas z pliku JSON wygenerowanego przez `src/data/prepare_splits.py`
    (`class_weights.json`) z priorytetem dla wag konkretnego foldu (`weights_per_fold`,
    co gwarantuje brak przecieku między foldami).

    Args:
        weights_path (str lub Path): Ścieżka do pliku `class_weights.json`.
        fold_idx (int, optional): Indeks foldu CV (jeśli obecny w `weights_per_fold`).
        num_classes (int, optional): Oczekiwana liczba klas (domyślnie wywnioskowana z pliku).
        dampen_sqrt (bool): Jeśli True, stosuje łagodzenie pierwiastkowe (`sqrt(w) / mean`)
            stabilizujące gradienty przy skrajnej nierównowadze klas (np. ISIC 2024).

    Returns:
        tuple: `(weights_tensor, ordered_class_names)`
    """
    path = Path(weights_path)
    if not path.is_file():
        raise FileNotFoundError(f"Nie znaleziono pliku wag klas: {path}")

    with open(path, mode="r", encoding="utf-8") as f:
        payload = json.load(f)

    class_to_idx: Optional[Dict[str, int]] = payload.get("class_to_idx")
    ordered_class_names: Optional[List[str]] = None

    if class_to_idx:
        sorted_items = sorted(class_to_idx.items(), key=lambda kv: int(kv[1]))
        ordered_class_names = [str(name) for name, _ in sorted_items]
        inferred_classes = len(ordered_class_names)
    elif "weights_by_index" in payload:
        inferred_classes = len(payload["weights_by_index"])
    elif "weights_by_class" in payload:
        inferred_classes = len(payload["weights_by_class"])
    else:
        raise ValueError(
            f"Plik wag '{path}' nie zawiera klucza 'weights_per_fold', 'weights_by_index' ani 'weights_by_class'."
        )

    effective_num_classes = num_classes if num_classes is not None else inferred_classes
    weights = np.ones(effective_num_classes, dtype=np.float64)

    fold_key = f"fold_{fold_idx}" if fold_idx is not None else None
    weights_per_fold = payload.get("weights_per_fold")

    if (
        fold_key is not None
        and isinstance(weights_per_fold, dict)
        and fold_key in weights_per_fold
        and class_to_idx
    ):
        fold_map = weights_per_fold[fold_key]
        for cls_name, idx in class_to_idx.items():
            idx_int = int(idx)
            if 0 <= idx_int < effective_num_classes and str(cls_name) in fold_map:
                weights[idx_int] = float(fold_map[str(cls_name)])
    elif "weights_by_index" in payload and payload["weights_by_index"]:
        for idx_str, val in payload["weights_by_index"].items():
            idx_int = int(idx_str)
            if 0 <= idx_int < effective_num_classes:
                weights[idx_int] = float(val)
    elif "weights_by_class" in payload and class_to_idx:
        for cls_name, idx in class_to_idx.items():
            idx_int = int(idx)
            if 0 <= idx_int < effective_num_classes and str(cls_name) in payload["weights_by_class"]:
                weights[idx_int] = float(payload["weights_by_class"][str(cls_name)])
    elif "weights_by_class" in payload:
        for idx_str, val in payload["weights_by_class"].items():
            idx_int = int(idx_str)
            if 0 <= idx_int < effective_num_classes:
                weights[idx_int] = float(val)

    if dampen_sqrt:
        weights = np.sqrt(np.maximum(weights, 1e-12))
        weights = weights / np.mean(weights)

    return torch.tensor(weights, dtype=torch.float32), ordered_class_names


def get_loss(
    train_df: pd.DataFrame,
    device: Union[torch.device, str],
    num_classes: int = NUM_CLASSES,
    class_weights_path: Optional[Union[str, Path]] = None,
    fold_idx: Optional[int] = None,
    weight_strategy: str = "auto",
    label_smoothing: float = 0.1,
) -> nn.CrossEntropyLoss:
    """
    Konfiguruje funkcję straty `nn.CrossEntropyLoss(weight=...)` z ważeniem klas.

    Obsługuje tryby:
    - `'auto'`: jeśli podano `class_weights_path`, wczytuje wagi z `class_weights.json`;
      w przeciwnym razie wylicza łagodne wagi `1 / sqrt(N_c)` znormalizowane do średniej `1.0`.
    - `'json'`: wczytuje dokładne wagi z `class_weights.json`.
    - `'json_sqrt'`: wczytuje wagi z `class_weights.json` i łagodzi je pierwiastkowo
      (`sqrt(w) / mean`) – zalecane przy skrajnej nierównowadze ISIC 2024.
    - `'sqrt'`: wylicza `1 / sqrt(N_c)` bezpośrednio z `train_df['target']`.
    - `'balanced'`: wylicza `N / (C * N_c)` bezpośrednio z `train_df['target']`.
    - `'none'`: brak ważenia klas (`weight=None`).

    Args:
        train_df (pd.DataFrame): Ramka danych zbioru treningowego (wymagana kolumna `'target'`).
        device (torch.device lub str): Urządzenie obliczeniowe (CPU/CUDA/MPS).
        num_classes (int): Liczba klas w modelu.
        class_weights_path (str lub Path, optional): Opcjonalna ścieżka do `class_weights.json`.
        fold_idx (int, optional): Indeks foldu do pobrania fold-specyficznych wag z JSON.
        weight_strategy (str): Strategia ważenia (`'auto'`, `'json'`, `'json_sqrt'`, `'sqrt'`, `'balanced'`, `'none'`).
        label_smoothing (float): Współczynnik wygładzania etykiet (domyślnie `0.1`).

    Returns:
        nn.CrossEntropyLoss: Skonfigurowana funkcja straty.
    """
    strategy = weight_strategy.strip().lower()
    if strategy == "none":
        return nn.CrossEntropyLoss(label_smoothing=label_smoothing)

    if strategy in {"json", "json_sqrt"} or (strategy == "auto" and class_weights_path is not None):
        if class_weights_path is None:
            raise ValueError(f"Strategia '{strategy}' wymaga podania `class_weights_path`.")
        weights_tensor, _ = load_class_weights_from_json(
            weights_path=class_weights_path,
            fold_idx=fold_idx,
            num_classes=num_classes,
            dampen_sqrt=(strategy == "json_sqrt"),
        )
        return nn.CrossEntropyLoss(
            weight=weights_tensor.to(device),
            label_smoothing=label_smoothing,
        )

    counts_series = train_df["target"].value_counts()
    class_counts = np.array([counts_series.get(c, 1) for c in range(num_classes)], dtype=float)

    if strategy == "balanced":
        total = float(class_counts.sum())
        weights = total / (num_classes * class_counts)
    elif strategy in {"auto", "sqrt"}:
        weights = 1.0 / np.sqrt(class_counts)
        weights = weights / np.mean(weights)
    else:
        raise ValueError(
            f"Nieznana strategia ważenia klas: '{weight_strategy}'. "
            "Dozwolone: 'auto', 'json', 'json_sqrt', 'sqrt', 'balanced', 'none'."
        )

    weights_tensor = torch.FloatTensor(weights).to(device)
    return nn.CrossEntropyLoss(weight=weights_tensor, label_smoothing=label_smoothing)


def _unpack_batch(batch: Any) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Wydobywa parę `(images, labels)` niezależnie od trybu pracy `ISICDataset`:
    - 2 elementy: `(images, labels)` (tryb klasyczny),
    - 3 elementy: `(images, clinical, labels)` (tryb multimodalny ISIC 2024),
    - 4 elementy: `(images, masks, clinical, labels)` (tryb multimodalny z maskami).
    """
    if not isinstance(batch, (tuple, list)) or len(batch) < 2:
        raise ValueError(f"Nieoczekiwany format batcha: {type(batch)}")
    return batch[0], batch[-1]


class Trainer:
    """
    Hermetyzuje pętlę treningową, walidacyjną, logowanie do `CSVLogger`,
    ochronę VRAM przez `autocast` oraz procedurę dwuetapowego uczenia transferowego
    dla klasyfikatora bazowego DenseNet-121.
    """

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        criterion: nn.Module,
        device: Optional[Union[torch.device, str]] = None,
        num_classes: int = NUM_CLASSES,
        class_names: Optional[Sequence[str]] = None,
        save_dir: Optional[str] = None,
        model_name: str = "DenseNet-121",
        fold_idx: int = 0,
        warmup_epochs: int = WARMUP_EPOCHS,
        warmup_lr: float = WARMUP_LR,
        warmup_patience: int = WARMUP_PATIENCE,
        finetune_epochs: int = FINETUNE_EPOCHS,
        finetune_lr: float = FINETUNE_LR,
        finetune_patience: int = FINETUNE_PATIENCE,
        weight_decay: float = WEIGHT_DECAY,
        use_amp: bool = True,
        csv_logger: Optional[CSVLogger] = None,
        canonical_checkpoint_name: Optional[str] = "densenet121.pth",
        max_batches: Optional[int] = None,
    ):
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        elif isinstance(device, str):
            self.device = torch.device(device)
        else:
            self.device = device

        self.model = model.to(self.device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.criterion = criterion
        self.num_classes = int(num_classes)
        self.class_names: List[str] = (
            [str(c) for c in class_names]
            if class_names is not None
            else [f"class_{i}" for i in range(self.num_classes)]
        )

        self.save_dir = save_dir
        self.model_name = model_name
        self.fold_idx = fold_idx

        self.warmup_epochs = warmup_epochs
        self.warmup_lr = warmup_lr
        self.warmup_patience = warmup_patience

        self.finetune_epochs = finetune_epochs
        self.finetune_lr = finetune_lr
        self.finetune_patience = finetune_patience

        self.weight_decay = weight_decay
        self.use_amp = bool(use_amp and self.device.type == "cuda")
        self.max_batches = max_batches

        if self.save_dir:
            os.makedirs(self.save_dir, exist_ok=True)
            self.checkpoint_path: Optional[str] = os.path.join(
                self.save_dir, f"{self.model_name}_fold{self.fold_idx}.pth"
            )
            self.canonical_checkpoint_path: Optional[str] = (
                os.path.join(self.save_dir, canonical_checkpoint_name)
                if canonical_checkpoint_name
                else None
            )
            self.csv_logger: Optional[CSVLogger] = (
                csv_logger
                if csv_logger is not None
                else CSVLogger(os.path.join(self.save_dir, f"metrics_history_fold_{self.fold_idx}.csv"))
            )
        else:
            self.checkpoint_path = None
            self.canonical_checkpoint_path = None
            self.csv_logger = csv_logger

        self.best_mcc_overall: float = -float("inf")
        self.best_state_dict: Optional[Dict[str, Any]] = None

    def setup_stage(self, stage: str) -> Tuple[optim.Optimizer, Optional[Any], int, int]:
        """
        Konfiguruje hiperparametry treningu oraz stan zamrożenia warstw dla danego etapu:
        1. `'trening klasyfikatora'`: zamraża `model.features`, trenuje `model.classifier`.
        2. `'dostrajanie modelu'`: odmraża `denseblock3`, `transition3`, `denseblock4`, `norm5`
           i uruchamia `ReduceLROnPlateau` monitorujący MCC.
        """
        if stage == "trening klasyfikatora":
            print("\nKonfiguracja etapu 1: Trening klasyfikatora")
            for param in self.model.features.parameters():
                param.requires_grad = False
            for param in self.model.classifier.parameters():
                param.requires_grad = True

            optimizer = optim.AdamW(
                self.model.classifier.parameters(),
                lr=self.warmup_lr,
                weight_decay=self.weight_decay,
            )
            scheduler = None
            return optimizer, scheduler, self.warmup_epochs, self.warmup_patience

        elif stage == "dostrajanie modelu":
            print("\nKonfiguracja etapu 2: Dostrajanie modelu")
            for block_name in ("denseblock4", "norm5", "transition3", "denseblock3"):
                block = getattr(self.model.features, block_name, None)
                if block is not None:
                    for param in block.parameters():
                        param.requires_grad = True

            optimizer = optim.AdamW(
                filter(lambda p: p.requires_grad, self.model.parameters()),
                lr=self.finetune_lr,
                weight_decay=self.weight_decay,
            )
            scheduler = ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=3)
            return optimizer, scheduler, self.finetune_epochs, self.finetune_patience

        else:
            raise ValueError(f"Nieznany etap uczenia: {stage}")

    def train_one_epoch(
        self,
        optimizer: optim.Optimizer,
        scaler: Optional[torch.amp.GradScaler] = None,
    ) -> float:
        """
        Realizuje jedną epokę treningową z obsługą automatycznej precyzji mieszanej
        (`torch.amp.autocast('cuda')` / `GradScaler`) dla ochrony pamięci VRAM na GPU.
        """
        self.model.train()
        running_loss = 0.0
        seen_samples = 0

        pbar = tqdm(self.train_loader, desc="  Trening", leave=False)

        for batch_idx, batch in enumerate(pbar):
            if self.max_batches is not None and batch_idx >= self.max_batches:
                break

            inputs, labels = _unpack_batch(batch)
            inputs = inputs.to(self.device, non_blocking=(self.device.type == "cuda"))
            labels = labels.to(self.device, non_blocking=(self.device.type == "cuda"))

            optimizer.zero_grad(set_to_none=True)

            if scaler is not None and self.use_amp:
                with torch.amp.autocast(device_type="cuda"):
                    outputs = self.model(inputs)
                    loss = self.criterion(outputs, labels)

                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                outputs = self.model(inputs)
                loss = self.criterion(outputs, labels)
                loss.backward()
                optimizer.step()

            batch_size = inputs.size(0)
            running_loss += loss.item() * batch_size
            seen_samples += batch_size
            pbar.set_postfix({"loss": f"{loss.item():.4f}"})

        denom = max(seen_samples, 1)
        return float(running_loss / denom)

    def evaluate(
        self,
        dataloader: Optional[DataLoader] = None,
    ) -> Dict[str, float]:
        """
        Przeprowadza ewaluację modelu na wskazanym `DataLoader` (domyślnie `val_loader`),
        zwracając zarówno metryki klasyczne (`strata`, `dokładność`, `mcc`, `czułość`,
        `precyzja`, `specyficzność`), jak i rozszerzone metryki medyczne (`compute_medical_metrics`:
        `f1_macro`, `roc_auc_ovr`, `pr_auc_macro`, `sensitivity_MEL`, itd.).
        """
        if dataloader is None:
            dataloader = self.val_loader

        self.model.eval()
        running_loss = 0.0
        seen_samples = 0
        all_preds: List[int] = []
        all_labels: List[int] = []
        all_probs: List[np.ndarray] = []

        with torch.no_grad():
            for batch_idx, batch in enumerate(dataloader):
                if self.max_batches is not None and batch_idx >= self.max_batches:
                    break

                inputs, labels = _unpack_batch(batch)
                inputs = inputs.to(self.device, non_blocking=(self.device.type == "cuda"))
                labels = labels.to(self.device, non_blocking=(self.device.type == "cuda"))

                if self.use_amp:
                    with torch.amp.autocast(device_type="cuda"):
                        outputs = self.model(inputs)
                        loss = self.criterion(outputs, labels)
                else:
                    outputs = self.model(inputs)
                    loss = self.criterion(outputs, labels)

                probs = torch.softmax(outputs.float(), dim=1)
                preds = torch.argmax(probs, dim=1)

                batch_size = inputs.size(0)
                running_loss += loss.item() * batch_size
                seen_samples += batch_size
                all_preds.extend(preds.cpu().numpy().tolist())
                all_labels.extend(labels.cpu().numpy().tolist())
                all_probs.append(probs.cpu().numpy())

        denom = max(seen_samples, 1)
        epoch_loss = running_loss / denom
        y_prob = (
            np.concatenate(all_probs, axis=0)
            if all_probs
            else np.zeros((0, self.num_classes), dtype=np.float32)
        )

        legacy_metrics = calculate_metrics(all_labels, all_preds, num_classes=self.num_classes)
        medical_metrics = compute_medical_metrics(
            y_true=all_labels,
            y_prob=y_prob,
            class_names=self.class_names,
        )

        return {
            "strata": float(epoch_loss),
            **legacy_metrics,
            **dict(medical_metrics),
        }

    def get_predictions(
        self,
        dataloader: Optional[DataLoader] = None,
    ) -> Tuple[List[int], List[int]]:
        """Generuje listy `(y_true, y_pred)` dla wskazanego DataLoadera."""
        y_true, y_pred, _, _ = self.get_oof_predictions(dataloader=dataloader)
        return y_true, y_pred

    def get_oof_predictions(
        self,
        dataloader: Optional[DataLoader] = None,
    ) -> Tuple[List[int], List[int], np.ndarray, np.ndarray]:
        """
        Generuje pełne predykcje Out-Of-Fold w jednym przebiegu:
        `(y_true, y_pred, y_prob [N, C], embeddings [N, 1024])`.
        """
        if dataloader is None:
            dataloader = self.val_loader

        self.model.eval()
        all_labels: List[int] = []
        all_preds: List[int] = []
        all_probs: List[np.ndarray] = []
        all_embeddings: List[np.ndarray] = []

        with torch.no_grad():
            for batch in dataloader:
                inputs, labels = _unpack_batch(batch)
                inputs = inputs.to(self.device, non_blocking=(self.device.type == "cuda"))

                if self.use_amp:
                    with torch.amp.autocast(device_type="cuda"):
                        embeddings, logits = extract_embeddings_and_logits(self.model, inputs)
                else:
                    embeddings, logits = extract_embeddings_and_logits(self.model, inputs)

                probs = torch.softmax(logits.float(), dim=1)
                preds = torch.argmax(probs, dim=1)

                all_labels.extend(labels.cpu().numpy().tolist())
                all_preds.extend(preds.cpu().numpy().tolist())
                all_probs.append(probs.cpu().numpy().astype(np.float32))
                all_embeddings.append(embeddings.float().cpu().numpy().astype(np.float32))

        probs_arr = (
            np.concatenate(all_probs, axis=0)
            if all_probs
            else np.zeros((0, self.num_classes), dtype=np.float32)
        )
        emb_arr = (
            np.concatenate(all_embeddings, axis=0)
            if all_embeddings
            else np.zeros((0, 1024), dtype=np.float32)
        )
        return all_labels, all_preds, probs_arr, emb_arr

    def _save_best_checkpoints(self) -> None:
        if self.checkpoint_path:
            torch.save(self.model.state_dict(), self.checkpoint_path)
            if self.canonical_checkpoint_path and self.canonical_checkpoint_path != self.checkpoint_path:
                shutil.copy2(self.checkpoint_path, self.canonical_checkpoint_path)

    def train(self) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """
        Przeprowadza pełny dwuetapowy proces uczenia z logowaniem każdej epoki przez `CSVLogger`,
        ochroną VRAM przez AMP oraz zapisem najlepszego checkpointu (`.pth`).
        """
        start_time = time.time()
        print(f"\n{'='*5} START TRENINGU DLA FOLDU {self.fold_idx} {'='*5}")

        scaler = torch.amp.GradScaler("cuda") if self.use_amp else None
        history: Dict[str, Any] = {"fold": self.fold_idx, "metryki": []}
        self.best_mcc_overall = -float("inf")
        global_epoch = 0

        stages = ["trening klasyfikatora", "dostrajanie modelu"]

        for stage_name in stages:
            optimizer, scheduler, n_epochs, patience_limit = self.setup_stage(stage_name)
            patience_cnt = 0
            best_mcc_stage = -float("inf")

            print(f"Etap - {stage_name}: Liczba epok={n_epochs}, Cierpliwość={patience_limit}")

            for epoch in range(n_epochs):
                global_epoch += 1
                t_loss = self.train_one_epoch(optimizer, scaler)
                metrics = self.evaluate(self.val_loader)
                current_lr = float(optimizer.param_groups[0]["lr"])

                print(
                    f"\tEpoka {epoch + 1}/{n_epochs} | "
                    f"Train Loss: {t_loss:.4f} | "
                    f"Val Loss: {metrics['strata']:.4f} | "
                    f"Val MCC: {metrics['mcc']:.4f} | "
                    f"Val F1-macro: {metrics['f1_macro']:.4f} | "
                    f"Val PR-AUC: {metrics['pr_auc_macro']:.4f} | "
                    f"Val ROC-AUC: {metrics['roc_auc_ovr']:.4f}"
                )

                record = {
                    "etap": stage_name,
                    "epoka_globalna": global_epoch,
                    "ostatnia_epoka": epoch + 1,
                    "strata_treningowa": t_loss,
                    "learning_rate": current_lr,
                    **metrics,
                }
                history["metryki"].append(record)

                if self.csv_logger is not None:
                    log_payload = {
                        "fold": self.fold_idx,
                        "stage": stage_name,
                        "stage_epoch": epoch + 1,
                        "learning_rate": current_lr,
                        "train_loss": t_loss,
                        "val_loss": metrics["strata"],
                        "accuracy": metrics["accuracy"],
                        "sensitivity_macro": metrics["sensitivity_macro"],
                        "specificity_macro": metrics["specificity_macro"],
                        "sensitivity_MEL": metrics["sensitivity_MEL"],
                        "f1_macro": metrics["f1_macro"],
                        "mcc": metrics["mcc"],
                        "roc_auc_ovr": metrics["roc_auc_ovr"],
                        "pr_auc_macro": metrics["pr_auc_macro"],
                    }
                    self.csv_logger.log_epoch(epoch=global_epoch, metrics=log_payload)

                if scheduler is not None:
                    scheduler.step(metrics["mcc"])

                if metrics["mcc"] > self.best_mcc_overall:
                    self.best_mcc_overall = metrics["mcc"]
                    self.best_state_dict = {
                        k: v.cpu().clone() for k, v in self.model.state_dict().items()
                    }
                    self._save_best_checkpoints()
                    if self.checkpoint_path:
                        print(
                            f"\t>>> Poprawa modelu! Najlepsze MCC: {self.best_mcc_overall:.4f}. "
                            f"Zapisano wagi do {self.checkpoint_path}."
                        )

                if metrics["mcc"] > best_mcc_stage:
                    best_mcc_stage = metrics["mcc"]
                    patience_cnt = 0
                else:
                    patience_cnt += 1
                    if patience_cnt >= patience_limit:
                        print(
                            f"  [Info] Zatrzymano trening w etapie {stage_name} "
                            f"po {epoch + 1} epokach."
                        )
                        break

        duration = time.time() - start_time
        history["czas_trwania_foldu"] = duration
        history["najlepsze_mcc"] = (
            float(self.best_mcc_overall) if np.isfinite(self.best_mcc_overall) else 0.0
        )

        print(f"\nGenerowanie predykcji Out-Of-Fold dla foldu {self.fold_idx}...")
        self.load_best_model()
        final_y_true, final_y_pred, final_y_prob, _ = self.get_oof_predictions(self.val_loader)

        fold_predictions = {
            "fold": self.fold_idx,
            "class_names": self.class_names,
            "y_true": final_y_true,
            "y_pred": final_y_pred,
            "y_prob": final_y_prob.tolist(),
        }

        print(
            f"Koniec treningu na foldzie {self.fold_idx}. "
            f"Czas: {duration / 60:.1f} min. Najlepszy MCC: {history['najlepsze_mcc']:.4f}"
        )
        return history, fold_predictions

    def load_best_model(self) -> None:
        """Przywraca najlepsze wagi modelu (z pamięci podręcznej lub z pliku checkpointu)."""
        if self.best_state_dict is not None:
            self.model.load_state_dict({k: v.to(self.device) for k, v in self.best_state_dict.items()})
            print("Wczytano najlepsze wagi modelu z pamięci.")
        elif self.checkpoint_path and os.path.exists(self.checkpoint_path):
            try:
                state = torch.load(self.checkpoint_path, map_location=self.device, weights_only=True)
            except TypeError:
                state = torch.load(self.checkpoint_path, map_location=self.device)
            self.model.load_state_dict(state)
            print(f"Wczytano najlepsze wagi z checkpointu: {self.checkpoint_path}")
        else:
            print("[Ostrzeżenie] Brak zapisanego stanu najlepszego modelu, pozostawiono aktualny.")
