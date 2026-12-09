from pathlib import Path
from typing import Optional, Tuple, Union

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

NUM_CLASSES = 8
EMBEDDING_DIM = 1024


def _resolve_pretrained_flag(
    weights: Optional[Union[str, bool]] = "DEFAULT",
    pretrained: Optional[bool] = None,
) -> bool:
    """Konwertuje argumenty `weights` / `pretrained` na flagę bool dla `timm.create_model`."""
    if pretrained is not None:
        return bool(pretrained)
    if weights is None or weights is False:
        return False
    if isinstance(weights, str) and weights.strip().lower() in {"", "none", "false"}:
        return False
    return True


def get_model(
    num_classes: int = NUM_CLASSES,
    device: Optional[Union[torch.device, str]] = None,
    weights: Optional[Union[str, bool]] = "DEFAULT",
    drop_rate: float = 0.2,
    dropout_p: float = 0.5,
    pretrained: Optional[bool] = None,
    model_name: str = "densenet121",
) -> nn.Module:
    """
    Inicjalizuje wybraną architekturę z biblioteki `timm` i dostosowuje ją
    do wieloklasowej klasyfikacji zmian skórnych.

    Funkcja realizuje strategię uczenia transferowego:
    1. Ładuje wybrany model timm z usuniętą domyślną głowicą klasyfikacyjną.
    2. Przekazuje `drop_rate` do fabryki modelu timm.
    3. Podpina nową głowicę klasyfikacyjną dopasowaną do wymiaru ekstraktora.

    Args:
        num_classes (int): Liczba klas wyjściowych.
        device (torch.device lub str, optional): Urządzenie obliczeniowe (CPU/CUDA/MPS).
        weights (str lub bool, optional): Wagi wstępne ImageNet (`'DEFAULT'` / True lub `None` / False).
        drop_rate (float): Regularyzacja dropout w blokach splotowych (domyślnie 0.2).
        dropout_p (float): Wskaźnik Dropoutu w głowicy klasyfikacyjnej (domyślnie 0.5).
        pretrained (bool, optional): Jawna flaga ładowania wag ImageNet (nadpisuje `weights`).
        model_name (str): Nazwa architektury w `timm` (domyślnie `'densenet121'`).

    Returns:
        torch.nn.Module: Model PyTorch gotowy do treningu lub inferencji.
    """
    use_pretrained = _resolve_pretrained_flag(weights=weights, pretrained=pretrained)

    # W DenseNet `drop_rate` dotyczy bloków wewnętrznych; w architekturach typu EfficientNet
    # `timm` stosuje `drop_rate` tuż przed `classifier`, co dublowałoby `nn.Dropout(dropout_p)`.
    effective_drop_rate = (
        drop_rate if ("densenet" in model_name.lower() or dropout_p <= 0.0) else 0.0
    )

    # Usuwamy oryginalną głowicę; wymiar nowej odczytujemy z modelu timm.
    model = timm.create_model(
        model_name,
        pretrained=use_pretrained,
        num_classes=0,
        drop_rate=effective_drop_rate,
    )

    in_features = int(getattr(model, "num_features", EMBEDDING_DIM))
    model.classifier = nn.Sequential(
        nn.Dropout(dropout_p),
        nn.Linear(in_features, num_classes),
    )

    if device is not None:
        model = model.to(device)

    return model


def get_embedding_dim(model: nn.Module) -> int:
    """Zwraca wymiar cech przed głowicą klasyfikacyjną."""
    classifier = getattr(model, "classifier", None)
    if classifier is not None:
        for layer in reversed(list(classifier.modules())):
            if isinstance(layer, nn.Linear):
                return int(layer.in_features)

    num_features = getattr(model, "num_features", None)
    if num_features is not None:
        return int(num_features)
    return EMBEDDING_DIM


def _load_state_dict_safe(
    weights_path: Union[str, Path],
    map_location: Union[torch.device, str],
) -> dict:
    """Bezpiecznie wczytuje checkpoint wag PyTorch (obsługuje raw state_dict i słownik z kluczem 'state_dict')."""
    try:
        checkpoint = torch.load(weights_path, map_location=map_location, weights_only=True)
    except TypeError:
        checkpoint = torch.load(weights_path, map_location=map_location)

    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        return checkpoint["state_dict"]
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        return checkpoint["model_state_dict"]
    return checkpoint


def get_densenet_extractor(
    weights_path: Optional[Union[str, Path]] = None,
    device: Optional[Union[torch.device, str]] = None,
    num_classes: int = NUM_CLASSES,
    drop_rate: float = 0.2,
    model_name: str = "densenet121",
) -> nn.Module:
    """
    Wczytuje model DenseNet-121 z `timm` z usuniętą głowicą klasyfikacyjną (`num_classes=0`,
    `classifier = nn.Identity()`) do ekstrakcji 1024-wymiarowych wektorów cech (embeddings).

    Jeśli podano `weights_path`, wczytuje wytrenowane wagi backbone'u (ignorując warstwę
    klasyfikatora o dowolnej liczbie klas, dzięki czemu działa zarówno dla 3, 6, 7 jak i 8 klas).

    Args:
        weights_path (str lub Path, optional): Ścieżka do pliku `.pth` z wagami wytrenowanego modelu.
        device (torch.device lub str, optional): Urządzenie obliczeniowe (CPU/CUDA/MPS).
        num_classes (int): Zachowane dla kompatybilności wstecznej.
        drop_rate (float): Wskaźnik dropoutu w blokach bazowych.
        model_name (str): Nazwa architektury w `timm` (domyślnie `'densenet121'`).

    Returns:
        torch.nn.Module: Model w trybie `eval()` zwracający tensor cech o kształcie `(B, 1024)`.
    """
    _ = num_classes  # zachowane dla kompatybilności wstecznej sygnatury
    model = timm.create_model(
        model_name,
        pretrained=False,
        num_classes=0,
        drop_rate=drop_rate,
    )
    model.classifier = nn.Identity()

    if weights_path is not None:
        map_location = device if device is not None else "cpu"
        state_dict = _load_state_dict_safe(weights_path, map_location=map_location)
        backbone_state = {
            k: v for k, v in state_dict.items() if not k.startswith("classifier.")
        }
        model.load_state_dict(backbone_state, strict=False)

    if device is not None:
        model = model.to(device)
    model.eval()

    return model


def extract_embeddings_and_logits(
    model: nn.Module,
    x: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Wykonuje pojedynczy forward pass zwracając jednocześnie:
    - wektory cech (embeddings sprzed głowicy klasyfikacyjnej),
    - surowe logity klasyfikacji o kształcie `(B, num_classes)`.

    Obsługuje zarówno modele z `timm`, jak i klasyczne `torchvision.models.densenet121`.
    """
    if hasattr(model, "forward_features") and hasattr(model, "forward_head"):
        feats = model.forward_features(x)
        embeddings = model.forward_head(feats, pre_logits=True)
        logits = model.classifier(embeddings)
        return embeddings, logits

    feats = F.relu(model.features(x), inplace=False)
    embeddings = F.adaptive_avg_pool2d(feats, (1, 1)).flatten(1)
    logits = model.classifier(embeddings)
    return embeddings, logits
