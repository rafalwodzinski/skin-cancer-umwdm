import argparse
import inspect
import os
import sys
import zipfile
from pathlib import Path
from dotenv import load_dotenv

# Określenie korzenia projektu (katalog repozytorium)
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Wczytanie zmiennych środowiskowych z pliku .env w korzeniu projektu
load_dotenv(PROJECT_ROOT / ".env")


# Gotowe presety zbiorów danych wspieranych przez projekt (Kaggle API)
DATASET_PRESETS: dict[str, dict[str, str]] = {
    "isic2024": {
        "dataset": "rafalwodzinski/isic2024",
        "target_dir": "data/raw",
        "description": "Główny zbiór treningowy ISIC 2024 3D-TBP (obrazy + metadane).",
    },
    "isic2018_task1": {
        "dataset": "tschandl/isic2018-challenge-task1-data-segmentation",
        "target_dir": "data/raw/isic2018_task1",
        "description": "Zbiór segmentacyjny ISIC 2018 Task 1 (2 594 obrazy + maski ground truth do U-Net).",
    },
    "pad_ufes_20": {
        "dataset": "mahdavi1202/skin-cancer",
        "target_dir": "data/raw/pad_ufes_20",
        "description": "Zbiór klinicznych zdjęć ze smartfonów PAD-UFES-20 (walidacja zewnętrzna).",
    },
}


# Znane ścieżki plików CSV w zbiorze ISIC 2024 (pozwalają uniknąć stronicowania po >400 tys. obrazów)
DEFAULT_METADATA_CSV_CANDIDATES = (
    "ISIC_2024_Training_GroundTruth.csv",
    "ISIC_2024_Training_Input/metadata.csv",
    "ISIC_2024_Training_Supplement.csv",
    "ISIC_2024_Training_Metadata.csv",
    "train-metadata.csv",
    "metadata.csv",
)


def init_kaggle_api():
    """Weryfikuje zmienne środowiskowe i inicjalizuje klienta Kaggle API."""
    api_token = os.getenv("KAGGLE_API_TOKEN")
    username = os.getenv("KAGGLE_USERNAME")
    key = os.getenv("KAGGLE_KEY")

    # Nowe tokeny Kaggle API (KGAT_...) wymagają zmiennej KAGGLE_API_TOKEN w kaggle>=2.0
    if not api_token and key and key.startswith("KGAT_"):
        os.environ["KAGGLE_API_TOKEN"] = key
        api_token = key

    if not api_token and (
        not username or not key or username == "twój_login_kaggle" or key.startswith("twój_")
    ):
        raise EnvironmentError(
            "Brak poprawnych danych uwierzytelniających Kaggle (KAGGLE_API_TOKEN lub KAGGLE_USERNAME/KAGGLE_KEY) w pliku .env!\n"
            "Skopiuj .env.example do .env i uzupełnij swoje dane API z profilu Kaggle."
        )

    from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    api.authenticate()
    return api


def _list_csv_files(api, dataset: str, max_pages: int = 5) -> tuple[list[str], bool]:
    """
    Zwraca listę plików .csv znalezionych w pierwszych `max_pages` stronach listingu Kaggle
    oraz flagę informującą, czy listing został ucięty przed końcem.
    """
    csv_files: list[str] = []
    page_token: str | None = None
    seen_tokens: set[str] = set()
    truncated = False

    for _ in range(max_pages):
        response = api.dataset_list_files(dataset, page_token=page_token, page_size=200)
        for file_entry in getattr(response, "files", None) or []:
            name = getattr(file_entry, "name", "")
            if name.lower().endswith(".csv") and name not in csv_files:
                csv_files.append(name)

        next_token = getattr(response, "next_page_token", None)
        if next_token is None:
            next_token = getattr(response, "nextPageToken", None)
        if not next_token or next_token in seen_tokens:
            break
        seen_tokens.add(next_token)
        page_token = next_token
    else:
        truncated = True

    return csv_files, truncated


def _is_not_found_error(exc: Exception) -> bool:
    """Sprawdza czy wyjątek HTTP dotyczy braku pliku (404 Not Found)."""
    response = getattr(exc, "response", None)
    if getattr(response, "status_code", None) == 404:
        return True
    return "404" in str(exc)


def _download_single_csv(api, dataset: str, file_name: str, target_path: Path, force: bool) -> None:
    """Pobiera pojedynczy plik CSV (kompatybilnie z kaggle 1.x i 2.x) i rozpakowuje ewentualny .zip."""
    file_rel_path = Path(file_name)
    expected_path = target_path / file_rel_path
    expected_path.parent.mkdir(parents=True, exist_ok=True)

    kwargs = {
        "dataset": dataset,
        "file_name": file_name,
        "path": str(target_path),
        "force": force,
        "quiet": False,
    }
    try:
        sig = inspect.signature(api.dataset_download_file)
        if "unzip" in sig.parameters:
            kwargs["unzip"] = True
    except (TypeError, ValueError):
        pass

    api.dataset_download_file(**kwargs)

    # W kaggle 1.x dataset_download_file nie obsługuje unzip=True i może zapisać .zip lub spłaszczyć ścieżkę
    zip_candidates = [
        target_path / f"{file_name}.zip",
        target_path / f"{file_rel_path.name}.zip",
    ]
    for zip_path in zip_candidates:
        if zip_path.is_file():
            with zipfile.ZipFile(zip_path, "r") as zf:
                members = zf.namelist()
                extract_dir = (
                    target_path
                    if any("/" in member or "\\" in member for member in members)
                    else expected_path.parent
                )
                zf.extractall(extract_dir)
            zip_path.unlink()

    flattened_path = target_path / file_rel_path.name
    if not expected_path.is_file() and flattened_path.is_file() and flattened_path != expected_path:
        flattened_path.replace(expected_path)


def _download_metadata_csvs(api, dataset: str, target_path: Path, force: bool) -> list[str]:
    """Pobiera wyłącznie pliki .csv ze zbioru Kaggle, pomijając obrazy."""
    csv_files, truncated = _list_csv_files(api, dataset)
    downloaded: list[str] = []

    for file_name in csv_files:
        print(f"[INFO] Pobieranie pliku metadanych: {file_name}")
        _download_single_csv(api, dataset, file_name, target_path, force=force)
        downloaded.append(file_name)

    # Dla bardzo dużych zbiorów (np. >400 tys. obrazów) dociągamy znane ścieżki metadanych bez pełnego stronicowania
    if truncated:
        for candidate in DEFAULT_METADATA_CSV_CANDIDATES:
            if candidate in downloaded:
                continue
            try:
                _download_single_csv(api, dataset, candidate, target_path, force=force)
                downloaded.append(candidate)
            except Exception as exc:
                if _is_not_found_error(exc):
                    continue
                raise

    if not downloaded:
        raise FileNotFoundError(f"Brak plików .csv w zbiorze '{dataset}'.")

    return downloaded


def resolve_dataset_preset(
    preset: str | None,
    dataset: str | None = None,
    download_dir: str | None = None,
) -> tuple[str, str]:
    """Rozwiązuje preset (`isic2024`, `isic2018_task1`, `pad_ufes_20`) na parę `(dataset, target_dir)`."""
    if preset is not None:
        key = preset.strip().lower()
        if key not in DATASET_PRESETS:
            raise ValueError(
                f"Nieznany preset '{preset}'. Dostępne presety: {sorted(DATASET_PRESETS)}."
            )
        cfg = DATASET_PRESETS[key]
        resolved_dataset = dataset or (
            os.getenv("KAGGLE_RAW_DATASET", cfg["dataset"]) if key == "isic2024" else cfg["dataset"]
        )
        resolved_dir = download_dir or cfg["target_dir"]
        return resolved_dataset, resolved_dir

    resolved_dataset = dataset or os.getenv("KAGGLE_RAW_DATASET", "rafalwodzinski/isic2024")
    resolved_dir = download_dir or "data/raw"
    return resolved_dataset, resolved_dir


def download_raw_data(
    dataset: str | None = None,
    download_dir: str | None = None,
    force: bool = False,
    metadata_only: bool = False,
    preset: str | None = None,
) -> Path:
    """
    Pobiera surowe obrazy i/lub metadane z Kaggle API (`isic2024`, `isic2018_task1`, `pad_ufes_20`).
    Zapisuje pobrane pliki w odpowiednim podkatalogu w korzeniu projektu (domyślnie: data/raw/).

    Gdy `metadata_only=True`, pobiera wyłącznie pliki `.csv` bez obrazów.
    """
    resolved_dataset, resolved_dir = resolve_dataset_preset(
        preset=preset,
        dataset=dataset,
        download_dir=download_dir,
    )
    target_path = Path(resolved_dir)
    if not target_path.is_absolute():
        target_path = (PROJECT_ROOT / target_path).resolve()

    target_path.mkdir(parents=True, exist_ok=True)

    # Weryfikacja czy dane już istnieją (ignorując plik techniczny .gitkeep)
    existing_files = [f for f in target_path.iterdir() if f.name != ".gitkeep"]
    if existing_files and not force:
        print(f"[INFO] Dane już znajdują się w {target_path} (znaleziono {len(existing_files)} elementów). Pomijanie pobierania.")
        print("[INFO] Użyj argumentu force=True (lub flagi --force w CLI), aby wymusić ponowne pobranie.")
        return target_path

    print(f"[INFO] Inicjalizacja pobierania surowych danych ze zbioru '{resolved_dataset}' do: {target_path}")
    api = init_kaggle_api()

    if metadata_only:
        downloaded = _download_metadata_csvs(api, resolved_dataset, target_path, force=force)
        print(f"[INFO] Tryb metadata-only: pobrano {len(downloaded)} plików .csv: {downloaded}")
    else:
        api.dataset_download_cli(
            dataset=resolved_dataset,
            path=str(target_path),
            unzip=True,
            force=force,
            quiet=False,
        )
    print(f"[SUCCESS] Pobieranie i rozpakowywanie danych do {target_path} zakończone pomyślnie.")
    return target_path


def main():
    parser = argparse.ArgumentParser(
        description="Pobieranie surowych danych (ISIC 2024, ISIC 2018 Task 1, PAD-UFES-20) z Kaggle API."
    )
    parser.add_argument(
        "--preset",
        type=str,
        choices=sorted(DATASET_PRESETS.keys()),
        default=None,
        help="Gotowy preset zbioru: 'isic2024' (domyślny), 'isic2018_task1' (maski U-Net) lub 'pad_ufes_20' (zdjęcia z telefonu).",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default=None,
        help="Własny identyfikator zbioru na Kaggle (nadpisuje --preset / KAGGLE_RAW_DATASET).",
    )
    parser.add_argument(
        "--target-dir",
        type=str,
        default=None,
        help="Ścieżka docelowa pobierania (domyślnie dobrana wg --preset: data/raw/, data/raw/isic2018_task1/ lub data/raw/pad_ufes_20/).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Wymuszenie ponownego pobrania nawet jeśli katalog nie jest pusty",
    )
    parser.add_argument(
        "--metadata-only",
        action="store_true",
        help="Pobiera wyłącznie pliki metadanych (.csv), z pominięciem obrazów",
    )
    args = parser.parse_args()

    try:
        download_raw_data(
            dataset=args.dataset,
            download_dir=args.target_dir,
            force=args.force,
            metadata_only=args.metadata_only,
            preset=args.preset,
        )
    except Exception as e:
        print(f"[BŁĄD] {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()