import argparse
import os
import sys
from pathlib import Path
from dotenv import load_dotenv

# Określenie korzenia projektu (katalog repozytorium)
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Wczytanie zmiennych środowiskowych z pliku .env w korzeniu projektu
load_dotenv(PROJECT_ROOT / ".env")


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


def _download_metadata_csvs(api, dataset: str, target_path: Path, force: bool) -> list[str]:
    """Pobiera wyłącznie pliki .csv ze zbioru Kaggle, pomijając obrazy."""
    csv_files, truncated = _list_csv_files(api, dataset)
    downloaded: list[str] = []

    for file_name in csv_files:
        print(f"[INFO] Pobieranie pliku metadanych: {file_name}")
        api.dataset_download_file(
            dataset=dataset,
            file_name=file_name,
            path=str(target_path),
            force=force,
            quiet=False,
            unzip=True,
        )
        downloaded.append(file_name)

    # Dla bardzo dużych zbiorów (np. >400 tys. obrazów) dociągamy znane ścieżki metadanych bez pełnego stronicowania
    if truncated:
        for candidate in DEFAULT_METADATA_CSV_CANDIDATES:
            if candidate in downloaded:
                continue
            try:
                api.dataset_download_file(
                    dataset=dataset,
                    file_name=candidate,
                    path=str(target_path),
                    force=force,
                    quiet=False,
                    unzip=True,
                )
                downloaded.append(candidate)
            except Exception as exc:
                if _is_not_found_error(exc):
                    continue
                raise

    if not downloaded:
        raise FileNotFoundError(f"Brak plików .csv w zbiorze '{dataset}'.")

    return downloaded


def download_raw_data(
    dataset: str | None = None,
    download_dir: str = "data/raw",
    force: bool = False,
    metadata_only: bool = False,
) -> Path:
    """
    Pobiera surowe obrazy i/lub metadane ISIC 2024 z prywatnego zbioru Kaggle.
    Zapisuje pobrane pliki w folderze korzenia projektu (domyślnie: data/raw/).

    Gdy `metadata_only=True`, pobiera wyłącznie pliki `.csv` bez obrazów.
    """
    target_path = Path(download_dir)
    if not target_path.is_absolute():
        target_path = (PROJECT_ROOT / target_path).resolve()

    target_path.mkdir(parents=True, exist_ok=True)

    # Weryfikacja czy dane już istnieją (ignorując plik techniczny .gitkeep)
    existing_files = [f for f in target_path.iterdir() if f.name != ".gitkeep"]
    if existing_files and not force:
        print(f"[INFO] Dane już znajdują się w {target_path} (znaleziono {len(existing_files)} elementów). Pomijanie pobierania.")
        print("[INFO] Użyj argumentu force=True (lub flagi --force w CLI), aby wymusić ponowne pobranie.")
        return target_path

    if not dataset:
        dataset = os.getenv("KAGGLE_RAW_DATASET", "rafalwodzinski/isic2024")

    print(f"[INFO] Inicjalizacja pobierania surowych danych ze zbioru '{dataset}' do: {target_path}")
    api = init_kaggle_api()

    if metadata_only:
        downloaded = _download_metadata_csvs(api, dataset, target_path, force=force)
        print(f"[INFO] Tryb metadata-only: pobrano {len(downloaded)} plików .csv: {downloaded}")
    else:
        api.dataset_download_cli(
            dataset=dataset,
            path=str(target_path),
            unzip=True,
            force=force,
            quiet=False,
        )
    print(f"[SUCCESS] Pobieranie i rozpakowywanie danych do {target_path} zakończone pomyślnie.")
    return target_path


def main():
    parser = argparse.ArgumentParser(
        description="Pobieranie surowych danych ISIC 2024 z Kaggle API do katalogu data/raw/."
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default=None,
        help="Identyfikator zbioru na Kaggle (domyślnie z KAGGLE_RAW_DATASET w .env)",
    )
    parser.add_argument(
        "--target-dir",
        type=str,
        default="data/raw",
        help="Ścieżka docelowa pobierania (domyślnie: data/raw/ w korzeniu projektu)",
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
        )
    except Exception as e:
        print(f"[BŁĄD] {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()