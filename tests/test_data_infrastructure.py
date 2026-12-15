import os
import sys
import zipfile
from pathlib import Path
from types import ModuleType
from unittest.mock import MagicMock, patch
import pytest
import torch

from src.utils.device_check import get_device
from src.data.download_data import download_raw_data, init_kaggle_api, PROJECT_ROOT
from src.utils.artifact_sync import (
    download_artifacts,
    init_kaggle_api as init_artifact_kaggle_api,
    upload_artifacts,
)


def test_get_device():
    device = get_device()
    assert isinstance(device, torch.device)
    assert device.type in ["cuda", "mps", "cpu"]


def test_download_raw_data_skips_if_already_present(tmp_path):
    # Utworzenie folderu z plikiem testowym
    test_dir = tmp_path / "raw"
    test_dir.mkdir(parents=True)
    (test_dir / "test_file.csv").write_text("dummy")

    with patch("src.data.download_data.init_kaggle_api") as mock_init:
        result = download_raw_data(download_dir=str(test_dir), force=False)
        assert result == test_dir
        mock_init.assert_not_called()


def test_download_raw_data_calls_kaggle_cli(tmp_path):
    test_dir = tmp_path / "raw"
    test_dir.mkdir(parents=True)
    # Plik .gitkeep nie powinien blokować pobierania
    (test_dir / ".gitkeep").write_text("")

    mock_api = MagicMock()
    with patch("src.data.download_data.init_kaggle_api", return_value=mock_api):
        result = download_raw_data(dataset="test-team/test-dataset", download_dir=str(test_dir), force=False)
        assert result == test_dir
        mock_api.dataset_download_cli.assert_called_once_with(
            dataset="test-team/test-dataset",
            path=str(test_dir),
            unzip=True,
            force=False,
            quiet=False,
        )


def test_download_artifacts_calls_kaggle_cli(tmp_path):
    test_dir = tmp_path / "models"
    test_dir.mkdir(parents=True)

    mock_api = MagicMock()
    with patch("src.utils.artifact_sync.init_kaggle_api", return_value=mock_api):
        result = download_artifacts(download_dir=str(test_dir), dataset="team/models")
        assert result == test_dir
        mock_api.dataset_download_cli.assert_called_once_with(
            dataset="team/models",
            path=str(test_dir),
            unzip=True,
            force=True,
            quiet=False,
        )


def test_upload_artifacts_creates_metadata_and_calls_version(tmp_path):
    test_dir = tmp_path / "models"
    test_dir.mkdir(parents=True)
    (test_dir / "best_model.pth").write_text("weights")

    mock_api = MagicMock()
    with patch("src.utils.artifact_sync.init_kaggle_api", return_value=mock_api):
        upload_artifacts(folder_to_upload=str(test_dir), version_notes="Test version", dataset="team/model-repo")

        # Plik dataset-metadata.json powinien zostać utworzony
        meta_file = test_dir / "dataset-metadata.json"
        assert meta_file.is_file()
        assert "team/model-repo" in meta_file.read_text()

        mock_api.dataset_create_version.assert_called_once_with(
            str(test_dir),
            version_notes="Test version",
            dir_mode="zip",
            quiet=False,
        )


def test_upload_artifacts_raises_when_empty_folder(tmp_path):
    test_dir = tmp_path / "empty_models"
    test_dir.mkdir(parents=True)
    (test_dir / ".gitkeep").write_text("")

    with pytest.raises(ValueError, match="nie zawiera żadnych plików"):
        upload_artifacts(folder_to_upload=str(test_dir))


def test_download_raw_data_metadata_only_downloads_only_csv(tmp_path):
    test_dir = tmp_path / "raw"
    test_dir.mkdir(parents=True)
    (test_dir / ".gitkeep").write_text("")

    page1 = MagicMock(
        files=[MagicMock(name="img1.jpg"), MagicMock(name="train-metadata.csv")],
        next_page_token="tok2",
    )
    page1.files[0].name = "img1.jpg"
    page1.files[1].name = "train-metadata.csv"

    page2 = MagicMock(
        files=[MagicMock(name="test-metadata.CSV"), MagicMock(name="train-image.hdf5")],
        next_page_token="",
    )
    page2.files[0].name = "test-metadata.CSV"
    page2.files[1].name = "train-image.hdf5"

    mock_api = MagicMock()
    mock_api.dataset_list_files.side_effect = [page1, page2]

    with patch("src.data.download_data.init_kaggle_api", return_value=mock_api):
        result = download_raw_data(
            dataset="test-team/isic2024",
            download_dir=str(test_dir),
            force=False,
            metadata_only=True,
        )

    assert result == test_dir
    mock_api.dataset_download_cli.assert_not_called()
    assert mock_api.dataset_download_file.call_count == 2
    mock_api.dataset_download_file.assert_any_call(
        dataset="test-team/isic2024",
        file_name="train-metadata.csv",
        path=str(test_dir),
        force=False,
        quiet=False,
    )
    mock_api.dataset_download_file.assert_any_call(
        dataset="test-team/isic2024",
        file_name="test-metadata.CSV",
        path=str(test_dir),
        force=False,
        quiet=False,
    )


def test_download_raw_data_metadata_only_extracts_zip_for_kaggle_v1(tmp_path):
    test_dir = tmp_path / "raw"
    test_dir.mkdir(parents=True)

    entry = MagicMock()
    entry.name = "ISIC_2024_Training_Input/metadata.csv"

    class FakeKaggleV1Api:
        def dataset_list_files(self, dataset, page_token=None, page_size=200):
            return MagicMock(files=[entry], next_page_token="")

        def dataset_download_file(self, dataset, file_name, path=None, force=False, quiet=True):
            # Symulacja kaggle 1.x: brak parametru `unzip` i zapis spłaszczonego pliku .zip
            zip_path = Path(path) / "metadata.csv.zip"
            with zipfile.ZipFile(zip_path, "w") as zf:
                zf.writestr("metadata.csv", "isic_id,age_approx\nISIC_1,50\n")

    with patch("src.data.download_data.init_kaggle_api", return_value=FakeKaggleV1Api()):
        download_raw_data(
            dataset="test-team/isic2024",
            download_dir=str(test_dir),
            force=False,
            metadata_only=True,
        )

    extracted = test_dir / "ISIC_2024_Training_Input" / "metadata.csv"
    assert extracted.is_file()
    assert "ISIC_1,50" in extracted.read_text(encoding="utf-8")
    assert not (test_dir / "metadata.csv.zip").exists()


def test_download_raw_data_metadata_only_probes_candidates_when_truncated(tmp_path):
    test_dir = tmp_path / "raw"
    test_dir.mkdir(parents=True)

    gt_entry = MagicMock()
    gt_entry.name = "ISIC_2024_Training_GroundTruth.csv"
    pages = [
        MagicMock(files=[gt_entry] if i == 0 else [], next_page_token=f"tok_{i + 1}")
        for i in range(6)
    ]

    mock_api = MagicMock()
    mock_api.dataset_list_files.side_effect = pages

    def fake_download(dataset, file_name, path, force, quiet, unzip=False):
        if file_name not in {
            "ISIC_2024_Training_GroundTruth.csv",
            "ISIC_2024_Training_Input/metadata.csv",
            "ISIC_2024_Training_Supplement.csv",
        }:
            raise RuntimeError("404 Client Error: Not Found")

    mock_api.dataset_download_file.side_effect = fake_download

    with patch("src.data.download_data.init_kaggle_api", return_value=mock_api):
        download_raw_data(
            dataset="test-team/isic2024",
            download_dir=str(test_dir),
            force=False,
            metadata_only=True,
        )

    downloaded_files = [call.kwargs["file_name"] for call in mock_api.dataset_download_file.call_args_list]
    assert "ISIC_2024_Training_GroundTruth.csv" in downloaded_files
    assert "ISIC_2024_Training_Input/metadata.csv" in downloaded_files
    assert "ISIC_2024_Training_Supplement.csv" in downloaded_files


def test_download_raw_data_metadata_only_raises_when_no_csv(tmp_path):
    test_dir = tmp_path / "raw"
    test_dir.mkdir(parents=True)

    file_entry = MagicMock()
    file_entry.name = "train-image.hdf5"
    mock_api = MagicMock()
    mock_api.dataset_list_files.return_value = MagicMock(files=[file_entry], next_page_token="")

    with patch("src.data.download_data.init_kaggle_api", return_value=mock_api):
        with pytest.raises(FileNotFoundError, match=r"\.csv"):
            download_raw_data(
                dataset="test-team/isic2024",
                download_dir=str(test_dir),
                force=False,
                metadata_only=True,
            )


def _fake_kaggle_modules(mock_api):
    fake_kaggle = ModuleType("kaggle")
    fake_api_pkg = ModuleType("kaggle.api")
    fake_ext = ModuleType("kaggle.api.kaggle_api_extended")
    fake_ext.KaggleApi = MagicMock(return_value=mock_api)
    fake_api_pkg.kaggle_api_extended = fake_ext
    fake_kaggle.api = fake_api_pkg
    return {
        "kaggle": fake_kaggle,
        "kaggle.api": fake_api_pkg,
        "kaggle.api.kaggle_api_extended": fake_ext,
    }


def test_init_kaggle_api_supports_kgat_token(monkeypatch, tmp_path):
    monkeypatch.setenv("KAGGLE_CONFIG_DIR", str(tmp_path / "kaggle_cfg"))
    monkeypatch.delenv("KAGGLE_API_TOKEN", raising=False)
    monkeypatch.setenv("KAGGLE_USERNAME", "test_user")
    monkeypatch.setenv("KAGGLE_KEY", "KGAT_test_token_value")

    mock_api = MagicMock()
    with patch.dict(sys.modules, _fake_kaggle_modules(mock_api)):
        api = init_kaggle_api()

    assert api is mock_api
    mock_api.authenticate.assert_called_once()
    assert os.environ["KAGGLE_API_TOKEN"] == "KGAT_test_token_value"


def test_artifact_sync_init_kaggle_api_supports_kgat_token(monkeypatch, tmp_path):
    monkeypatch.setenv("KAGGLE_CONFIG_DIR", str(tmp_path / "kaggle_cfg"))
    monkeypatch.delenv("KAGGLE_API_TOKEN", raising=False)
    monkeypatch.setenv("KAGGLE_USERNAME", "test_user")
    monkeypatch.setenv("KAGGLE_KEY", "KGAT_artifact_token_value")

    mock_api = MagicMock()
    with patch.dict(sys.modules, _fake_kaggle_modules(mock_api)):
        api = init_artifact_kaggle_api()

    assert api is mock_api
    mock_api.authenticate.assert_called_once()
    assert os.environ["KAGGLE_API_TOKEN"] == "KGAT_artifact_token_value"


def test_upload_artifacts_uses_team_default_dataset_fallback(monkeypatch, tmp_path):
    monkeypatch.delenv("KAGGLE_ARTIFACTS_DATASET", raising=False)
    test_dir = tmp_path / "models"
    test_dir.mkdir(parents=True)
    (test_dir / "best_model.pth").write_text("weights")

    mock_api = MagicMock()
    with patch("src.utils.artifact_sync.init_kaggle_api", return_value=mock_api):
        upload_artifacts(folder_to_upload=str(test_dir), version_notes="Fallback check")

    meta_file = test_dir / "dataset-metadata.json"
    assert "rafalwodzinski/skin-cancer-models-artifacts" in meta_file.read_text(encoding="utf-8")


def test_download_raw_data_presets_isic2018_and_pad_ufes(tmp_path):
    from src.data.download_data import resolve_dataset_preset

    ds_unet, dir_unet = resolve_dataset_preset("isic2018_task1")
    assert ds_unet == "tschandl/isic2018-challenge-task1-data-segmentation"
    assert dir_unet == "data/raw/isic2018_task1"

    ds_pad, dir_pad = resolve_dataset_preset("pad_ufes_20")
    assert ds_pad == "mahdavi1202/skin-cancer"
    assert dir_pad == "data/raw/pad_ufes_20"

    with pytest.raises(ValueError, match="Nieznany preset"):
        resolve_dataset_preset("unknown_dataset")

    mock_api = MagicMock()
    pad_target = tmp_path / "pad_ufes_20"
    with patch("src.data.download_data.init_kaggle_api", return_value=mock_api):
        download_raw_data(preset="pad_ufes_20", download_dir=str(pad_target))

    mock_api.dataset_download_cli.assert_called_once_with(
        dataset="mahdavi1202/skin-cancer",
        path=str(pad_target.resolve()),
        unzip=True,
        force=False,
        quiet=False,
    )

