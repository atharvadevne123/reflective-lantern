"""Extended tests for app.aws_stub – stub behaviour when boto3 is absent."""

from __future__ import annotations

import pytest

from app.aws_stub import download_model, list_model_versions, upload_model


class TestUploadModelStub:
    def test_upload_nonexistent_still_returns_uri(self, tmp_path) -> None:
        result = upload_model(str(tmp_path / "ghost.joblib"))
        assert isinstance(result, str)
        assert len(result) > 0

    def test_upload_returns_string(self, tmp_path) -> None:
        f = tmp_path / "model.joblib"
        f.write_bytes(b"data")
        result = upload_model(str(f))
        assert isinstance(result, str)

    @pytest.mark.parametrize("filename", ["model.joblib", "v2.pkl", "weights.bin"])
    def test_upload_various_filenames(self, tmp_path, filename: str) -> None:
        p = tmp_path / filename
        p.write_bytes(b"x")
        result = upload_model(str(p))
        assert isinstance(result, str)
        assert len(result) > 0


class TestDownloadModelStub:
    def test_download_creates_local_path(self, tmp_path) -> None:
        local = str(tmp_path / "dl.joblib")
        result = download_model("remote/key.joblib", local)
        assert result == local

    def test_download_different_keys(self, tmp_path) -> None:
        for key in ("v1/model.joblib", "v2/model.joblib"):
            local = str(tmp_path / key.replace("/", "_"))
            result = download_model(key, local)
            assert isinstance(result, str)


class TestListModelVersions:
    def test_returns_list(self) -> None:
        versions = list_model_versions()
        assert isinstance(versions, list)

    def test_non_empty(self) -> None:
        versions = list_model_versions()
        assert len(versions) >= 1

    def test_all_strings(self) -> None:
        versions = list_model_versions()
        assert all(isinstance(v, str) for v in versions)
