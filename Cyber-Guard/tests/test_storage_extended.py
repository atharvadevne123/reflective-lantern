"""Extended tests for Cyber-Guard S3 storage utilities."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from app.storage import (
    is_s3_enabled,
    s3_key_for,
    upload_artifact,
    download_artifact,
    S3_PREFIX,
)


class TestIsS3Enabled:
    def test_disabled_without_bucket(self, monkeypatch):
        monkeypatch.setenv("S3_BUCKET", "")
        import app.storage as st
        st.S3_BUCKET = ""
        assert st.is_s3_enabled() is False

    def test_key_format(self):
        key = s3_key_for("/tmp/model.pkl")
        assert key.endswith("model.pkl")
        assert S3_PREFIX in key

    def test_key_uses_basename_only(self):
        key = s3_key_for("/deep/nested/path/my_model.joblib")
        assert "/" not in key.split(S3_PREFIX + "/")[1]

    def test_key_nested_path(self):
        key = s3_key_for("relative/path/model.pkl")
        assert key == f"{S3_PREFIX}/model.pkl"


class TestS3KeyFor:
    @pytest.mark.parametrize("filename", ["model.pkl", "artifact.joblib", "weights.pt"])
    def test_various_extensions(self, filename):
        key = s3_key_for(f"/some/path/{filename}")
        assert key == f"{S3_PREFIX}/{filename}"

    def test_prefix_in_key(self):
        key = s3_key_for("model.pkl")
        assert key.startswith(S3_PREFIX)


class TestUploadArtifact:
    def test_returns_none_when_s3_disabled(self, tmp_path):
        import app.storage as st
        original = st.S3_BUCKET
        st.S3_BUCKET = ""
        try:
            artifact = tmp_path / "model.pkl"
            artifact.write_bytes(b"data")
            result = upload_artifact(str(artifact))
            assert result is None
        finally:
            st.S3_BUCKET = original

    def test_returns_none_when_file_missing(self, tmp_path):
        import app.storage as st
        original = st.S3_BUCKET
        st.S3_BUCKET = "my-bucket"
        try:
            result = upload_artifact(str(tmp_path / "nonexistent.pkl"))
            assert result is None
        finally:
            st.S3_BUCKET = original


class TestDownloadArtifact:
    def test_returns_false_when_s3_disabled(self, tmp_path):
        import app.storage as st
        original = st.S3_BUCKET
        st.S3_BUCKET = ""
        try:
            result = download_artifact(str(tmp_path / "model.pkl"))
            assert result is False
        finally:
            st.S3_BUCKET = original
