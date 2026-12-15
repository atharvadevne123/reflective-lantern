"""Extended tests for app/compression.py – compress/decompress round-trips, ratio, base64."""

from __future__ import annotations

import pytest

from app.compression import (
    best_method,
    compression_ratio,
    decode_from_base64,
    encode_to_base64,
    gzip_compress,
    gzip_decompress,
    is_gzip,
    is_zlib,
    zlib_compress,
    zlib_decompress,
)


class TestGzipRoundTrip:
    def test_basic_roundtrip(self) -> None:
        data = b"hello world"
        assert gzip_decompress(gzip_compress(data)) == data

    def test_empty_roundtrip(self) -> None:
        assert gzip_decompress(gzip_compress(b"")) == b""

    def test_binary_data(self) -> None:
        data = bytes(range(256))
        assert gzip_decompress(gzip_compress(data)) == data

    def test_compressed_smaller_for_repetitive_data(self) -> None:
        data = b"a" * 10000
        assert len(gzip_compress(data)) < len(data)

    def test_is_gzip_true(self) -> None:
        assert is_gzip(gzip_compress(b"test")) is True

    def test_is_gzip_false_for_raw(self) -> None:
        assert is_gzip(b"not gzip data") is False


class TestZlibRoundTrip:
    def test_basic_roundtrip(self) -> None:
        data = b"energy meter reading"
        assert zlib_decompress(zlib_compress(data)) == data

    def test_empty_roundtrip(self) -> None:
        assert zlib_decompress(zlib_compress(b"")) == b""

    def test_is_zlib_true(self) -> None:
        assert is_zlib(zlib_compress(b"test")) is True

    def test_is_zlib_false_for_raw(self) -> None:
        assert is_zlib(b"not zlib") is False


class TestCompressionRatio:
    def test_repetitive_data_ratio_below_one(self) -> None:
        # Ratio = compressed_size / original_size; repetitive data compresses well
        data = b"a" * 10000
        ratio = compression_ratio(data, method="gzip")
        assert ratio < 1.0

    def test_ratio_positive(self) -> None:
        data = b"some payload data " * 10
        ratio = compression_ratio(data, method="gzip")
        assert ratio > 0.0

    def test_string_input(self) -> None:
        ratio = compression_ratio("a" * 1000, method="gzip")
        assert ratio > 0


class TestBase64EncodeDecode:
    def test_roundtrip(self) -> None:
        data = b"energy data payload"
        assert decode_from_base64(encode_to_base64(data)) == data

    def test_empty_roundtrip(self) -> None:
        assert decode_from_base64(encode_to_base64(b"")) == b""

    def test_encoded_is_string(self) -> None:
        assert isinstance(encode_to_base64(b"hello"), str)

    def test_decoded_is_bytes(self) -> None:
        encoded = encode_to_base64(b"hello")
        assert isinstance(decode_from_base64(encoded), bytes)


class TestBestMethod:
    def test_returns_string(self) -> None:
        result = best_method(b"hello world " * 100)
        assert isinstance(result, str)

    def test_valid_method_name(self) -> None:
        result = best_method(b"hello" * 1000)
        assert result in ("gzip", "zlib")
