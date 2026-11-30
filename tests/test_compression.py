"""Tests for app.compression module."""

from __future__ import annotations

import pytest

from app.compression import (
    compress_json,
    compression_ratio,
    decompress_json,
    gzip_compress,
    gzip_decompress,
    zlib_compress,
    zlib_decompress,
)

SAMPLE = b"hello world " * 100
SAMPLE_OBJ = {"key": "value", "numbers": list(range(100))}


class TestZlib:
    def test_roundtrip(self) -> None:
        assert zlib_decompress(zlib_compress(SAMPLE)) == SAMPLE

    def test_compressed_smaller(self) -> None:
        assert len(zlib_compress(SAMPLE)) < len(SAMPLE)

    def test_invalid_data_raises(self) -> None:
        with pytest.raises(ValueError, match="zlib"):
            zlib_decompress(b"not-compressed")

    @pytest.mark.parametrize("level", [1, 6, 9])
    def test_compression_levels(self, level) -> None:
        compressed = zlib_compress(SAMPLE, level)
        assert zlib_decompress(compressed) == SAMPLE


class TestGzip:
    def test_roundtrip(self) -> None:
        assert gzip_decompress(gzip_compress(SAMPLE)) == SAMPLE

    def test_compressed_smaller(self) -> None:
        assert len(gzip_compress(SAMPLE)) < len(SAMPLE)

    def test_invalid_data_raises(self) -> None:
        with pytest.raises(ValueError, match="gzip"):
            gzip_decompress(b"not-gzip-data")

    @pytest.mark.parametrize("level", [1, 6, 9])
    def test_compression_levels(self, level) -> None:
        compressed = gzip_compress(SAMPLE, level)
        assert gzip_decompress(compressed) == SAMPLE


class TestCompressJson:
    @pytest.mark.parametrize("method", ["gzip", "zlib"])
    def test_json_roundtrip(self, method) -> None:
        compressed = compress_json(SAMPLE_OBJ, method=method)
        result = decompress_json(compressed, method=method)
        assert result == SAMPLE_OBJ

    def test_unknown_method_raises_compress(self) -> None:
        with pytest.raises(ValueError, match="Unknown"):
            compress_json({}, method="brotli")

    def test_unknown_method_raises_decompress(self) -> None:
        with pytest.raises(ValueError, match="Unknown"):
            decompress_json(b"", method="brotli")

    def test_empty_object_roundtrip(self) -> None:
        compressed = compress_json({})
        assert decompress_json(compressed) == {}

    def test_nested_structure(self) -> None:
        obj = {"nested": {"a": [1, 2, 3]}, "flag": True}
        assert decompress_json(compress_json(obj)) == obj


class TestCompressionRatio:
    def test_ratio_below_one_for_repetitive(self) -> None:
        ratio = compression_ratio("hello " * 500)
        assert ratio < 1.0

    def test_ratio_positive(self) -> None:
        assert compression_ratio("data") > 0

    def test_empty_bytes_returns_one(self) -> None:
        assert compression_ratio(b"") == 1.0

    @pytest.mark.parametrize("method", ["gzip", "zlib"])
    def test_both_methods(self, method) -> None:
        ratio = compression_ratio("test " * 100, method=method)
        assert 0 < ratio < 1.0


class TestEdgeCases:
    def test_zlib_single_byte_roundtrip(self) -> None:
        data = b"\xff"
        assert zlib_decompress(zlib_compress(data)) == data

    def test_gzip_single_byte_roundtrip(self) -> None:
        data = b"\x00"
        assert gzip_decompress(gzip_compress(data)) == data

    def test_zlib_level_zero_no_compression(self) -> None:
        compressed = zlib_compress(SAMPLE, level=0)
        assert zlib_decompress(compressed) == SAMPLE

    def test_gzip_level_zero_no_compression(self) -> None:
        compressed = gzip_compress(SAMPLE, level=0)
        assert gzip_decompress(compressed) == SAMPLE

    def test_compress_json_with_list(self) -> None:
        obj = list(range(500))
        assert decompress_json(compress_json(obj)) == obj

    def test_compress_json_with_unicode(self) -> None:
        obj = {"emoji": "\U0001f600", "arabic": "مرحبا"}
        assert decompress_json(compress_json(obj)) == obj

    def test_compress_json_bool_values(self) -> None:
        obj = {"flag": True, "other": False, "none": None}
        result = decompress_json(compress_json(obj))
        assert result["flag"] is True
        assert result["other"] is False
        assert result["none"] is None

    def test_zlib_level9_smallest(self) -> None:
        c1 = zlib_compress(SAMPLE, level=1)
        c9 = zlib_compress(SAMPLE, level=9)
        assert len(c9) <= len(c1)

    def test_compression_ratio_string_input(self) -> None:
        ratio = compression_ratio("aaaa" * 500)
        assert ratio < 0.1  # highly compressible

    @pytest.mark.parametrize("obj", [[], {}, 0, False, ""])
    def test_compress_json_falsy_primitives(self, obj) -> None:
        assert decompress_json(compress_json(obj)) == obj


@pytest.mark.parametrize(
    "obj",
    [
        {"key": "value"},
        [1, 2, 3],
        {"nested": {"a": 1}},
        42,
        "string",
    ],
)
def test_compress_json_roundtrip_various_types(obj) -> None:
    """compress_json / decompress_json round-trips any JSON-serialisable value."""
    assert decompress_json(compress_json(obj)) == obj


@pytest.mark.parametrize("level", [1, 5, 9])
def test_gzip_compress_produces_smaller_output(level: int) -> None:
    """gzip_compress reduces the size of highly repetitive data at any level."""
    data = b"a" * 10_000
    compressed = gzip_compress(data, level=level)
    assert len(compressed) < len(data)


@pytest.mark.parametrize("n", [1, 10, 100])
def test_zlib_roundtrip_various_lengths(n: int) -> None:
    """zlib_compress / zlib_decompress round-trips data of arbitrary length."""
    data = b"x" * n
    assert zlib_decompress(zlib_compress(data)) == data


@pytest.mark.parametrize("level", [1, 5, 9])
def test_zlib_compress_produces_smaller_output_for_repetitive_data(level: int) -> None:
    """zlib compression reduces size of repetitive data at all levels."""
    data = b"a" * 5_000
    assert len(zlib_compress(data, level=level)) < len(data)


class TestCompressionRatioEdgeCases:
    def test_ratio_single_byte(self) -> None:
        ratio = compression_ratio(b"x")
        assert ratio > 0.0

    def test_ratio_unicode_string(self) -> None:
        ratio = compression_ratio("hello world " * 200)
        assert ratio < 1.0


class TestIsGzip:
    def test_gzip_data_returns_true(self) -> None:
        from app.compression import gzip_compress, is_gzip

        data = gzip_compress(b"hello world")
        assert is_gzip(data) is True

    def test_raw_bytes_returns_false(self) -> None:
        from app.compression import is_gzip

        assert is_gzip(b"not gzip data") is False

    def test_empty_bytes_returns_false(self) -> None:
        from app.compression import is_gzip

        assert is_gzip(b"") is False

    def test_magic_prefix_returns_true(self) -> None:
        from app.compression import is_gzip

        assert is_gzip(b"\x1f\x8b\x00") is True


class TestCompressionRatioExtended:
    def test_returns_float(self) -> None:
        from app.compression import compression_ratio

        result = compression_ratio(b"hello world hello world")
        assert isinstance(result, float)

    def test_empty_bytes_returns_one(self) -> None:
        from app.compression import compression_ratio

        assert compression_ratio(b"") == pytest.approx(1.0)

    def test_string_input_accepted(self) -> None:
        from app.compression import compression_ratio

        result = compression_ratio("some text data")
        assert result > 0.0

    @pytest.mark.parametrize("method", ["gzip", "zlib"])
    def test_both_methods_work(self, method: str) -> None:
        from app.compression import compression_ratio

        result = compression_ratio(b"repeated data " * 10, method=method)
        assert 0.0 < result <= 1.0


class TestCompressAndMeasure:
    def test_returns_dict_with_keys(self) -> None:
        from app.compression import compress_and_measure

        result = compress_and_measure(b"test data")
        for key in ("original_bytes", "compressed_bytes", "ratio", "savings_pct"):
            assert key in result

    def test_original_bytes_matches_input(self) -> None:
        from app.compression import compress_and_measure

        data = b"abc" * 20
        result = compress_and_measure(data)
        assert result["original_bytes"] == len(data)

    def test_invalid_method_raises(self) -> None:
        from app.compression import compress_and_measure

        with pytest.raises(ValueError):
            compress_and_measure(b"data", method="unknown")

    @pytest.mark.parametrize("method", ["gzip", "zlib"])
    def test_both_methods_return_compressed_bytes(self, method: str) -> None:
        from app.compression import compress_and_measure

        result = compress_and_measure(b"hello " * 100, method=method)
        assert result["compressed_bytes"] > 0


@pytest.mark.parametrize("method", ["gzip", "zlib"])
def test_compress_decompress_roundtrip(method: str) -> None:
    """Data compressed and decompressed is identical to the original."""
    from app.compression import compress_json, decompress_json

    original = {"key": "value", "numbers": [1, 2, 3]}
    compressed = compress_json(original, method=method)
    recovered = decompress_json(compressed, method=method)
    assert recovered == original


@pytest.mark.parametrize("n", [0, 1, 100, 1000])
def test_compression_ratio_non_negative_for_various_sizes(n: int) -> None:
    """compression_ratio returns a non-negative float for any non-empty input."""
    from app.compression import compression_ratio

    data = b"x" if n == 0 else b"a" * n
    result = compression_ratio(data)
    assert result >= 0.0
    assert isinstance(result, float)


def test_is_gzip_detects_gzip_compressed_data() -> None:
    """is_gzip returns True for gzip-compressed bytes and False for plain bytes."""
    from app.compression import gzip_compress, is_gzip

    plain = b"hello world"
    compressed = gzip_compress(plain)
    assert is_gzip(compressed) is True
    assert is_gzip(plain) is False


class TestEncodeDecodeBase64:
    def test_roundtrip(self) -> None:
        from app.compression import decode_from_base64, encode_to_base64

        data = b"hello world"
        assert decode_from_base64(encode_to_base64(data)) == data

    def test_empty_bytes(self) -> None:
        from app.compression import decode_from_base64, encode_to_base64

        assert decode_from_base64(encode_to_base64(b"")) == b""

    def test_binary_data(self) -> None:
        from app.compression import decode_from_base64, encode_to_base64

        data = bytes(range(256))
        assert decode_from_base64(encode_to_base64(data)) == data

    def test_invalid_base64_raises(self) -> None:
        import pytest

        from app.compression import decode_from_base64

        with pytest.raises(ValueError):
            decode_from_base64("not!!valid@@base64##")

    def test_encode_returns_string(self) -> None:
        from app.compression import encode_to_base64

        result = encode_to_base64(b"test")
        assert isinstance(result, str)


class TestCompressionEdgeCases:
    @pytest.mark.parametrize(
        "data",
        [
            b"hello world",
            b"" * 0,
            b"a" * 1000,
            b"\x00\x01\x02\x03",
        ],
    )
    def test_zlib_roundtrip_parametrized(self, data: bytes) -> None:
        from app.compression import zlib_compress, zlib_decompress

        compressed = zlib_compress(data)
        assert zlib_decompress(compressed) == data

    @pytest.mark.parametrize(
        "data",
        [
            b"test gzip data",
            b"repeated" * 100,
        ],
    )
    def test_gzip_roundtrip_parametrized(self, data: bytes) -> None:
        from app.compression import gzip_compress, gzip_decompress

        compressed = gzip_compress(data)
        assert gzip_decompress(compressed) == data

    def test_is_gzip_identifies_gzip_data(self) -> None:
        from app.compression import gzip_compress, is_gzip

        compressed = gzip_compress(b"test")
        assert is_gzip(compressed) is True

    def test_is_gzip_rejects_zlib_data(self) -> None:
        from app.compression import is_gzip, zlib_compress

        compressed = zlib_compress(b"test")
        assert is_gzip(compressed) is False

    def test_compress_json_roundtrip(self) -> None:
        from app.compression import compress_json, decompress_json

        data = {"key": "value", "numbers": [1, 2, 3]}
        compressed = compress_json(data)
        assert decompress_json(compressed) == data

    def test_compression_ratio_less_than_one_for_compressible_data(self) -> None:
        from app.compression import compression_ratio

        data = b"a" * 10000
        ratio = compression_ratio(data)
        assert ratio < 1.0


# ---------------------------------------------------------------------------
# Additional parametrized tests appended by improvement bot
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "data",
    [
        b"hello world",
        b"a" * 1000,
        b"\x00\x01\x02\x03",
        b"",
    ],
)
def test_zlib_roundtrip_parametrized(data: bytes) -> None:
    from app.compression import zlib_compress, zlib_decompress

    assert zlib_decompress(zlib_compress(data)) == data


@pytest.mark.parametrize(
    "data",
    [
        b"hello world",
        b"a" * 1000,
        b"",
    ],
)
def test_gzip_roundtrip_parametrized(data: bytes) -> None:
    from app.compression import gzip_compress, gzip_decompress

    assert gzip_decompress(gzip_compress(data)) == data


@pytest.mark.parametrize(
    "obj",
    [
        {"key": "value"},
        [1, 2, 3],
        {"nested": {"a": 1}},
    ],
)
def test_compress_json_roundtrip_parametrized(obj: object) -> None:
    from app.compression import compress_json, decompress_json

    assert decompress_json(compress_json(obj)) == obj


def test_encode_decode_base64_roundtrip() -> None:
    from app.compression import decode_from_base64, encode_to_base64

    data = b"test binary data 123"
    assert decode_from_base64(encode_to_base64(data)) == data


def test_is_gzip_valid_data() -> None:
    from app.compression import gzip_compress, is_gzip

    assert is_gzip(gzip_compress(b"hello")) is True


def test_is_zlib_valid_data() -> None:
    from app.compression import is_zlib, zlib_compress

    assert is_zlib(zlib_compress(b"hello")) is True


def test_best_method_returns_string() -> None:
    from app.compression import best_method

    result = best_method(b"a" * 1000)
    assert isinstance(result, str)
    assert result in ("gzip", "zlib")
