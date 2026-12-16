"""Extended tests for validation_utils module."""
import pytest

from app.validation_utils import (
    is_non_empty_string,
    is_valid_email,
    is_valid_ipv4,
    is_valid_percentage,
    is_valid_port,
    validate_non_negative,
    validate_positive,
    validate_range,
)


class TestIsValidEmail:
    def test_valid_email(self):
        assert is_valid_email("test@example.com") is True

    def test_missing_at(self):
        assert is_valid_email("invalid") is False

    def test_missing_domain(self):
        assert is_valid_email("test@") is False

    def test_valid_subdomain(self):
        assert is_valid_email("user@mail.example.org") is True


class TestIsValidIpv4:
    def test_valid_private(self):
        assert is_valid_ipv4("192.168.1.1") is True

    def test_loopback(self):
        assert is_valid_ipv4("127.0.0.1") is True

    def test_out_of_range(self):
        assert is_valid_ipv4("999.1.1.1") is False

    def test_too_few_octets(self):
        assert is_valid_ipv4("192.168.1") is False


class TestIsValidPercentage:
    def test_valid_midrange(self):
        assert is_valid_percentage(50.0) is True

    def test_zero_valid(self):
        assert is_valid_percentage(0.0) is True

    def test_hundred_valid(self):
        assert is_valid_percentage(100.0) is True

    def test_over_hundred(self):
        assert is_valid_percentage(101.0) is False

    def test_negative(self):
        assert is_valid_percentage(-1.0) is False


class TestValidatePositive:
    def test_positive_value_returned(self):
        assert validate_positive(5.0) == 5.0

    def test_negative_raises(self):
        with pytest.raises(ValueError):
            validate_positive(-1.0)

    def test_zero_raises(self):
        with pytest.raises(ValueError):
            validate_positive(0.0)


class TestValidateNonNegative:
    def test_zero_ok(self):
        assert validate_non_negative(0.0) == 0.0

    def test_positive_ok(self):
        assert validate_non_negative(10.0) == 10.0

    def test_negative_raises(self):
        with pytest.raises(ValueError):
            validate_non_negative(-0.1)


class TestValidateRange:
    def test_within_range(self):
        assert validate_range(5.0, 0.0, 10.0) == 5.0

    def test_at_min(self):
        assert validate_range(0.0, 0.0, 10.0) == 0.0

    def test_at_max(self):
        assert validate_range(10.0, 0.0, 10.0) == 10.0

    def test_below_min_raises(self):
        with pytest.raises(ValueError):
            validate_range(-1.0, 0.0, 10.0)

    def test_above_max_raises(self):
        with pytest.raises(ValueError):
            validate_range(11.0, 0.0, 10.0)


class TestIsNonEmptyString:
    def test_non_empty(self):
        assert is_non_empty_string("hello") is True

    def test_empty_string(self):
        assert is_non_empty_string("") is False

    def test_whitespace_only(self):
        assert is_non_empty_string("   ") is False


class TestIsValidPort:
    def test_valid_port(self):
        assert is_valid_port(8080) is True

    def test_min_port(self):
        assert is_valid_port(1) is True

    def test_max_port(self):
        assert is_valid_port(65535) is True

    def test_zero_invalid(self):
        assert is_valid_port(0) is False

    def test_over_max(self):
        assert is_valid_port(65536) is False
