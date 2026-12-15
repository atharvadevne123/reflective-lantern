"""Extended tests for app/validation_utils.py – email, URL, IP, hostname, port, clamp."""

from __future__ import annotations

import pytest

from app.validation_utils import (
    clamp_to_range,
    is_valid_email,
    is_valid_hostname,
    is_valid_ipv4,
    is_valid_percentage,
    is_valid_port,
    is_valid_temperature_c,
    is_valid_url,
    validate_non_negative,
    validate_positive,
    validate_range,
)


class TestIsValidEmail:
    @pytest.mark.parametrize(
        "email",
        ["user@example.com", "a.b+c@sub.domain.org", "123@test.io"],
    )
    def test_valid_emails(self, email: str) -> None:
        assert is_valid_email(email) is True

    @pytest.mark.parametrize(
        "email",
        ["not-an-email", "missing@", "@no-local.com", "", "   "],
    )
    def test_invalid_emails(self, email: str) -> None:
        assert is_valid_email(email) is False


class TestIsValidUrl:
    @pytest.mark.parametrize(
        "url",
        ["https://example.com", "http://localhost", "https://sub.domain.org/path?q=1"],
    )
    def test_valid_urls(self, url: str) -> None:
        assert is_valid_url(url) is True

    @pytest.mark.parametrize(
        "url",
        ["not a url", "ftp://", "   ", ""],
    )
    def test_invalid_urls(self, url: str) -> None:
        assert is_valid_url(url) is False


class TestIsValidIpv4:
    @pytest.mark.parametrize(
        "addr",
        ["192.168.1.1", "10.0.0.1", "0.0.0.0", "255.255.255.255"],
    )
    def test_valid_ipv4(self, addr: str) -> None:
        assert is_valid_ipv4(addr) is True

    @pytest.mark.parametrize(
        "addr",
        ["256.0.0.1", "192.168.1", "not.an.ip", "1.2.3.4.5", ""],
    )
    def test_invalid_ipv4(self, addr: str) -> None:
        assert is_valid_ipv4(addr) is False


class TestIsValidPort:
    @pytest.mark.parametrize("port", [1, 80, 443, 8080, 65535])
    def test_valid_ports(self, port: int) -> None:
        assert is_valid_port(port) is True

    @pytest.mark.parametrize("port", [0, -1, 65536, 100000])
    def test_invalid_ports(self, port: int) -> None:
        assert is_valid_port(port) is False


class TestClampToRange:
    def test_value_in_range(self) -> None:
        assert clamp_to_range(5.0, 0.0, 10.0) == pytest.approx(5.0)

    def test_value_below_low(self) -> None:
        assert clamp_to_range(-5.0, 0.0, 10.0) == pytest.approx(0.0)

    def test_value_above_high(self) -> None:
        assert clamp_to_range(15.0, 0.0, 10.0) == pytest.approx(10.0)

    def test_exactly_at_low(self) -> None:
        assert clamp_to_range(0.0, 0.0, 10.0) == pytest.approx(0.0)

    def test_exactly_at_high(self) -> None:
        assert clamp_to_range(10.0, 0.0, 10.0) == pytest.approx(10.0)


class TestValidateRange:
    def test_value_in_range_returns_value(self) -> None:
        assert validate_range(5.0, 0.0, 10.0) == pytest.approx(5.0)

    def test_value_below_raises(self) -> None:
        with pytest.raises(ValueError):
            validate_range(-1.0, 0.0, 10.0)

    def test_value_above_raises(self) -> None:
        with pytest.raises(ValueError):
            validate_range(11.0, 0.0, 10.0)


class TestIsValidPercentageTemperature:
    def test_valid_percentage(self) -> None:
        assert is_valid_percentage(50.0) is True

    def test_zero_pct(self) -> None:
        assert is_valid_percentage(0.0) is True

    def test_100_pct(self) -> None:
        assert is_valid_percentage(100.0) is True

    def test_above_100_invalid(self) -> None:
        assert is_valid_percentage(101.0) is False

    def test_valid_temperature(self) -> None:
        assert is_valid_temperature_c(20.0) is True

    def test_extreme_temperature_invalid(self) -> None:
        # -300°C is below absolute zero
        assert is_valid_temperature_c(-300.0) is False
