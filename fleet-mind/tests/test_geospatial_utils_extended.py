"""Extended tests for fleet-mind geospatial utility functions."""

from __future__ import annotations

import math

import pytest

from app.geospatial_utils import (
    EARTH_RADIUS_KM,
    Coordinate,
    bearing_degrees,
    bounding_box,
    haversine_km,
    midpoint,
    route_distance_km,
)


class TestHaversineKm:
    def test_same_point_zero_distance(self):
        a = Coordinate(0.0, 0.0)
        assert haversine_km(a, a) == pytest.approx(0.0, abs=1e-6)

    def test_known_distance_equator(self):
        a = Coordinate(0.0, 0.0)
        b = Coordinate(0.0, 1.0)
        result = haversine_km(a, b)
        assert 110.0 < result < 112.0

    def test_symmetry(self):
        a = Coordinate(51.5, -0.1)
        b = Coordinate(48.8, 2.3)
        assert haversine_km(a, b) == pytest.approx(haversine_km(b, a))

    def test_north_south(self):
        a = Coordinate(0.0, 0.0)
        b = Coordinate(1.0, 0.0)
        result = haversine_km(a, b)
        expected = 2 * EARTH_RADIUS_KM * math.asin(math.sin(math.radians(0.5)))
        assert result == pytest.approx(expected, rel=1e-6)

    def test_returns_float(self):
        result = haversine_km(Coordinate(0, 0), Coordinate(1, 1))
        assert isinstance(result, float)


class TestRouteDistanceKm:
    def test_empty_returns_zero(self):
        assert route_distance_km([]) == 0.0

    def test_single_point_returns_zero(self):
        assert route_distance_km([Coordinate(0.0, 0.0)]) == 0.0

    def test_two_points(self):
        a = Coordinate(0.0, 0.0)
        b = Coordinate(0.0, 1.0)
        assert route_distance_km([a, b]) == pytest.approx(haversine_km(a, b))

    def test_three_points_sum(self):
        a = Coordinate(0.0, 0.0)
        b = Coordinate(0.0, 1.0)
        c = Coordinate(0.0, 2.0)
        result = route_distance_km([a, b, c])
        expected = haversine_km(a, b) + haversine_km(b, c)
        assert result == pytest.approx(expected)


class TestBearingDegrees:
    def test_north_bearing(self):
        a = Coordinate(0.0, 0.0)
        b = Coordinate(1.0, 0.0)
        result = bearing_degrees(a, b)
        assert result == pytest.approx(0.0, abs=1.0)

    def test_east_bearing(self):
        a = Coordinate(0.0, 0.0)
        b = Coordinate(0.0, 1.0)
        result = bearing_degrees(a, b)
        assert result == pytest.approx(90.0, abs=1.0)

    def test_result_in_0_360(self):
        a = Coordinate(51.5, -0.1)
        b = Coordinate(48.8, 2.3)
        result = bearing_degrees(a, b)
        assert 0.0 <= result < 360.0

    def test_returns_float(self):
        result = bearing_degrees(Coordinate(0, 0), Coordinate(1, 1))
        assert isinstance(result, float)


class TestMidpoint:
    def test_same_point(self):
        a = Coordinate(0.0, 0.0)
        mid = midpoint(a, a)
        assert mid.lat == pytest.approx(0.0, abs=1e-6)
        assert mid.lon == pytest.approx(0.0, abs=1e-6)

    def test_equatorial_midpoint(self):
        a = Coordinate(0.0, 0.0)
        b = Coordinate(0.0, 10.0)
        mid = midpoint(a, b)
        assert mid.lat == pytest.approx(0.0, abs=1e-6)
        assert mid.lon == pytest.approx(5.0, abs=0.1)

    def test_returns_coordinate(self):
        result = midpoint(Coordinate(0, 0), Coordinate(1, 1))
        assert isinstance(result, Coordinate)


class TestBoundingBox:
    def test_empty_returns_zeros(self):
        result = bounding_box([])
        assert result == {"min_lat": 0.0, "max_lat": 0.0, "min_lon": 0.0, "max_lon": 0.0}

    def test_single_point(self):
        c = Coordinate(10.0, 20.0)
        result = bounding_box([c])
        assert result["min_lat"] == 10.0
        assert result["max_lat"] == 10.0

    def test_multiple_points(self):
        coords = [Coordinate(0.0, 0.0), Coordinate(10.0, 20.0), Coordinate(5.0, -5.0)]
        result = bounding_box(coords)
        assert result["min_lat"] == 0.0
        assert result["max_lat"] == 10.0
        assert result["min_lon"] == -5.0
        assert result["max_lon"] == 20.0

    def test_has_all_keys(self):
        result = bounding_box([Coordinate(1.0, 2.0)])
        assert set(result.keys()) == {"min_lat", "max_lat", "min_lon", "max_lon"}
