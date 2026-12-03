"""Extended tests for fleet-mind app/geospatial_utils.py."""

from __future__ import annotations

import math

import pytest

from app.geospatial_utils import (
    Coordinate,
    bearing_degrees,
    bounding_box,
    haversine_km,
    midpoint,
    route_distance_km,
)


class TestHaversineKmExtended:
    def test_polar_coordinates(self) -> None:
        north = Coordinate(90.0, 0.0)
        equator = Coordinate(0.0, 0.0)
        dist = haversine_km(north, equator)
        assert dist == pytest.approx(math.pi / 2 * 6371.0, rel=0.01)

    def test_known_nyc_to_london(self) -> None:
        nyc = Coordinate(40.7128, -74.0060)
        london = Coordinate(51.5074, -0.1278)
        dist = haversine_km(nyc, london)
        assert 5500 < dist < 5600

    def test_small_distance_positive(self) -> None:
        a = Coordinate(48.8566, 2.3522)
        b = Coordinate(48.8567, 2.3523)
        dist = haversine_km(a, b)
        assert dist > 0.0

    def test_triangle_inequality(self) -> None:
        a = Coordinate(0.0, 0.0)
        b = Coordinate(0.0, 10.0)
        c = Coordinate(10.0, 5.0)
        assert haversine_km(a, c) <= haversine_km(a, b) + haversine_km(b, c) + 0.001

    @pytest.mark.parametrize(
        ("lat", "lon"),
        [(0.0, 0.0), (45.0, 90.0), (-33.8, 151.2)],
    )
    def test_zero_distance_to_self(self, lat: float, lon: float) -> None:
        c = Coordinate(lat, lon)
        assert haversine_km(c, c) == pytest.approx(0.0, abs=0.001)


class TestRouteDistanceKmExtended:
    def test_route_sum_of_legs(self) -> None:
        a = Coordinate(51.5074, -0.1278)
        b = Coordinate(48.8566, 2.3522)
        c = Coordinate(52.3676, 4.9041)
        total = route_distance_km([a, b, c])
        leg1 = haversine_km(a, b)
        leg2 = haversine_km(b, c)
        assert total == pytest.approx(leg1 + leg2, rel=1e-6)

    def test_longer_route_farther(self) -> None:
        a = Coordinate(0.0, 0.0)
        b = Coordinate(0.0, 5.0)
        c = Coordinate(0.0, 10.0)
        short = route_distance_km([a, b])
        long = route_distance_km([a, b, c])
        assert long > short

    def test_two_identical_points_zero(self) -> None:
        a = Coordinate(10.0, 20.0)
        assert route_distance_km([a, a]) == pytest.approx(0.0, abs=0.001)


class TestBearingDegreesExtended:
    def test_south_bearing(self) -> None:
        a = Coordinate(10.0, 0.0)
        b = Coordinate(0.0, 0.0)
        bearing = bearing_degrees(a, b)
        assert bearing == pytest.approx(180.0, abs=1.0)

    def test_west_bearing(self) -> None:
        a = Coordinate(0.0, 10.0)
        b = Coordinate(0.0, 0.0)
        bearing = bearing_degrees(a, b)
        assert bearing == pytest.approx(270.0, abs=1.0)

    def test_always_non_negative(self) -> None:
        pairs = [
            (Coordinate(0.0, 0.0), Coordinate(-10.0, -10.0)),
            (Coordinate(50.0, 10.0), Coordinate(40.0, -10.0)),
        ]
        for a, b in pairs:
            assert bearing_degrees(a, b) >= 0.0

    def test_always_less_than_360(self) -> None:
        pairs = [
            (Coordinate(0.0, 0.0), Coordinate(0.0, 1.0)),
            (Coordinate(10.0, 10.0), Coordinate(-10.0, -10.0)),
        ]
        for a, b in pairs:
            assert bearing_degrees(a, b) < 360.0


class TestMidpointExtended:
    def test_midpoint_is_coordinate(self) -> None:
        a = Coordinate(0.0, 0.0)
        b = Coordinate(10.0, 10.0)
        mid = midpoint(a, b)
        assert isinstance(mid, Coordinate)

    def test_midpoint_between_same_points(self) -> None:
        a = Coordinate(45.0, 90.0)
        mid = midpoint(a, a)
        assert mid.lat == pytest.approx(a.lat, abs=0.01)
        assert mid.lon == pytest.approx(a.lon, abs=0.01)

    def test_midpoint_closer_to_both_than_total(self) -> None:
        a = Coordinate(0.0, 0.0)
        b = Coordinate(0.0, 20.0)
        mid = midpoint(a, b)
        d_a_mid = haversine_km(a, mid)
        d_b_mid = haversine_km(b, mid)
        total = haversine_km(a, b)
        assert d_a_mid + d_b_mid == pytest.approx(total, rel=0.01)


class TestBoundingBoxExtended:
    def test_all_keys_present(self) -> None:
        bb = bounding_box([Coordinate(10.0, 20.0)])
        for key in ("min_lat", "max_lat", "min_lon", "max_lon"):
            assert key in bb

    def test_multiple_points_correct_extremes(self) -> None:
        coords = [
            Coordinate(10.0, 20.0),
            Coordinate(-5.0, 40.0),
            Coordinate(25.0, -10.0),
        ]
        bb = bounding_box(coords)
        assert bb["min_lat"] == pytest.approx(-5.0)
        assert bb["max_lat"] == pytest.approx(25.0)
        assert bb["min_lon"] == pytest.approx(-10.0)
        assert bb["max_lon"] == pytest.approx(40.0)

    def test_empty_bounding_box_all_zeros(self) -> None:
        bb = bounding_box([])
        assert all(v == 0.0 for v in bb.values())
