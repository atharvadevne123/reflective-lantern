"""Extended tests for app.geo_utils."""
from __future__ import annotations

import pytest
from app.geo_utils import (
    Coordinate,
    haversine,
    haversine_distance,
    bounding_box_of,
    nearest_neighbor,
    midpoint,
    bearing,
    within_radius,
    distance_km,
    coordinate_to_dms,
    dms_to_decimal,
    format_coordinate,
)


class TestCoordinate:
    def test_valid(self):
        c = Coordinate(51.5074, -0.1278)
        assert c.lat == 51.5074
        assert c.lon == -0.1278

    def test_invalid_lat_raises(self):
        with pytest.raises(ValueError):
            Coordinate(91.0, 0.0)

    def test_invalid_lon_raises(self):
        with pytest.raises(ValueError):
            Coordinate(0.0, 181.0)

    def test_poles_valid(self):
        Coordinate(90.0, 0.0)
        Coordinate(-90.0, 0.0)


class TestHaversine:
    def test_same_point_zero(self):
        c = Coordinate(0.0, 0.0)
        assert haversine(c, c) == pytest.approx(0.0)

    def test_known_distance(self):
        london = Coordinate(51.5074, -0.1278)
        paris = Coordinate(48.8566, 2.3522)
        dist = haversine(london, paris)
        assert 330.0 < dist < 350.0

    def test_symmetry(self):
        a = Coordinate(10.0, 20.0)
        b = Coordinate(30.0, 40.0)
        assert haversine(a, b) == pytest.approx(haversine(b, a))


class TestHaversineDistance:
    def test_tuple_interface(self):
        result = haversine_distance((0.0, 0.0), (0.0, 1.0))
        assert result > 100.0

    def test_matches_haversine(self):
        a = (51.5074, -0.1278)
        b = (48.8566, 2.3522)
        c1 = Coordinate(*a)
        c2 = Coordinate(*b)
        assert haversine_distance(a, b) == pytest.approx(haversine(c1, c2))


class TestBoundingBox:
    def test_basic(self):
        coords = [Coordinate(0.0, 0.0), Coordinate(10.0, 10.0), Coordinate(5.0, -5.0)]
        bb = bounding_box_of(coords)
        assert bb.min_lat == pytest.approx(0.0)
        assert bb.max_lat == pytest.approx(10.0)
        assert bb.min_lon == pytest.approx(-5.0)
        assert bb.max_lon == pytest.approx(10.0)

    def test_single_point(self):
        bb = bounding_box_of([Coordinate(1.0, 2.0)])
        assert bb.min_lat == bb.max_lat == pytest.approx(1.0)


class TestNearestNeighbor:
    def test_basic(self):
        query = Coordinate(0.0, 0.0)
        candidates = [Coordinate(1.0, 0.0), Coordinate(10.0, 0.0)]
        result = nearest_neighbor(query, candidates)
        assert result.lat == pytest.approx(1.0)

    def test_exact_match(self):
        c = Coordinate(5.0, 5.0)
        result = nearest_neighbor(c, [c, Coordinate(20.0, 20.0)])
        assert result.lat == pytest.approx(5.0)


class TestMidpoint:
    def test_equator(self):
        a = Coordinate(0.0, 0.0)
        b = Coordinate(0.0, 10.0)
        m = midpoint(a, b)
        assert abs(m.lon - 5.0) < 0.01

    def test_symmetry(self):
        a = Coordinate(10.0, 20.0)
        b = Coordinate(30.0, 40.0)
        m1 = midpoint(a, b)
        m2 = midpoint(b, a)
        assert m1.lat == pytest.approx(m2.lat, abs=0.001)
        assert m1.lon == pytest.approx(m2.lon, abs=0.001)


class TestBearing:
    def test_due_east(self):
        a = Coordinate(0.0, 0.0)
        b = Coordinate(0.0, 1.0)
        b_deg = bearing(a, b)
        assert abs(b_deg - 90.0) < 2.0

    def test_range_zero_to_360(self):
        a = Coordinate(10.0, 10.0)
        b = Coordinate(20.0, 20.0)
        b_deg = bearing(a, b)
        assert 0.0 <= b_deg <= 360.0


class TestWithinRadius:
    def test_inside(self):
        center = Coordinate(0.0, 0.0)
        point = Coordinate(0.0, 0.5)
        result = within_radius(center, 100.0, [point])
        assert len(result) == 1

    def test_outside(self):
        center = Coordinate(0.0, 0.0)
        point = Coordinate(0.0, 10.0)
        result = within_radius(center, 10.0, [point])
        assert len(result) == 0


class TestCoordinateToDms:
    def test_positive(self):
        d, m, s = coordinate_to_dms(1.5)
        assert d == 1
        assert m == 30
        assert abs(s) < 1.0

    def test_zero(self):
        d, m, s = coordinate_to_dms(0.0)
        assert d == 0
        assert m == 0
        assert s == pytest.approx(0.0)


class TestDmsToDecimal:
    def test_basic(self):
        result = dms_to_decimal(1, 30, 0.0)
        assert result == pytest.approx(1.5)

    def test_negative(self):
        result = dms_to_decimal(1, 30, 0.0, negative=True)
        assert result == pytest.approx(-1.5)


class TestFormatCoordinate:
    def test_format(self):
        c = Coordinate(51.5074, -0.1278)
        s = format_coordinate(c)
        assert "51" in s
        assert "0.1278" in s
