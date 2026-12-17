"""Extended tests for app.experiment_tracker – assignment, registry, edge cases."""

from __future__ import annotations

import pytest

from app.experiment_tracker import Experiment, ExperimentRegistry, Variant


def _make_experiment(name: str = "test_exp", n_variants: int = 2) -> Experiment:
    variants = [Variant(name=f"v{i}", weight=1.0) for i in range(n_variants)]
    return Experiment(name=name, variants=variants)


class TestExperimentAssignment:
    def test_assignment_deterministic(self) -> None:
        exp = _make_experiment()
        result1 = exp.assign("user-42")
        result2 = exp.assign("user-42")
        assert result1.variant == result2.variant

    def test_different_entities_may_differ(self) -> None:
        exp = _make_experiment()
        variants = {exp.assign(f"user-{i}").variant for i in range(100)}
        assert len(variants) > 1

    def test_disabled_experiment_always_first_variant(self) -> None:
        exp = Experiment(
            name="disabled",
            variants=[Variant("control", 1.0), Variant("treatment", 1.0)],
            enabled=False,
        )
        for uid in [f"u{i}" for i in range(20)]:
            result = exp.assign(uid)
            assert result.variant == "control"

    def test_no_variants_raises(self) -> None:
        with pytest.raises(ValueError):
            Experiment(name="bad", variants=[])

    def test_total_assignments_increments(self) -> None:
        exp = _make_experiment()
        for i in range(5):
            exp.assign(f"user-{i}")
        assert exp.total_assignments() == 5

    def test_reset_counts_zeroes_distribution(self) -> None:
        exp = _make_experiment()
        for i in range(10):
            exp.assign(f"user-{i}")
        exp.reset_counts()
        assert exp.total_assignments() == 0

    def test_assignment_distribution_sums_to_total(self) -> None:
        exp = _make_experiment()
        for i in range(20):
            exp.assign(f"entity-{i}")
        dist = exp.assignment_distribution()
        assert sum(dist.values()) == 20


class TestExperimentRegistry:
    def test_register_and_get(self) -> None:
        reg = ExperimentRegistry()
        exp = _make_experiment("my_exp")
        reg.register(exp)
        assert reg.get("my_exp") is exp

    def test_get_unknown_returns_none(self) -> None:
        reg = ExperimentRegistry()
        assert reg.get("nonexistent") is None

    def test_register_duplicate_raises(self) -> None:
        reg = ExperimentRegistry()
        exp = _make_experiment("dup")
        reg.register(exp)
        with pytest.raises((ValueError, KeyError)):
            reg.register(_make_experiment("dup"))

    def test_list_experiments(self) -> None:
        reg = ExperimentRegistry()
        for i in range(3):
            reg.register(_make_experiment(f"exp_{i}"))
        names = reg.list_experiments()
        assert len(names) == 3
        assert "exp_0" in names

    @pytest.mark.parametrize("n", [1, 5])
    def test_assign_via_registry(self, n: int) -> None:
        reg = ExperimentRegistry()
        for i in range(n):
            reg.register(_make_experiment(f"e{i}"))
        for i in range(n):
            result = reg.assign(f"e{i}", "user-1")
            assert result is not None
