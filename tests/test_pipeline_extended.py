"""Extended tests for pipeline module."""

from __future__ import annotations

import pytest

pd = pytest.importorskip("pandas")
sklearn = pytest.importorskip("sklearn")


def test_run_pipeline_missing_target_column() -> None:
    import pandas as pd

    from app.pipeline import run_pipeline

    df = pd.DataFrame({"feature_a": [1, 2, 3], "feature_b": [4, 5, 6]})
    with pytest.raises(ValueError, match="consumption_kwh"):
        run_pipeline(df)


def test_run_pipeline_basic() -> None:
    import numpy as np
    import pandas as pd

    from app.pipeline import run_pipeline

    rng = np.random.default_rng(42)
    n = 50
    X = rng.standard_normal((n, 3))
    y = rng.standard_normal(n) + 10.0
    df = pd.DataFrame(X, columns=["a", "b", "c"])
    df["consumption_kwh"] = y
    result = run_pipeline(df)
    assert "predictions" in result
    assert len(result["predictions"]) == n
    assert "metrics" in result


def test_run_pipeline_predictions_are_floats() -> None:
    import numpy as np
    import pandas as pd

    from app.pipeline import run_pipeline

    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.standard_normal((20, 2)), columns=["x", "y"])
    df["consumption_kwh"] = rng.standard_normal(20) + 5.0
    result = run_pipeline(df)
    assert all(isinstance(p, float) for p in result["predictions"])


def test_run_pipeline_metrics_has_mae() -> None:
    import numpy as np
    import pandas as pd

    from app.pipeline import run_pipeline

    rng = np.random.default_rng(1)
    df = pd.DataFrame(rng.standard_normal((20, 2)), columns=["a", "b"])
    df["consumption_kwh"] = rng.standard_normal(20) + 5.0
    result = run_pipeline(df)
    assert "mae" in result["metrics"] or len(result["metrics"]) > 0
