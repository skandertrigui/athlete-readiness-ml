import numpy as np
import pandas as pd

from src.features import add_targets
from src.performance_index import expanding_z, sweet_spot


def _toy(n=40, onset_days=(20,)):
    df = pd.DataFrame({"participant_id": "p01", "date": pd.date_range("2020-01-01", periods=n),
                       "injury_onset": 0, "pi": np.arange(n, dtype=float)})
    for d in onset_days:
        df.loc[d, "injury_onset"] = 1
    return df


def test_injury_window_looks_only_forward():
    out = add_targets(_toy(), horizon=7)
    assert out.loc[13, "injury_next"] == 1   # fenêtre 14 à 20
    assert out.loc[12, "injury_next"] == 0
    assert out.loc[20, "injury_next"] == 0   # le jour même n'est pas dans la fenêtre
    assert out["injury_next"].iloc[-7:].isna().all()


def test_next_day_index_target():
    out = add_targets(_toy(), horizon=7)
    assert out.loc[5, "pi_next"] == 6.0


def test_expanding_z_is_causal():
    s = pd.Series(np.random.RandomState(0).randn(60))
    z1 = expanding_z(s)
    s2 = s.copy()
    s2.iloc[40:] += 100
    z2 = expanding_z(s2)
    pd.testing.assert_series_equal(z1.iloc[:40], z2.iloc[:40])


def test_sweet_spot_shape():
    v = sweet_spot([0.5, 0.8, 1.0, 1.3, 2.0, np.nan])
    assert list(v[:5]) == [0.0, 1.0, 1.0, 1.0, 0.0]
    assert np.isnan(v[5])