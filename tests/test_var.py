import numpy as np
import pytest
from scipy.stats import norm

from varlab import backtests as bt
from varlab import french, models


@pytest.fixture(scope="module")
def garch_data():
    rng = np.random.default_rng(1)
    om, a, b, nu = 1e-6, 0.08, 0.9, 6
    r, s2 = np.empty(8000), om / (1 - a - b)
    for i in range(len(r)):
        r[i] = np.sqrt(s2) * rng.standard_t(nu) * np.sqrt((nu - 2) / nu)
        s2 = om + a * r[i] ** 2 + b * s2
    return r


def test_garch_fit_recovers_parameters(garch_data):
    p = models.fit_garch_t(garch_data[:6000])
    assert p["ok"]
    assert p["alpha"] == pytest.approx(0.08, abs=0.03)
    assert p["beta"] == pytest.approx(0.90, abs=0.04)
    assert 4 < p["nu"] < 10


def test_garch_filter_matches_loop():
    r = np.random.default_rng(0).normal(0, 0.01, 50)
    fast = models.garch_filter(r, 1e-6, 0.1, 0.85, 1e-4)
    s2, slow = 1e-4, [1e-4]
    for x in r:
        s2 = 1e-6 + 0.1 * x ** 2 + 0.85 * s2
        slow.append(s2)
    assert np.allclose(fast, slow)


def test_forecasts_use_only_past_data(garch_data):
    r = garch_data[:3000].copy()
    v1, _ = models.ewma(r, 0.99)
    r[2000] = -0.5                                      # a crash on day 2000…
    v2, _ = models.ewma(r, 0.99)
    assert np.allclose(v1[:2001], v2[:2001], equal_nan=True)  # …cannot change the forecast for day 2000
    assert v2[2001] > v1[2001]
    h1, _ = models.hist_sim(garch_data[:3000], 0.99)
    h2, _ = models.hist_sim(r, 0.99)
    assert np.allclose(h1[:2001], h2[:2001], equal_nan=True)


def test_normal_var_on_iid_normal_data():
    r = np.random.default_rng(3).normal(0, 0.01, 20000)
    v, e = models.normal(r, 0.99)
    assert np.nanmean(v) == pytest.approx(0.01 * norm.ppf(0.99), rel=0.02)
    assert np.nanmean(e) == pytest.approx(0.01 * norm.pdf(norm.ppf(0.99)) / 0.01, rel=0.02)


def test_correct_model_passes_backtests(garch_data):
    vt, et, vf, ef, _ = models.garch_family(garch_data, 0.99, window=2500, refit=250)
    loss = -garch_data[2500:]
    br = loss > vt[2500:]
    assert bt.kupiec(br, 0.99)["p_value"] > 0.01
    assert bt.christoffersen(br, 0.99)["p_value_ind"] > 0.01
    assert bt.acerbi_z2(loss, vt[2500:], et[2500:], 0.99)["verdict"] == "accept"


def test_kupiec_and_traffic_light():
    br = np.zeros(1000, bool)
    br[:10] = True                                      # exactly 1 % breaches
    assert bt.kupiec(br, 0.99)["p_value"] == pytest.approx(1.0)
    br[:40] = True
    assert bt.kupiec(br, 0.99)["p_value"] < 1e-6
    tl = bt.traffic_light(br)
    assert (tl["years"], tl["red"]) == (4, 1)           # 40 breaches all in the first 250 days


def test_christoffersen_detects_clustering():
    br = np.zeros(5000, bool)
    for s in range(100, 5000, 500):
        br[s:s + 5] = True                              # breaches come in runs of five
    assert bt.christoffersen(br, 0.99)["p_value_ind"] < 1e-6


def test_z2_sign():
    loss = np.r_[np.full(99, -0.01), 0.05]
    var, es = np.full(100, 0.02), np.full(100, 0.025)
    assert bt.acerbi_z2(loss, var, es, 0.99)["z2"] < 0    # realised tail loss 5 % > forecast 2.5 %


def test_french_parser_daily():
    txt = "Intro, with a comma\n\n,Mkt-RF,SMB,HML,RF\n19260701,0.10,-0.25,-0.27,0.01\n19260702,0.45,-0.33,-0.06,0.01\n\n"
    df = french.parse_first_table(txt)
    assert list(df.columns) == ["Mkt-RF", "SMB", "HML", "RF"] and len(df) == 2
