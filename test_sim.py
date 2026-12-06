"""
Tests for sim.py.  Run with:   python -m pytest -q

Three layers:
  1. unit tests of the vectorised helpers (rank/cumsum, water-filling, buckets)
  2. invariants that must hold for ANY configuration (accounting, conservation, determinism)
  3. behavioural checks that the model reproduces qualitative facts we know must be true
     (e.g. a per-IP limit stops a few loud bots but not a rotating-proxy attacker)
"""
import math

import numpy as np
import pytest

from sim import (Bucket, Config, DEFENSE_NAMES, SCENARIOS, fair_keep_mask,
                 group_rank_cum, run_simulation, waterfill_level)

FAST = dict(duration=150.0, attack_start=40.0)          # shorter runs keep the suite quick


# ---------------------------------------------------------------- unit tests
def test_group_rank_cum():
    keys = np.array([2, 1, 2, 2, 1, 3])
    vals = np.array([10, 1, 20, 30, 2, 5.0])
    rank, cum = group_rank_cum(keys, vals)
    assert rank.tolist() == [0, 0, 1, 2, 1, 0]
    assert cum.tolist() == [10, 1, 30, 60, 3, 5]


def test_group_rank_cum_empty():
    rank, cum = group_rank_cum(np.zeros(0, dtype=np.int64), np.zeros(0))
    assert rank.size == 0 and cum.size == 0


def test_waterfill_basic():
    assert waterfill_level(np.array([1.0, 2.0, 3.0]), 10.0) == math.inf     # everything fits
    lvl = waterfill_level(np.array([1.0, 5.0, 5.0, 100.0]), 12.0)
    # 1 + 3*L = 12  ->  L = 11/3
    assert lvl == pytest.approx(11 / 3)
    assert np.minimum(np.array([1.0, 5.0, 5.0, 100.0]), lvl).sum() == pytest.approx(12.0)


def test_waterfill_weighted():
    d = np.array([100.0, 100.0, 5.0])
    w = np.array([3.0, 1.0, 1.0])
    lvl = waterfill_level(d, 40.0, w)
    # the small account (5) is satisfied; remaining 35 split 3:1 -> 26.25 / 8.75
    assert lvl == pytest.approx(8.75)
    assert np.minimum(d, w * lvl).sum() == pytest.approx(40.0)


def test_waterfill_random_property():
    rng = np.random.default_rng(0)
    for _ in range(50):
        d = rng.exponential(10, size=rng.integers(1, 40))
        total = d.sum() * rng.uniform(0.1, 0.95)
        lvl = waterfill_level(d, total)
        assert np.minimum(d, lvl).sum() == pytest.approx(total, rel=1e-9)


def test_request_bucket_never_exceeds_burst_plus_refill():
    b = Bucket(rate=np.full(3, 0.5), burst=np.full(3, 4.0))
    admitted = 0
    ticks = 100
    for _ in range(ticks):
        b.refill(1.0)
        keys = np.zeros(20, dtype=np.int64)                  # 20 requests/tick from key 0
        admitted += int(b.admit_requests(keys).sum())
    # burst at start + refill each tick (the very first refill is a no-op since level==burst)
    assert admitted <= 4 + 0.5 * ticks + 1e-6
    assert admitted >= 0.5 * (ticks - 1)                     # and it does use what it is given


def test_token_bucket_admits_prefix_only():
    b = Bucket(rate=np.array([0.0]), burst=np.array([100.0]))
    keys = np.zeros(4, dtype=np.int64)
    cost = np.array([40.0, 50.0, 20.0, 5.0])
    ok = b.admit_tokens(keys, cost)
    # cumulative cost 40, 90, 110, 115 -> only the first two fit; once one is refused the rest are too
    assert ok.tolist() == [True, True, False, False]
    assert b.level[0] == pytest.approx(10.0)


def test_fair_keep_mask_pushes_out_heaviest_account():
    acct = np.array([1] * 10 + [2] * 2 + [3] * 2)
    keep = fair_keep_mask(acct, 8)
    assert keep.sum() == 8
    kept = np.bincount(acct[keep], minlength=4)
    assert kept[2] == 2 and kept[3] == 2                      # small accounts untouched
    assert kept[1] == 4


# ---------------------------------------------------------------- config checks
def test_config_validation():
    with pytest.raises(ValueError):
        run_simulation(Config(scenario="nope"))
    with pytest.raises(ValueError):
        run_simulation(Config(defenses=("magic",)))
    with pytest.raises(ValueError):
        run_simulation(Config(tenant_users=10_000))


# ---------------------------------------------------------------- invariants
@pytest.mark.parametrize("scenario", SCENARIOS)
@pytest.mark.parametrize("defenses", [(), ("ip_limit",), ("acct_budget", "fair_queue"), DEFENSE_NAMES])
def test_every_request_is_accounted_for(scenario, defenses):
    r = run_simulation(Config(scenario=scenario, defenses=defenses, attack_ratio=0.5, seed=3, **FAST))
    assert r["unresolved_legit"] == 0
    assert 0.0 <= r["legit_success"] <= 1.0


@pytest.mark.parametrize("defenses", [(), ("fair_queue",), ("acct_limit", "output_cap")])
def test_capacity_is_never_exceeded(defenses):
    r = run_simulation(Config(scenario="proxy_many_accounts", defenses=defenses,
                              attack_ratio=2.0, cost_multiplier=30, seed=4, **FAST))
    assert r["utilization"] <= 1.0 + 1e-9


def test_determinism_and_seed_sensitivity():
    cfg = Config(scenario="fixed_botnet", attack_ratio=0.5, seed=11, **FAST)
    a, b = run_simulation(cfg), run_simulation(cfg)
    assert a == b
    c = run_simulation(cfg.with_(seed=12))
    assert c["legit_success"] != a["legit_success"] or c["p95_latency"] != a["p95_latency"]


# ---------------------------------------------------------------- behaviour
def test_baseline_without_attack_is_healthy_and_calibrated():
    r = run_simulation(Config(seed=1, **FAST))
    assert r["legit_success"] > 0.99
    assert r["utilization"] == pytest.approx(0.5, abs=0.06)  # capacity was calibrated to 50 %
    assert r["attacker_token_share"] == 0.0
    assert r["n_attack_requests"] == 0


def test_latency_grows_with_utilization():
    lat = [run_simulation(Config(utilization=u, seed=2, **FAST))["p95_latency"] for u in (0.3, 0.6, 0.9)]
    assert lat[0] <= lat[1] <= lat[2]


def test_undefended_service_degrades_as_attack_grows():
    ok = [run_simulation(Config(attack_ratio=x, cost_multiplier=10, seed=5, **FAST))["legit_success"]
          for x in (0.0, 0.25, 0.5, 2.0)]
    assert ok[0] > ok[1] > ok[2] > ok[3]
    assert ok[0] > 0.99 and ok[3] < 0.5


def test_cost_amplification_hurts_more_at_same_request_rate():
    ok = [run_simulation(Config(attack_ratio=0.25, cost_multiplier=m, seed=6, **FAST))["legit_success"]
          for m in (1, 10, 30)]
    assert ok[0] > ok[1] > ok[2]
    # request volume is only a quarter of legitimate traffic, yet damage is severe at 30x
    assert ok[0] > 0.95 and ok[2] < 0.5


def test_per_ip_limit_stops_loud_bots_but_not_rotating_proxies():
    loud = dict(attack_ratio=1.0, cost_multiplier=10, seed=7, **FAST)
    few_bots = Config(scenario="fixed_botnet", n_bots=10, **loud)
    base = run_simulation(few_bots)["legit_success"]
    with_limit = run_simulation(few_bots.with_(defenses=("ip_limit",)))["legit_success"]
    assert with_limit > base + 0.4                           # 10 bots at 2.5 req/s each are throttled

    proxy = Config(scenario="proxy_many_accounts", **loud)
    base_p = run_simulation(proxy)["legit_success"]
    lim_p = run_simulation(proxy.with_(defenses=("ip_limit",)))["legit_success"]
    assert abs(lim_p - base_p) < 0.1                         # per-IP limit is blind to IP rotation


def test_request_limits_do_not_bound_token_load_but_token_budgets_do():
    cfg = Config(scenario="proxy_few_accounts", attack_ratio=0.5, cost_multiplier=10, seed=8, **FAST)
    by_req = run_simulation(cfg.with_(defenses=("acct_limit",)))
    by_tok = run_simulation(cfg.with_(defenses=("acct_budget",)))
    assert by_tok["attacker_token_share"] < by_req["attacker_token_share"]
    assert by_tok["legit_success"] > by_req["legit_success"]


def test_fair_queue_protects_against_few_accounts_but_not_many_sybils():
    base = dict(attack_ratio=0.5, cost_multiplier=10, seed=9, defenses=("fair_queue",), **FAST)
    few = run_simulation(Config(scenario="proxy_few_accounts", **base))["legit_success"]
    mid = run_simulation(Config(scenario="proxy_many_accounts", attacker_accounts_many=1000, **base))["legit_success"]
    many = run_simulation(Config(scenario="proxy_many_accounts", attacker_accounts_many=5000, **base))["legit_success"]
    assert few > 0.95
    assert few > mid > many                                  # cheaper identities -> weaker fairness
    assert many < few - 0.2


def test_stolen_key_starves_the_victim_tenant_even_with_account_defenses():
    cfg = Config(scenario="stolen_key", attack_ratio=0.5, cost_multiplier=10, seed=10,
                 defenses=("acct_budget", "fair_queue"), **FAST)
    r = run_simulation(cfg)
    assert r["other_success"] > 0.95                         # everyone else is protected...
    assert r["tenant_success"] < 0.5                         # ...but the victim's own quota is drained


def test_output_cap_reduces_attacker_share():
    cfg = Config(scenario="proxy_many_accounts", attack_ratio=0.5, cost_multiplier=10, seed=13, **FAST)
    a = run_simulation(cfg)["attacker_token_share"]
    b = run_simulation(cfg.with_(defenses=("output_cap",)))["attacker_token_share"]
    assert b < a


def test_defenses_cost_legit_users_little_when_there_is_no_attack():
    r = run_simulation(Config(defenses=DEFENSE_NAMES, seed=14, **FAST))
    assert r["legit_success"] > 0.97


def test_truncation_metric():
    base = Config(seed=15, **FAST)
    off = run_simulation(base)
    assert off["legit_truncated_rate"] == 0.0 and off["legit_token_loss_share"] == 0.0
    on = run_simulation(base.with_(defenses=("output_cap",)))
    # P(min(LogNormal, 4096) > 1500) is about 2 % for the default distribution
    assert 0.01 < on["legit_truncated_rate"] < 0.04
    assert 0.0 < on["legit_token_loss_share"] < on["legit_truncated_rate"] + 0.05
    assert on["unresolved_legit"] == 0          # the extra counter must not disturb accounting
    tighter = run_simulation(base.with_(defenses=("output_cap",), output_cap=800.0))
    assert tighter["legit_truncated_rate"] > on["legit_truncated_rate"]
    