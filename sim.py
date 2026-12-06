"""
sim.py - Time-stepped simulator of an LLM inference service under a botnet-style
request flood, with pluggable defenses.

PURPOSE
    Research / coursework model for the question "can botnets exhaust AI inference
    compute more cheaply than they exhaust traditional servers, and which defenses
    survive which kinds of attacker?"  It is an ABSTRACT load model: it contains no
    networking code, makes no network calls and cannot be pointed at a real service.

MODEL IN ONE PARAGRAPH
    Time advances in ticks of `dt` seconds.  The service has a fixed token budget
    K tokens/second.  Every request has a cost in tokens.  Requests wait in a bounded
    queue and are served either first-come-first-served or by a max-min token-fair
    scheduler, weighted by account tier (a tick-level approximation of the Virtual Token
    Counter idea from Sheng et al., OSDI '24).  Legitimate users arrive as Poisson processes.  The
    attacker sends requests whose cost is `cost_multiplier` times a normal request
    and presents identities (IP address, account) according to a chosen scenario.
    Defenses are admission-control filters (token buckets per IP / per account, in
    requests or in tokens), an output-length cap, and a fair scheduler.

KEY SIMPLIFICATIONS (state these in your report)
    * The GPU is a single token-rate budget; there is no batching/KV-cache model.
    * Latency resolution is one tick (dt); a request arriving in tick k can first be
      served in tick k+1.
    * Token buckets refill once per tick and admit a prefix of each tick's arrivals.
    * Attack requests have the same base-size distribution as legitimate ones,
      multiplied by `cost_multiplier` (the "sponge / overthink" amplification).
    * All parameters are synthetic.  Results are relative (capacity is calibrated to a
      target utilization), not predictions about any real provider.

PUBLIC API
    Config                 dataclass of all parameters
    run_simulation(cfg)    -> dict of metrics (and optional time series)
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Dict, Optional, Tuple

import numpy as np

SCENARIOS = ("fixed_botnet", "proxy_few_accounts", "proxy_many_accounts", "stolen_key")
DEFENSE_NAMES = ("ip_limit", "acct_limit", "acct_budget", "fair_queue", "output_cap")


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Config:
    # ---- time ------------------------------------------------------------
    duration: float = 300.0          # seconds of arrivals
    attack_start: float = 60.0       # attack begins here; metrics measured on [attack_start, duration)
    dt: float = 1.0                  # tick length in seconds
    request_timeout: float = 30.0    # clients give up after this long

    # ---- legitimate population -------------------------------------------
    n_users: int = 500
    user_rate: float = 0.05          # requests/second per user
    legit_mean_cost: float = 400.0   # mean tokens per request (input + output), before capping
    legit_cost_sigma: float = 0.8    # lognormal shape
    legit_max_cost: float = 4096.0   # hard cap on a normal request
    users_per_ip: float = 5.0        # >1 models NAT / shared addresses
    tenant_users: int = 10           # users that share ONE organisation account (victim tenant)
    utilization: float = 0.5         # legit offered load / capacity (sets K)
    queue_limit: int = 500           # max requests waiting

    # ---- attacker --------------------------------------------------------
    scenario: str = "fixed_botnet"
    attack_ratio: float = 0.0        # attacker requests/s as a multiple of legit requests/s (0 = no attack)
    cost_multiplier: float = 10.0    # attack request cost vs a normal request
    n_bots: int = 1000               # fixed_botnet: number of bots (each has its own IP and account)
    proxy_pool: int = 100_000        # proxy scenarios: size of the rotating IP pool
    attacker_accounts_few: int = 20
    attacker_accounts_many: int = 2000

    # ---- defenses --------------------------------------------------------
    defenses: Tuple[str, ...] = ()
    ip_rate: float = 0.5             # requests/s refilled per IP bucket
    ip_burst: float = 5.0
    acct_rate: float = 0.2           # requests/s refilled per account bucket
    acct_burst: float = 5.0
    acct_token_rate: float = 100.0   # tokens/s refilled per account token budget
    acct_token_burst: float = 12000.0  # NOTE: a request costing more than the burst can NEVER be admitted,
                                       # so a small burst silently acts as a per-request size cap
    tenant_limit_mult: float = 10.0  # the org account gets this multiple of every per-account limit
    output_cap: float = 1500.0       # max tokens per request when "output_cap" is enabled

    seed: int = 0

    # ------------------------------------------------------------------ #
    def validate(self) -> None:
        if self.scenario not in SCENARIOS:
            raise ValueError(f"scenario must be one of {SCENARIOS}, got {self.scenario!r}")
        bad = [d for d in self.defenses if d not in DEFENSE_NAMES]
        if bad:
            raise ValueError(f"unknown defenses {bad}; valid: {DEFENSE_NAMES}")
        if not 0 < self.utilization:
            raise ValueError("utilization must be > 0")
        if self.tenant_users < 0 or self.tenant_users >= self.n_users:
            raise ValueError("need 0 <= tenant_users < n_users")
        if self.attack_start < 0 or self.attack_start >= self.duration:
            raise ValueError("need 0 <= attack_start < duration")
        if self.dt <= 0:
            raise ValueError("dt must be > 0")

    def with_(self, **kw) -> "Config":
        return replace(self, **kw)


# --------------------------------------------------------------------------- #
# Small vectorised helpers (unit-tested in test_sim.py)
# --------------------------------------------------------------------------- #
def group_rank_cum(keys: np.ndarray, vals: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """For items in input (time) order, return per-item
        rank : 0-based position within its key group
        cum  : inclusive running sum of `vals` within its key group
    Stable, so the input order inside each group is preserved."""
    n = keys.size
    if n == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=float)
    order = np.argsort(keys, kind="stable")
    ks = keys[order]
    vs = np.asarray(vals, dtype=float)[order]
    idx = np.arange(n)
    is_start = np.empty(n, dtype=bool)
    is_start[0] = True
    is_start[1:] = ks[1:] != ks[:-1]
    start_idx = np.maximum.accumulate(np.where(is_start, idx, 0))
    cs = np.cumsum(vs)
    base = cs[start_idx] - vs[start_idx]
    rank = np.empty(n, dtype=np.int64)
    cum = np.empty(n, dtype=float)
    rank[order] = idx - start_idx
    cum[order] = cs - base
    return rank, cum


def waterfill_level(demands: np.ndarray, total: float, weights: Optional[np.ndarray] = None) -> float:
    """(Weighted) max-min fair 'water level' L such that sum(min(d_i, w_i * L)) == total.
    With weights=None every weight is 1.  Returns +inf when everything fits (sum(d) <= total)."""
    d = np.asarray(demands, dtype=float)
    if d.size == 0 or d.sum() <= total:
        return math.inf
    w = np.ones_like(d) if weights is None else np.asarray(weights, dtype=float)
    order = np.argsort(d / w, kind="stable")
    ds, ws = d[order], w[order]
    rs = ds / ws
    before = np.cumsum(ds) - ds                        # demand already satisfied in full
    w_from = np.cumsum(ws[::-1])[::-1]                 # weight of accounts not yet satisfied
    lam = (total - before) / w_from
    j = int(np.argmax(lam <= rs))                      # first account that cannot be fully served
    return float(lam[j])


class Bucket:
    """Vector of token buckets (one per key) with per-key rate and burst."""

    def __init__(self, rate: np.ndarray, burst: np.ndarray):
        self.rate = rate
        self.burst = burst
        self.level = burst.astype(float).copy()

    def refill(self, dt: float) -> None:
        np.minimum(self.burst, self.level + self.rate * dt, out=self.level)

    def admit_requests(self, keys: np.ndarray) -> np.ndarray:
        """Each request costs 1.  Admits the first floor(level) requests per key."""
        if keys.size == 0:
            return np.zeros(0, dtype=bool)
        rank, _ = group_rank_cum(keys, np.ones(keys.size))
        ok = rank < np.floor(self.level[keys] + 1e-9)
        self.level -= np.bincount(keys[ok], minlength=self.level.size)
        return ok

    def admit_tokens(self, keys: np.ndarray, cost: np.ndarray) -> np.ndarray:
        """Admits the longest prefix per key whose cumulative cost fits the level."""
        if keys.size == 0:
            return np.zeros(0, dtype=bool)
        _, cum = group_rank_cum(keys, cost)
        ok = cum <= self.level[keys] + 1e-9
        self.level -= np.bincount(keys[ok], weights=cost[ok], minlength=self.level.size)
        return ok


@dataclass
class Queue:
    arr: np.ndarray = field(default_factory=lambda: np.zeros(0))
    rem: np.ndarray = field(default_factory=lambda: np.zeros(0))
    acct: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    att: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=bool))
    ten: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=bool))

    @property
    def size(self) -> int:
        return int(self.arr.size)

    def append(self, arr, rem, acct, att, ten) -> None:
        self.arr = np.concatenate([self.arr, arr])
        self.rem = np.concatenate([self.rem, rem])
        self.acct = np.concatenate([self.acct, acct])
        self.att = np.concatenate([self.att, att])
        self.ten = np.concatenate([self.ten, ten])

    def keep(self, mask: np.ndarray) -> None:
        self.arr, self.rem, self.acct = self.arr[mask], self.rem[mask], self.acct[mask]
        self.att, self.ten = self.att[mask], self.ten[mask]


def serve_fifo(rem: np.ndarray, budget: float, rate: float, t: float):
    """Serve the queue head-first with `budget` tokens.  Returns (done, ctime, served)."""
    n = rem.size
    cum = np.cumsum(rem)
    n_done = int(np.searchsorted(cum, budget, side="right"))
    done = np.zeros(n, dtype=bool)
    done[:n_done] = True
    served = np.zeros(n)
    served[:n_done] = rem[:n_done]
    if n_done < n:
        left = budget - (cum[n_done - 1] if n_done else 0.0)
        served[n_done] = min(max(left, 0.0), rem[n_done])
    ctime = t + cum / rate
    return done, ctime, served


def serve_fair(acct: np.ndarray, rem: np.ndarray, budget: float, dt: float, t: float,
               weights: Optional[np.ndarray] = None):
    """Weighted max-min token-fair service across accounts (FIFO inside an account).
    `weights` is indexed by account id (e.g. a larger share for an organisation's tier)."""
    ua, inv = np.unique(acct, return_inverse=True)
    demand = np.bincount(inv, weights=rem)
    w = None if weights is None else weights[ua]
    level = waterfill_level(demand, budget, w)
    alloc = np.minimum(demand, level if w is None else level * w)
    _, cum = group_rank_cum(inv, rem)
    a = alloc[inv]
    prev = cum - rem
    served = np.clip(a - prev, 0.0, rem)
    done = cum <= a + 1e-9
    ctime = t + dt * cum / np.maximum(a, 1e-12)
    return done, ctime, served


def fair_keep_mask(acct: np.ndarray, limit: int) -> np.ndarray:
    """Queue overflow policy for the fair scheduler: push out newest requests from the
    accounts with the largest backlog (max-min fair division of queue slots)."""
    n = acct.size
    if n <= limit:
        return np.ones(n, dtype=bool)
    _, inv = np.unique(acct, return_inverse=True)
    counts = np.bincount(inv).astype(float)
    level = waterfill_level(counts, float(limit))
    tau = int(math.floor(level))
    rank, _ = group_rank_cum(inv, np.ones(n))
    keep = rank < tau
    extra = limit - int(keep.sum())
    if extra > 0:
        cand = np.flatnonzero(rank == tau)
        keep[cand[:extra]] = True
    return keep


def _capped_lognormal_mean(mean: float, sigma: float, cap: float) -> float:
    """Mean of min(LogNormal, cap) with the lognormal's (uncapped) mean = `mean`."""
    mu = math.log(mean) - 0.5 * sigma ** 2
    s = np.random.default_rng(12345).lognormal(mu, sigma, 400_000)
    return float(np.minimum(s, cap).mean())


# --------------------------------------------------------------------------- #
# The simulation
# --------------------------------------------------------------------------- #
_LABELS = ("arrived", "ok", "timeout", "rej_ip", "rej_acct", "rej_budget", "qdrop")
_EXTRA = ("truncated",)      # informational counters, not part of the accounting identity


def run_simulation(cfg: Config, record_series: bool = False) -> Dict[str, float]:
    cfg.validate()
    rng = np.random.default_rng(cfg.seed)
    dt = cfg.dt
    defenses = set(cfg.defenses)

    # ---- derived quantities ----------------------------------------------
    legit_req_rate = cfg.n_users * cfg.user_rate
    mean_cost = _capped_lognormal_mean(cfg.legit_mean_cost, cfg.legit_cost_sigma, cfg.legit_max_cost)
    capacity = legit_req_rate * mean_cost / cfg.utilization           # K, tokens/s
    attack_rate = cfg.attack_ratio * legit_req_rate                   # attacker requests/s
    mu = math.log(cfg.legit_mean_cost) - 0.5 * cfg.legit_cost_sigma ** 2

    # ---- identities ----------------------------------------------------
    n_regular = cfg.n_users - cfg.tenant_users
    tenant_acct = n_regular
    n_legit_ips = max(1, int(round(cfg.n_users / cfg.users_per_ip)))
    user_ip = np.arange(cfg.n_users) % n_legit_ips
    user_acct = np.where(np.arange(cfg.n_users) < n_regular, np.arange(cfg.n_users), tenant_acct)
    user_ten = np.arange(cfg.n_users) >= n_regular

    if cfg.scenario == "fixed_botnet":
        n_att_ips, n_att_acct = cfg.n_bots, cfg.n_bots
    elif cfg.scenario == "proxy_few_accounts":
        n_att_ips, n_att_acct = cfg.proxy_pool, cfg.attacker_accounts_few
    elif cfg.scenario == "proxy_many_accounts":
        n_att_ips, n_att_acct = cfg.proxy_pool, cfg.attacker_accounts_many
    else:  # stolen_key: all attack traffic rides the victim tenant's credential
        n_att_ips, n_att_acct = cfg.proxy_pool, 0
    ip_base = n_legit_ips
    acct_base = n_regular + 1
    n_ips = n_legit_ips + n_att_ips
    n_accts = n_regular + 1 + n_att_acct

    # ---- defenses state --------------------------------------------------
    ip_bucket = acct_bucket = tok_bucket = None
    if "ip_limit" in defenses:
        ip_bucket = Bucket(np.full(n_ips, cfg.ip_rate), np.full(n_ips, cfg.ip_burst))
    if "acct_limit" in defenses:
        r = np.full(n_accts, cfg.acct_rate)
        b = np.full(n_accts, cfg.acct_burst)
        r[tenant_acct] *= cfg.tenant_limit_mult
        b[tenant_acct] *= cfg.tenant_limit_mult
        acct_bucket = Bucket(r, b)
    if "acct_budget" in defenses:
        r = np.full(n_accts, cfg.acct_token_rate)
        b = np.full(n_accts, cfg.acct_token_burst)
        r[tenant_acct] *= cfg.tenant_limit_mult
        b[tenant_acct] *= cfg.tenant_limit_mult
        tok_bucket = Bucket(r, b)
    fair = "fair_queue" in defenses
    cap_on = "output_cap" in defenses
    acct_weight = np.ones(n_accts)
    acct_weight[tenant_acct] = cfg.tenant_limit_mult      # the org tier gets a proportionally larger fair share

    # ---- bookkeeping -----------------------------------------------------
    w0, w1 = cfg.attack_start, cfg.duration
    counts = {f"{lab}_{s}": 0 for lab in _LABELS + _EXTRA for s in ("L", "T", "A")}
    tok_total = tok_lost = 0.0          # legit tokens requested / removed by the output cap
    served_tok = {"A": 0.0, "L": 0.0}
    lat_all = []

    def tally(label, att, ten, arr):
        win = (arr >= w0) & (arr < w1)
        if not win.any():
            return
        legit = (~att) & win
        counts[f"{label}_L"] += int(legit.sum())
        counts[f"{label}_T"] += int((legit & ten).sum())
        counts[f"{label}_A"] += int((att & win).sum())

    series = {k: [] for k in ("t", "queue_len", "legit_arrivals", "legit_ok",
                              "att_arrivals", "att_tokens", "legit_tokens")} if record_series else None

    q = Queue()
    n_arrival_ticks = int(round(cfg.duration / dt))
    n_drain = int(math.ceil(cfg.request_timeout / dt)) + 2
    budget = capacity * dt

    for k in range(n_arrival_ticks + n_drain):
        t = k * dt
        s_legit_ok = 0
        s_att_tok = s_leg_tok = 0.0
        s_leg_arr = s_att_arr = 0

        # 1) expire requests whose client has given up --------------------
        if q.size:
            expired = (t - q.arr) > cfg.request_timeout
            if expired.any():
                tally("timeout", q.att[expired], q.ten[expired], q.arr[expired])
                q.keep(~expired)

        # 2) serve (only requests that arrived in earlier ticks are queued) --
        if q.size:
            if fair and q.rem.sum() > budget:
                done, ctime, served = serve_fair(q.acct, q.rem, budget, dt, t, acct_weight)
            else:
                done, ctime, served = serve_fifo(q.rem, budget, capacity, t)
            in_w = w0 <= t < w1
            sa = float(served[q.att].sum())
            sl = float(served[~q.att].sum())
            s_att_tok, s_leg_tok = sa, sl
            if in_w:
                served_tok["A"] += sa
                served_tok["L"] += sl
            if done.any():
                lat = ctime[done] - q.arr[done]
                on_time = lat <= cfg.request_timeout
                d_att, d_ten, d_arr = q.att[done], q.ten[done], q.arr[done]
                tally("ok", d_att[on_time], d_ten[on_time], d_arr[on_time])
                tally("timeout", d_att[~on_time], d_ten[~on_time], d_arr[~on_time])
                good = on_time & (~d_att) & (d_arr >= w0) & (d_arr < w1)
                lat_all.append(lat[good])
                s_legit_ok = int(((~d_att) & on_time).sum())
            q.rem = q.rem - served
            q.keep(~done)

        # 3) arrivals ----------------------------------------------------
        if k < n_arrival_ticks:
            # legitimate
            c = rng.poisson(cfg.user_rate * dt, size=cfg.n_users)
            users = np.repeat(np.arange(cfg.n_users), c)
            nl = users.size
            a_arr = t + rng.random(nl) * dt
            a_cost = np.minimum(rng.lognormal(mu, cfg.legit_cost_sigma, nl), cfg.legit_max_cost)
            a_ip = user_ip[users]
            a_acct = user_acct[users]
            a_att = np.zeros(nl, dtype=bool)
            a_ten = user_ten[users]
            # attacker
            if attack_rate > 0 and w0 <= t < w1:
                na = int(rng.poisson(attack_rate * dt))
            else:
                na = 0
            if na:
                b_arr = t + rng.random(na) * dt
                b_cost = np.minimum(rng.lognormal(mu, cfg.legit_cost_sigma, na),
                                    cfg.legit_max_cost) * cfg.cost_multiplier
                if cfg.scenario == "fixed_botnet":
                    bot = rng.integers(0, cfg.n_bots, na)
                    b_ip, b_acct = ip_base + bot, acct_base + bot
                elif cfg.scenario == "proxy_few_accounts":
                    b_ip = ip_base + rng.integers(0, cfg.proxy_pool, na)
                    b_acct = acct_base + rng.integers(0, cfg.attacker_accounts_few, na)
                elif cfg.scenario == "proxy_many_accounts":
                    b_ip = ip_base + rng.integers(0, cfg.proxy_pool, na)
                    b_acct = acct_base + rng.integers(0, cfg.attacker_accounts_many, na)
                else:
                    b_ip = ip_base + rng.integers(0, cfg.proxy_pool, na)
                    b_acct = np.full(na, tenant_acct)
                arr = np.concatenate([a_arr, b_arr])
                cost = np.concatenate([a_cost, b_cost])
                ip = np.concatenate([a_ip, b_ip]).astype(np.int64)
                acct = np.concatenate([a_acct, b_acct]).astype(np.int64)
                att = np.concatenate([a_att, np.ones(na, dtype=bool)])
                ten = np.concatenate([a_ten, np.zeros(na, dtype=bool)])
                order = np.argsort(arr, kind="stable")
                arr, cost, ip, acct, att, ten = (x[order] for x in (arr, cost, ip, acct, att, ten))
            else:
                arr, cost, ip, acct, att, ten = a_arr, a_cost, a_ip.astype(np.int64), \
                    a_acct.astype(np.int64), a_att, a_ten
            s_leg_arr = int((~att).sum())
            s_att_arr = int(att.sum())
            tally("arrived", att, ten, arr)

            in_win = (~att) & (arr >= w0) & (arr < w1)
            tok_total += float(cost[in_win].sum())
            if cap_on:
                over = cost > cfg.output_cap
                if over.any():
                    tally("truncated", att[over], ten[over], arr[over])
                capped = np.minimum(cost, cfg.output_cap)
                tok_lost += float((cost - capped)[in_win].sum())
                cost = capped

            # admission control, applied in order ------------------------
            alive = np.ones(arr.size, dtype=bool)
            for name, bucket, key_arr, by_tokens in (
                ("rej_ip", ip_bucket, ip, False),
                ("rej_acct", acct_bucket, acct, False),
                ("rej_budget", tok_bucket, acct, True),
            ):
                if bucket is None:
                    continue
                bucket.refill(dt)
                idx = np.flatnonzero(alive)
                if idx.size == 0:
                    continue
                ok = (bucket.admit_tokens(key_arr[idx], cost[idx]) if by_tokens
                      else bucket.admit_requests(key_arr[idx]))
                rej = idx[~ok]
                if rej.size:
                    tally(name, att[rej], ten[rej], arr[rej])
                    alive[rej] = False

            q.append(arr[alive], cost[alive], acct[alive], att[alive], ten[alive])

            # bounded queue ------------------------------------------------
            if q.size > cfg.queue_limit:
                if fair:
                    keep = fair_keep_mask(q.acct, cfg.queue_limit)
                else:
                    keep = np.zeros(q.size, dtype=bool)
                    keep[:cfg.queue_limit] = True
                tally("qdrop", q.att[~keep], q.ten[~keep], q.arr[~keep])
                q.keep(keep)

        if record_series:
            for key, val in (("t", t), ("queue_len", q.size), ("legit_arrivals", s_leg_arr),
                             ("legit_ok", s_legit_ok), ("att_arrivals", s_att_arr),
                             ("att_tokens", s_att_tok), ("legit_tokens", s_leg_tok)):
                series[key].append(val)

    # anything still queued after the drain period counts as timed out
    if q.size:
        tally("timeout", q.att, q.ten, q.arr)

    # ---- metrics ---------------------------------------------------------
    def rate(num, den):
        return float(num) / den if den else float("nan")

    L, T, A = "L", "T", "A"
    n_leg = counts["arrived_L"]
    n_ten = counts["arrived_T"]
    n_oth = n_leg - n_ten
    lat = np.concatenate(lat_all) if lat_all else np.zeros(0)
    window = w1 - w0
    served_total = served_tok["A"] + served_tok["L"]
    m: Dict[str, float] = {
        "legit_success": rate(counts["ok_L"], n_leg),
        "tenant_success": rate(counts["ok_T"], n_ten),
        "other_success": rate(counts["ok_L"] - counts["ok_T"], n_oth),
        "legit_reject_rate": rate(counts["rej_ip_L"] + counts["rej_acct_L"] + counts["rej_budget_L"], n_leg),
        "legit_qdrop_rate": rate(counts["qdrop_L"], n_leg),
        "legit_timeout_rate": rate(counts["timeout_L"], n_leg),
        "legit_truncated_rate": rate(counts["truncated_L"], n_leg),
        "legit_token_loss_share": rate(tok_lost, tok_total),
        "p50_latency": float(np.percentile(lat, 50)) if lat.size else float("nan"),
        "p95_latency": float(np.percentile(lat, 95)) if lat.size else float("nan"),
        "attacker_token_share": rate(served_tok["A"], served_total),
        "utilization": served_total / (capacity * window),
        "attacker_admit_rate": rate(counts["arrived_A"] - counts["rej_ip_A"] - counts["rej_acct_A"]
                                    - counts["rej_budget_A"], counts["arrived_A"]),
        "attack_req_rate": attack_rate,
        "attack_load_x": attack_rate * mean_cost * cfg.cost_multiplier / capacity,
        "capacity_tokens_per_s": capacity,
        "n_legit_requests": float(n_leg),
        "n_tenant_requests": float(n_ten),
        "n_attack_requests": float(counts["arrived_A"]),
    }
    # accounting identity: every request in the window ends in exactly one class
    resolved = sum(counts[f"{lab}_L"] for lab in _LABELS if lab != "arrived")
    m["unresolved_legit"] = float(n_leg - resolved)
    if record_series:
        m["series"] = {k: np.asarray(v) for k, v in series.items()}  # type: ignore[assignment]
    return m


# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    import time

    base = Config(scenario="proxy_few_accounts", attack_ratio=0.5, cost_multiplier=10.0, seed=1)
    presets = {
        "none": (),
        "ip_limit": ("ip_limit",),
        "acct_limit": ("acct_limit",),
        "acct_budget": ("acct_budget",),
        "fair_queue": ("fair_queue",),
        "output_cap": ("output_cap",),
        "layered": ("ip_limit", "acct_budget", "fair_queue", "output_cap"),
    }
    print(f"scenario={base.scenario}  attack_ratio={base.attack_ratio}  m={base.cost_multiplier}")
    print(f"{'defense':12s} {'legit_ok':>9s} {'tenant_ok':>10s} {'p95(s)':>8s} {'att_share':>10s} {'util':>6s}")
    for name, d in presets.items():
        t0 = time.time()
        r = run_simulation(base.with_(defenses=d))
        print(f"{name:12s} {r['legit_success']:9.3f} {r['tenant_success']:10.3f} "
              f"{r['p95_latency']:8.2f} {r['attacker_token_share']:10.3f} {r['utilization']:6.2f}"
              f"   ({time.time() - t0:.1f}s)")
        