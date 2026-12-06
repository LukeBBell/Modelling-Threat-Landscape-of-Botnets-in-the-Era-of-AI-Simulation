#!/usr/bin/env python3
"""
experiments.py - runs the experiments for the botnet-vs-LLM-service study.

Usage examples
    python experiments.py --quick                       # ~1 minute smoke run, 3 seeds, short runs
    python experiments.py --exp matrix --seeds 20       # one experiment, report-quality
    python experiments.py --exp all --seeds 20 --workers 4
    python experiments.py --exp matrix --set n_users=1000 --set utilization=0.7   # change a parameter

Every experiment writes, into --out (default ./results):
    <exp>_runs.csv       one row per simulation run (every seed)
    <exp>_summary.csv    mean and 95% confidence interval per configuration
    <exp>.png            the figure
and run_info.json records the settings, library versions and seeds for reproducibility.

All numbers are SYNTHETIC.  Treat results as relative comparisons between defenses and
attacker models inside this abstract model, not as measurements of any real provider.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from sim import Config, _capped_lognormal_mean, run_simulation  # noqa: E402

# ----------------------------------------------------------------------------- setup
DEFENSE_PRESETS = {
    "none": (),
    "ip_limit": ("ip_limit",),
    "acct_limit": ("acct_limit",),
    "acct_budget": ("acct_budget",),
    "fair_queue": ("fair_queue",),
    "output_cap": ("output_cap",),
    "layered": ("ip_limit", "acct_budget", "fair_queue", "output_cap"),
}
SCENARIO_LABELS = {
    "fixed_botnet": "fixed botnet\n(IP+acct per bot)",
    "proxy_few_accounts": "proxies +\n20 accounts",
    "proxy_many_accounts": "proxies +\n2000 accounts",
    "stolen_key": "proxies +\nstolen key",
}
METRICS = ["legit_success", "tenant_success", "other_success", "legit_reject_rate",
           "legit_qdrop_rate", "legit_timeout_rate", "legit_truncated_rate", "legit_token_loss_share", "p50_latency", "p95_latency",
           "attacker_token_share", "utilization", "attacker_admit_rate",
           "attack_req_rate", "attack_load_x", "unresolved_legit"]
T975 = [12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228, 2.201, 2.179,
        2.160, 2.145, 2.131, 2.120, 2.110, 2.101, 2.093, 2.086, 2.080, 2.074, 2.069, 2.064,
        2.060, 2.056, 2.052, 2.048, 2.045, 2.042]   # two-sided 95% t critical values, df = 1..30


def ci95(x: np.ndarray) -> float:
    n = len(x)
    if n < 2:
        return float("nan")
    t = T975[n - 2] if n - 1 <= 30 else 1.96
    return float(t * np.std(x, ddof=1) / np.sqrt(n))


def summarize(df: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    rows = []
    for k, g in df.groupby(keys, sort=False):
        k = k if isinstance(k, tuple) else (k,)
        row = dict(zip(keys, k))
        row["n_runs"] = len(g)
        for m in METRICS:
            x = g[m].to_numpy(dtype=float)
            x = x[~np.isnan(x)]
            row[m + "_mean"] = float(x.mean()) if x.size else float("nan")
            row[m + "_ci95"] = ci95(x)
        rows.append(row)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- running
def _worker(job):
    tags, kw = job
    m = run_simulation(Config(**kw))
    m.pop("series", None)
    return {**tags, **m}


def run_grid(name: str, ctx: dict, grid: list, group_keys: list[str]):
    """grid: list of (tags dict, Config-kwargs dict).  Adds seeds, runs in parallel, saves CSVs."""
    jobs = []
    for tags, kw in grid:
        for s in range(ctx["seeds"]):
            jobs.append(({**tags, "seed": s}, {**ctx["base"], **kw, "seed": s}))
    t0 = time.time()
    print(f"[{name}] {len(grid)} configurations x {ctx['seeds']} seeds = {len(jobs)} runs ...", flush=True)
    if ctx["workers"] > 1:
        with ProcessPoolExecutor(max_workers=ctx["workers"]) as ex:
            rows = list(ex.map(_worker, jobs, chunksize=max(1, len(jobs) // (ctx["workers"] * 8))))
    else:
        rows = [_worker(j) for j in jobs]
    df = pd.DataFrame(rows)
    bad = df["unresolved_legit"].abs().sum()
    if bad:
        print(f"  WARNING: {int(bad)} legit requests were unaccounted for (accounting bug?)")
    summ = summarize(df, group_keys)
    os.makedirs(ctx["out"], exist_ok=True)
    df.to_csv(os.path.join(ctx["out"], f"{name}_runs.csv"), index=False)
    summ.to_csv(os.path.join(ctx["out"], f"{name}_summary.csv"), index=False)
    print(f"  done in {time.time() - t0:.0f}s", flush=True)
    return df, summ


def save_fig(fig, ctx, name):
    path = os.path.join(ctx["out"], f"{name}.png")
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"  figure: {path}")


def heatmap(ax, mat, xl, yl, title, vmin=0.0, vmax=1.0, fmt="{:.2f}", cmap="RdYlGn", xlabel="", ylabel=""):
    im = ax.imshow(mat, vmin=vmin, vmax=vmax, cmap=cmap, aspect="auto")
    ax.set_xticks(range(len(xl)))
    ax.set_xticklabels(xl, fontsize=8)
    ax.set_yticks(range(len(yl)))
    ax.set_yticklabels(yl, fontsize=8)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            if not np.isnan(v):
                ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=8, color="black")
    ax.set_title(title, fontsize=10)
    ax.set_xlabel(xlabel, fontsize=8)
    ax.set_ylabel(ylabel, fontsize=8)
    return im


def pivot(summ, index, columns, value, index_order, column_order):
    p = summ.pivot_table(index=index, columns=columns, values=value, aggfunc="mean")
    return p.reindex(index=index_order, columns=column_order).to_numpy(dtype=float)


# ----------------------------------------------------------------------------- experiments
def exp_baseline(ctx):
    """Sanity check: no attack, no defense. Is the model calibrated and does latency behave?"""
    utils = [0.2, 0.4, 0.6, 0.8, 0.9, 0.95, 1.05]
    grid = [({"target_utilization": u}, dict(utilization=u, attack_ratio=0.0)) for u in utils]
    df, s = run_grid("baseline", ctx, grid, ["target_utilization"])
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
    ax[0].errorbar(s.target_utilization, s.utilization_mean, yerr=s.utilization_ci95, marker="o", capsize=3)
    ax[0].plot([0.2, 1.0], [0.2, 1.0], "k--", lw=0.8, label="ideal (measured = target)")
    ax[0].set(xlabel="target utilization", ylabel="measured utilization", title="Calibration check")
    ax[0].legend(fontsize=8)
    ax[1].errorbar(s.target_utilization, s.legit_success_mean, yerr=s.legit_success_ci95, marker="o", capsize=3)
    ax[1].set(xlabel="target utilization", ylabel="legit success rate", title="Success vs load", ylim=(0, 1.05))
    ax[2].errorbar(s.target_utilization, s.p95_latency_mean, yerr=s.p95_latency_ci95, marker="o", capsize=3, color="C3")
    ax[2].set(xlabel="target utilization", ylabel="p95 latency (s)", title="Latency vs load")
    save_fig(fig, ctx, "baseline")
    print(s[["target_utilization", "utilization_mean", "legit_success_mean", "p95_latency_mean"]].round(3).to_string(index=False))


def exp_asymmetry(ctx):
    """RQ1: how much damage per attacker request as request cost is inflated (no defenses)?"""
    ratios = [0.05, 0.1, 0.25, 0.5, 1.0, 2.0]
    mults = [1, 3, 10, 30, 46]
    grid = [({"attack_ratio": r, "cost_multiplier": m},
             dict(attack_ratio=r, cost_multiplier=float(m), scenario="fixed_botnet", defenses=()))
            for r in ratios for m in mults]
    df, s = run_grid("asymmetry", ctx, grid, ["attack_ratio", "cost_multiplier"])
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.4))
    mat = pivot(s, "attack_ratio", "cost_multiplier", "legit_success_mean", ratios, mults)
    im = heatmap(ax[0], mat, [f"{m}x" for m in mults], [f"{r:g}x" for r in ratios],
                 "Legit success rate (no defense)", xlabel="attack request cost multiplier",
                 ylabel="attacker requests/s as a multiple of legit requests/s")
    fig.colorbar(im, ax=ax[0], fraction=0.046)
    for m in mults:
        g = s[s.cost_multiplier == m].sort_values("attack_load_x_mean")
        ax[1].plot(g.attack_load_x_mean, g.legit_success_mean, marker="o", label=f"cost x{m}")
    ax[1].set_xscale("log")
    ax[1].axvline(1.0 - 0.5, color="gray", ls=":", lw=1)
    ax[1].set(xlabel="attacker offered token load (multiples of service capacity)",
              ylabel="legit success rate", title="Collapse tracks token load, not request count", ylim=(0, 1.05))
    ax[1].legend(fontsize=8)
    save_fig(fig, ctx, "asymmetry")
    print(pd.DataFrame(mat, index=[f"ratio {r:g}x" for r in ratios], columns=[f"m={m}" for m in mults]).round(2).to_string())


def exp_matrix(ctx):
    """Core experiment: every defense against every attacker identity model."""
    scen = list(SCENARIO_LABELS)
    defs = list(DEFENSE_PRESETS)
    grid = [({"defense": d, "scenario": sc},
             dict(defenses=DEFENSE_PRESETS[d], scenario=sc, attack_ratio=0.5, cost_multiplier=10.0))
            for d in defs for sc in scen]
    df, s = run_grid("matrix", ctx, grid, ["defense", "scenario"])
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.6))
    xl = [SCENARIO_LABELS[x] for x in scen]
    for a, (metric, title) in zip(ax, [("legit_success_mean", "All legit users: success rate"),
                                        ("tenant_success_mean", "Victim tenant (shared account): success rate"),
                                        ("attacker_token_share_mean", "Attacker share of served tokens")]):
        mat = pivot(s, "defense", "scenario", metric, defs, scen)
        cmap = "RdYlGn_r" if "attacker" in metric else "RdYlGn"
        im = heatmap(a, mat, xl, defs, title, cmap=cmap)
    fig.suptitle("Attack = 0.5x legit request rate, each request 10x normal cost "
                 "(offered token load ~2.5x capacity)", fontsize=10, y=1.02)
    save_fig(fig, ctx, "matrix")
    out = s.pivot_table(index="defense", columns="scenario", values="legit_success_mean").reindex(defs)[scen]
    print(out.round(2).to_string())


def exp_collateral(ctx):
    """What do defenses cost legitimate users when there is NO attack (e.g. shared NAT addresses)?"""
    upi = [1, 5, 20, 50]
    defs = list(DEFENSE_PRESETS)
    grid = [({"defense": d, "users_per_ip": u},
             dict(defenses=DEFENSE_PRESETS[d], users_per_ip=float(u), attack_ratio=0.0))
            for d in defs for u in upi]
    df, s = run_grid("collateral", ctx, grid, ["defense", "users_per_ip"])
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    mat = pivot(s, "defense", "users_per_ip", "legit_success_mean", defs, upi)
    heatmap(ax[0], mat, [str(u) for u in upi], defs, "Legit success rate, NO attack",
            xlabel="legitimate users sharing one IP address (NAT)")
    mat2 = pivot(s, "defense", "users_per_ip", "legit_reject_rate_mean", defs, upi)
    heatmap(ax[1], mat2, [str(u) for u in upi], defs, "Share of legit requests rejected by limits",
            vmin=0, vmax=1, cmap="RdYlGn_r", xlabel="legitimate users sharing one IP address (NAT)")
    save_fig(fig, ctx, "collateral")
    print(pd.DataFrame(mat, index=defs, columns=[f"{u}/IP" for u in upi]).round(2).to_string())
    tr = s[s.users_per_ip == 1][["defense", "legit_truncated_rate_mean", "legit_token_loss_share_mean"]]
    print("\nOutput-cap collateral (no attack): share of legit requests truncated / share of legit tokens removed")
    print(tr.round(4).to_string(index=False))


def exp_identity(ctx):
    """How does the cost of acquiring identities (accounts) change what each defense can do?"""
    accts = [5, 20, 100, 500, 2000, 10000]
    defs = ["none", "acct_limit", "acct_budget", "fair_queue", "layered"]
    grid = [({"defense": d, "attacker_accounts": a},
             dict(defenses=DEFENSE_PRESETS[d], scenario="proxy_many_accounts",
                  attacker_accounts_many=a, attack_ratio=0.5, cost_multiplier=10.0))
            for d in defs for a in accts]
    df, s = run_grid("identity", ctx, grid, ["defense", "attacker_accounts"])
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    for d in defs:
        g = s[s.defense == d].sort_values("attacker_accounts")
        ax[0].errorbar(g.attacker_accounts, g.legit_success_mean, yerr=g.legit_success_ci95, marker="o",
                       capsize=3, label=d)
        ax[1].errorbar(g.attacker_accounts, g.attacker_token_share_mean, yerr=g.attacker_token_share_ci95,
                       marker="o", capsize=3, label=d)
    for a_ in ax:
        a_.set_xscale("log")
        a_.set_xlabel("accounts the attacker controls (identity cost goes down ->)")
    ax[0].set(ylabel="legit success rate", title="Legit success vs attacker account count", ylim=(0, 1.05))
    ax[1].set(ylabel="attacker share of served tokens", title="Attacker share of capacity", ylim=(0, 1.05))
    ax[0].legend(fontsize=8)
    save_fig(fig, ctx, "identity")
    print(s.pivot_table(index="defense", columns="attacker_accounts", values="legit_success_mean")
          .reindex(defs).round(2).to_string())


def exp_botcount(ctx):
    """How many bots does the attacker need before per-IP limits stop binding?"""
    bots = [5, 10, 25, 50, 100, 300, 1000, 3000]
    defs = ["none", "ip_limit", "acct_budget", "fair_queue", "layered"]
    ratio = 1.0
    grid = [({"defense": d, "n_bots": n},
             dict(defenses=DEFENSE_PRESETS[d], scenario="fixed_botnet", n_bots=n,
                  attack_ratio=ratio, cost_multiplier=10.0))
            for d in defs for n in bots]
    df, s = run_grid("botcount", ctx, grid, ["defense", "n_bots"])
    cfg0 = ctx["base_cfg"]
    mean_cost = _capped_lognormal_mean(cfg0.legit_mean_cost, cfg0.legit_cost_sigma, cfg0.legit_max_cost)
    legit_rate = cfg0.n_users * cfg0.user_rate
    capacity = legit_rate * mean_cost / cfg0.utilization
    m_cost = 10.0
    # (a) bots needed so that the traffic a per-IP limit still lets through saturates the spare capacity
    n_sat = (1 - cfg0.utilization) * capacity / (cfg0.ip_rate * m_cost * mean_cost)
    # (b) bots at which each bot's own rate falls below the limit, so the limiter never binds
    n_bind = ratio * legit_rate / cfg0.ip_rate
    print(f"  analytic: per-IP limit stops protecting at ~{n_sat:.1f} bots; stops binding at ~{n_bind:.0f} bots")
    fig, ax = plt.subplots(1, 1, figsize=(7.5, 4.4))
    for d in defs:
        g = s[s.defense == d].sort_values("n_bots")
        ax.errorbar(g.n_bots, g.legit_success_mean, yerr=g.legit_success_ci95, marker="o", capsize=3, label=d)
    ax.axvline(n_sat, color="gray", ls=":", lw=1)
    ax.text(n_sat * 1.05, 0.30, f"per-IP limit stops protecting\n(~{n_sat:.0f} bots, analytic)", fontsize=8, color="gray")
    ax.axvline(n_bind, color="gray", ls="--", lw=1)
    ax.text(n_bind * 1.05, 0.62, f"limit stops binding\n(~{n_bind:.0f} bots)", fontsize=8, color="gray")
    ax.set_xscale("log")
    ax.set(xlabel="number of bots (same total attack volume, spread thinner as bots increase)",
           ylabel="legit success rate", title="Per-IP limits only work against a few loud bots", ylim=(0, 1.05))
    ax.legend(fontsize=8)
    save_fig(fig, ctx, "botcount")
    print(s.pivot_table(index="defense", columns="n_bots", values="legit_success_mean")
          .reindex(defs).round(2).to_string())


def exp_sensitivity(ctx):
    """One-at-a-time sweeps of the model assumptions: do the defense rankings survive?"""
    sweeps = {
        "utilization": [0.3, 0.5, 0.7],
        "legit_cost_sigma": [0.4, 0.8, 1.2],
        "queue_limit": [200, 500, 1500],
        "request_timeout": [10.0, 30.0, 90.0],
        "acct_token_rate": [50.0, 100.0, 200.0],
        "acct_token_burst": [3000.0, 12000.0, 40000.0],
        "ip_rate": [0.25, 0.5, 1.0],
        "cost_multiplier": [5.0, 10.0, 30.0],
    }
    defs = ["none", "acct_budget", "fair_queue", "layered"]
    scen = ctx["sens_scenario"]
    grid = []
    for p, vals in sweeps.items():
        for v in vals:
            for d in defs:
                kw = dict(defenses=DEFENSE_PRESETS[d], scenario=scen, attack_ratio=0.5, cost_multiplier=10.0)
                kw[p] = v
                grid.append(({"param": p, "value": v, "defense": d}, kw))
    df, s = run_grid("sensitivity", ctx, grid, ["param", "value", "defense"])
    fig, axes = plt.subplots(2, 4, figsize=(17, 7))
    for ax, (p, vals) in zip(axes.ravel(), sweeps.items()):
        for d in defs:
            g = s[(s.param == p) & (s.defense == d)].sort_values("value")
            ax.errorbar(range(len(g)), g.legit_success_mean, yerr=g.legit_success_ci95, marker="o", capsize=3, label=d)
        ax.set_xticks(range(len(vals)))
        ax.set_xticklabels([str(v) for v in vals])
        ax.set(title=p, ylim=(0, 1.05))
    axes.ravel()[0].legend(fontsize=7)
    for ax in axes.ravel()[len(sweeps):]:
        ax.axis("off")
    fig.suptitle(f"Sensitivity of legit success to model assumptions (scenario = {scen})", y=1.0)
    save_fig(fig, ctx, "sensitivity")


def exp_demo(ctx):
    """One illustrative time series: queue length and legit goodput, defended vs undefended."""
    scen = ctx["sens_scenario"]
    defs = ["none", "acct_budget", "fair_queue", "layered"]
    fig, ax = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    rows = []
    for d in defs:
        cfg = Config(**{**ctx["base"], "scenario": scen, "defenses": DEFENSE_PRESETS[d],
                        "attack_ratio": 0.5, "cost_multiplier": 10.0, "seed": 0})
        r = run_simulation(cfg, record_series=True)
        n_arr = int(round(cfg.duration / cfg.dt))                 # arrival period only (drop the drain tail)
        ser = {k_: v[:n_arr] for k_, v in r["series"].items()}
        w = max(1, int(round(10 / cfg.dt)))
        k = np.ones(w) / w
        arrivals = np.convolve(ser["legit_arrivals"], k, mode="same")
        oks = np.convolve(ser["legit_ok"], k, mode="same")
        ratio = np.divide(oks, arrivals, out=np.full_like(oks, np.nan), where=arrivals > 0)
        ratio[: w // 2] = np.nan                                  # moving-window edge effects
        ratio[len(ratio) - w // 2:] = np.nan
        ax[0].plot(ser["t"], ser["queue_len"], label=d)
        ax[1].plot(ser["t"], ratio, label=d)
        rows.append(pd.DataFrame({"defense": d, **{k_: v for k_, v in ser.items()}}))
    for a in ax:
        a.axvspan(ctx["base"]["attack_start"], ctx["base"]["duration"], color="red", alpha=0.06)
    ax[0].set(ylabel="requests queued", title=f"Scenario: {scen}  (shaded = attack)")
    ax[1].set(ylabel="legit completions / legit arrivals\n(10 s moving window)", xlabel="time (s)", ylim=(0, 1.3))
    ax[1].set_xlim(0, ctx["base"]["duration"])
    ax[0].legend(fontsize=8)
    pd.concat(rows).to_csv(os.path.join(ctx["out"], "demo_series.csv"), index=False)
    save_fig(fig, ctx, "demo")


EXPERIMENTS = {
    "baseline": exp_baseline, "asymmetry": exp_asymmetry, "matrix": exp_matrix,
    "collateral": exp_collateral, "identity": exp_identity, "botcount": exp_botcount,
    "sensitivity": exp_sensitivity, "demo": exp_demo,
}


# ----------------------------------------------------------------------------- CLI
def parse_overrides(pairs):
    types = {f.name: f.type for f in dataclasses.fields(Config)}
    out = {}
    for p in pairs or []:
        if "=" not in p:
            sys.exit(f"--set expects key=value, got {p!r}")
        k, v = p.split("=", 1)
        if k not in types:
            sys.exit(f"unknown Config field {k!r}. Valid: {sorted(types)}")
        if k == "defenses":
            out[k] = tuple(x for x in v.split(",") if x)
        elif k == "scenario":
            out[k] = v
        elif k in ("n_users", "tenant_users", "queue_limit", "n_bots", "proxy_pool",
                   "attacker_accounts_few", "attacker_accounts_many", "seed"):
            out[k] = int(v)
        else:
            out[k] = float(v)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", default="all", help="all | " + " | ".join(EXPERIMENTS))
    ap.add_argument("--seeds", type=int, default=None, help="random seeds per configuration (default 20, or 3 with --quick)")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--out", default="results")
    ap.add_argument("--quick", action="store_true", help="short runs and few seeds, for smoke testing only")
    ap.add_argument("--set", dest="overrides", action="append", metavar="KEY=VALUE",
                    help="override any Config field for all experiments (repeatable)")
    ap.add_argument("--sens-scenario", default="proxy_many_accounts",
                    help="scenario used by the sensitivity and demo experiments")
    args = ap.parse_args()

    base = dict(duration=150.0, attack_start=40.0) if args.quick else {}
    base.update(parse_overrides(args.overrides))
    base_cfg = Config(**base)
    base_cfg.validate()
    seeds = args.seeds if args.seeds is not None else (3 if args.quick else 20)
    ctx = dict(base=base, base_cfg=base_cfg, seeds=seeds, workers=args.workers, out=args.out,
               sens_scenario=args.sens_scenario)

    names = list(EXPERIMENTS) if args.exp == "all" else [args.exp]
    for n in names:
        if n not in EXPERIMENTS:
            sys.exit(f"unknown experiment {n!r}; choose from {list(EXPERIMENTS)} or 'all'")

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "run_info.json"), "w") as f:
        json.dump({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "python": sys.version.split()[0],
                   "numpy": np.__version__, "pandas": pd.__version__, "matplotlib": matplotlib.__version__,
                   "seeds_per_config": seeds, "seed_values": list(range(seeds)), "quick": args.quick,
                   "base_config": dataclasses.asdict(base_cfg), "overrides": base,
                   "experiments": names}, f, indent=2, default=str)

    t0 = time.time()
    for n in names:
        print(f"\n=== {n} ===")
        EXPERIMENTS[n](ctx)
    print(f"\nAll done in {time.time() - t0:.0f}s.  Output in ./{args.out}/")


if __name__ == "__main__":
    main()
    