# Modelling-Threat-Landscape-of-Botnets-in-the-Era-of-AI-Simulation
# Botnet vs. LLM-service defense simulator

A small, dependency-light simulation for the CSCI 585 project *"Potential applications of
botnet DDoS attacks in the contemporary internet-AI landscape."*

It asks, inside an **abstract model**: when an AI inference service is flooded with
expensive requests, which defenses protect legitimate users, against which kind of
attacker identity model (fixed botnet, rotating residential proxies, many cheap accounts,
stolen credentials)?

> **Scope and safety.** This is a pure in-memory load model. It contains no networking code,
> sends no traffic and cannot be pointed at any real service. Do not use it as a template for
> testing real AI providers; that would violate their terms and your proposal's "no need to
> attack real systems" commitment. All parameters are synthetic, so results are *relative*
> comparisons between defenses and attackers, not predictions about any real provider.

## Files

| File | Purpose |
|---|---|
| `sim.py` | The simulator (`Config`, `run_simulation`). Run `python sim.py` for a 1-second demo table. |
| `experiments.py` | Runs the experiments in parallel, writes CSVs, figures and `run_info.json`. |
| `test_sim.py` | 40 tests: helper maths, accounting/conservation invariants, qualitative behaviours. |
| `requirements.txt` | `numpy`, `pandas`, `matplotlib`, `pytest`. |

## Install and run

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m pytest -q                  # 1. must pass before you trust any number
python sim.py                        # 2. one-screen demo (7 defenses, one attacker)
python experiments.py --quick        # 3. ~30 s smoke run: 3 seeds, short runs (NOT for the report)
python experiments.py --exp all --seeds 20 --workers 4     # 4. report-quality run
```

Python 3.10+ is required. A full `--exp all --seeds 20` run is about 5,000 simulations at
roughly 0.15-0.3 s each: ~15-20 minutes on one core, a few minutes with `--workers 4`.

Useful flags: `--exp NAME` (one experiment), `--out DIR`, `--set KEY=VALUE` (override any
`Config` field for every experiment, repeatable), `--sens-scenario NAME` (scenario used by the
`sensitivity` and `demo` experiments).

## How to run it properly (checklist)

1. **Tests pass** (`python -m pytest -q`). If you change `sim.py`, rerun them.
2. **Check calibration first**: `python experiments.py --exp baseline --seeds 20`. Measured
   utilization should track the target (the dashed line in `baseline.png`) and latency should
   rise sharply only as utilization approaches 1. If not, stop and debug.
3. **Fix your parameters before looking at results.** Choose and justify every default (see
   the table below and your cost model), then run. Tuning parameters until a defense "wins" is
   the easiest way to lose credibility. Use the `sensitivity` experiment to show your
   conclusions do not hinge on one value.
4. **Use at least 20 seeds** for anything that goes in the report (`--seeds 20`). Report means
   with the 95% confidence intervals in the `*_summary.csv` files (`*_ci95` columns). Each seed
   is a different random world; configurations share seed numbers, which reduces noise when
   comparing defenses.
5. **Do not use `--quick` output in the report.** It uses 150 s runs and 3 seeds.
6. **Keep `results/run_info.json`** with your outputs. It records the config, seeds and library
   versions, so you can state exactly how the numbers were produced.
7. **Mention the code in the report** (parameters in a table, repository or appendix link) so a
   reader could reproduce the figures.

## The model

**Time.** Ticks of `dt` = 1 s; each run is 300 s of arrivals (the attack starts at 60 s) followed
by a drain period so every request resolves. Metrics cover the attack window `[60, 300)`.
Latency resolution is one tick.

**Service.** A fixed token budget of `K` tokens/s, calibrated so legitimate traffic alone uses
`utilization` (default 50%) of capacity. A request costs a number of tokens, waits in a bounded
queue (`queue_limit`), and gives up after `request_timeout`. Order of service is FIFO by default,
or weighted max-min token-fair across accounts when `fair_queue` is on (a tick-level
approximation of the Virtual Token Counter of Sheng et al., OSDI '24; org-tier accounts get a
proportionally larger weight).

**Legitimate users.** 500 users, Poisson arrivals at 0.05 req/s, lognormal token cost
(mean about 400, capped at 4096). On average 5 users share an IP (NAT). 10 users share one
organisation account, the **victim tenant**, tracked separately.

**Attacker.** Sends `attack_ratio` x the legitimate request rate, each request costing
`cost_multiplier` x a normal one (the "sponge / OverThink" amplification). Offered token load
is `attack_ratio x utilization x cost_multiplier` x capacity (reported as `attack_load_x`).

| Scenario | IP identity | Account identity | Models |
|---|---|---|---|
| `fixed_botnet` | one fixed IP per bot (`n_bots`) | one account per bot | classic IoT botnet with registered accounts |
| `proxy_few_accounts` | fresh IP per request from a large pool | 20 accounts | residential-proxy botnet, scarce accounts |
| `proxy_many_accounts` | fresh IP per request | 2000 accounts | residential proxies + cheap or free signups (Sybil) |
| `stolen_key` | fresh IP per request | the victim tenant's account | LLMjacking-style credential theft |

**Defenses** (any combination via `defenses=(...)`):

| Name | What it does |
|---|---|
| `ip_limit` | token bucket per IP, in requests |
| `acct_limit` | token bucket per account, in requests (org account gets `tenant_limit_mult` x) |
| `acct_budget` | token bucket per account, in **tokens** (cost-aware) |
| `fair_queue` | weighted max-min token-fair scheduling and fair queue overflow |
| `output_cap` | clamps any request to `output_cap` tokens |
| `layered` (preset) | `ip_limit + acct_budget + fair_queue + output_cap` |

**Metrics** (per run, in the CSVs):

| Column | Meaning |
|---|---|
| `legit_success` | share of legitimate requests completed before timeout |
| `tenant_success` / `other_success` | the same for the shared-account victim tenant / everyone else |
| `legit_reject_rate` | legit requests refused by a limiter (the collateral-damage measure) |
| `legit_qdrop_rate`, `legit_timeout_rate` | legit requests lost to a full queue / timeout |
| `legit_truncated_rate` | share of legit requests longer than `output_cap` (would be cut off if the cap is on) |
| `legit_token_loss_share` | share of legit tokens removed by the cap (how much answer length legit users lose) |
| `p50_latency`, `p95_latency` | seconds, successful legitimate requests |
| `attacker_token_share` | attacker's share of served tokens |
| `utilization` | served tokens / capacity in the attack window |
| `attack_load_x` | attacker's offered token load as a multiple of capacity |
| `unresolved_legit` | must be 0 (accounting check) |

## Experiments

| `--exp` | Question it answers | Figure |
|---|---|---|
| `baseline` | Is the model calibrated and sane with no attack? | `baseline.png` |
| `asymmetry` | **RQ1.** How much damage does a given attacker *request* rate do as per-request cost is inflated (1x to 46x)? Does collapse track token load rather than request count? | `asymmetry.png` |
| `matrix` | **Core result.** Every defense x every attacker identity model; also victim-tenant outcome. | `matrix.png` |
| `collateral` | What do defenses cost legitimate users with *no* attack (shared NAT addresses)? | `collateral.png` |
| `identity` | How does the cost of acquiring accounts change what account-based defenses can do? | `identity.png` |
| `botcount` | How many bots does an attacker need to get through a per-IP limit? The figure marks two analytic thresholds: where the limit stops *protecting* (`(1-utilization) x K / (ip_rate x cost_multiplier x mean_cost)`, about 5 bots by default) and where it stops *binding* (about 50). | `botcount.png` |
| `sensitivity` | Do the defense rankings survive changing assumptions one at a time? | `sensitivity.png` |
| `demo` | One time series (queue length, legit goodput) for the slides. | `demo.png`, `demo_series.csv` |

## Using your cost model with the simulator

The simulator is *normalised*: capacity is set from legitimate load, and the attack is expressed
as multiples of it. To connect it to your cost-model spreadsheet:

* the cost model's **amplification** (provider cost per attacker request vs. normal) is
  `cost_multiplier`;
* the attacker request volume relative to normal traffic is `attack_ratio`;
* your cost model's **bots needed** for a given per-IP limit is checked by `botcount` (the dashed
  line marks where per-bot rate equals `ip_rate`);
* the cost of an **account or key** belongs in the `identity` experiment (x-axis = accounts the
  attacker can afford).

## Parameter reference (`Config`)

Defaults are in `sim.py`. The ones that matter most:

| Field | Default | Notes |
|---|---|---|
| `utilization` | 0.5 | legitimate load / capacity |
| `attack_ratio`, `cost_multiplier` | 0.0, 10 | attacker request rate vs legit; cost vs a normal request |
| `n_bots`, `proxy_pool` | 1000, 100000 | fixed-botnet size; rotating IP pool |
| `attacker_accounts_few / _many` | 20 / 2000 | account counts in the two proxy scenarios |
| `ip_rate`, `ip_burst` | 0.5 req/s, 5 | per-IP bucket |
| `acct_rate`, `acct_burst` | 0.2 req/s, 5 | per-account request bucket |
| `acct_token_rate`, `acct_token_burst` | 100 tok/s, 12000 | per-account token bucket. **Keep the burst above your largest legitimate and attack request cost.** A request costing more than the burst can never be admitted, so a small burst silently acts as a size cap (see the `acct_token_burst` panel in `sensitivity.png`). |
| `tenant_limit_mult` | 10 | org account gets 10x limits and fair-share weight |
| `output_cap` | 1500 | tokens |
| `request_timeout`, `queue_limit` | 30 s, 500 | |
| `users_per_ip` | 5 | NAT sharing |

## Limitations (say these in the report)

* **No GPU model.** Capacity is a single token rate; there is no batching, KV cache, prefill/decode
  split or autoscaling. Real inference costs are not linear in tokens.
* **Cost multiplier is an assumption**, motivated by Sponge Examples (about 30x latency/energy) and
  OverThink (up to 46x reasoning tokens), not measured on any production system.
* **Attackers are non-adaptive** (constant rate, no probing of limits) and **defenses are static**
  (no learned anomaly detection, no CAPTCHAs/proof-of-work, no per-key anomaly or spend caps).
* **Tick-level approximations:** buckets refill once per tick and admit a prefix of each tick's
  arrivals; fair scheduling is max-min per tick rather than a true virtual-time VTC; fair queue
  overflow is unweighted.
* **Synthetic legitimate traffic** (Poisson, lognormal sizes, equal-rate users). Real traffic is
  burstier and heavier-tailed.
* **Latency resolution is one second.**
* **`stolen_key` has no defense that works here by design**: protecting the credential owner needs
  per-key anomaly detection or spend caps, which are not implemented (a good extension).

## Extending it

* **New defense:** add the name to `DEFENSE_NAMES`, apply it in the admission loop (or scheduler) in
  `run_simulation`, add a test to `test_sim.py`, and add a preset in `experiments.py`.
* **New attacker scenario:** add it to `SCENARIOS`, assign `(ip, account)` in the attacker-generation
  block, and add a label in `SCENARIO_LABELS`.
* **Adaptive attacker:** let attack rate per identity track the active limit (stay just under it) and
  see whether defenses still help.
* **Exact VTC:** replace `serve_fair` with per-account virtual counters and a priority pick per request.

## Troubleshooting

* `unresolved_legit` is non-zero: an accounting bug. Do not use those results; run the tests.
* A defense shows exactly 1.00 everywhere: check for an artefact (for example a token burst below the
  attack request cost) before believing it.
* Runs are slow: reduce `--seeds`, shorten with `--set duration=200 --set attack_start=50`, or raise
  `--workers`.
* `ModuleNotFoundError`: activate the virtual environment and reinstall `requirements.txt`.