"""Completion time from logs (Step 11).

Idea: bandwidth and delay change TIME, not accuracy (no dropped messages). So we train once, log each
client's compute time and message bytes, and CALCULATE the round time for any condition:

    client time    = download time + compute time x slowdown + upload time
    round time     = largest client time        (synchronous round: the server waits for the slowest client)
    straggler wait = slowest client time - fastest client time
    transfer time of one message = bytes x 8 / (Mbps x 1e6) + delay        (same formula as src/network.py)

Three commands (run from the project root):

  grid      tables and plots for E2 (bandwidth, delay) and E3 (slow clients)
            python -m src.compute_times grid --tier A --run fedavg=logs/<run> --run osfed=logs/<run>

  validate  compare the calculation with really emulated runs (Step 10) on the small CNN
            python -m src.compute_times validate --tier A --reference logs/<net0_proc_run> \
                   --emulated logs/<bw10_proc_run> --emulated logs/<slow2x2_proc_run> ...

  uplink    E2 again, but uploads are slower than downloads (time to several target accuracies)
            python -m src.compute_times uplink --tier A --targets 0.30,0.40,0.45 --run fedavg=logs/<run> \
                   --run osfed=logs/<run>

Outputs (names follow section 18 of the plan):
  results/E2_network/E2_summary_<tier>.csv, E2_time_to_target_<tier>.png, E2_round_time_<tier>.png,
  results/E2_network/E2_validation_<tier>.csv
  results/E3_clientspeed/E3_summary_<tier>.csv, E3_round_time_<tier>.png, E3_straggler_wait_<tier>.png

Model assumptions (write them in the report): each client has its own link and its own device, the server link
is not a bottleneck, compute times come from the logs, the server's evaluation/aggregation time is NOT included
(use --server-overhead to add a constant per round), no dropped messages.
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from src.network import NetworkConfig, parse_condition, slow_client_ids

ROUND_COLS = ["round", "test_acc", "round_wall_s"]
CLIENT_COLS = ["round", "client_id", "local_train_s", "upload_bytes", "download_bytes"]


# ------------------------------------------------------------------ loading
@dataclass
class Run:
    label: str
    path: Path
    rounds: pd.DataFrame
    clients: pd.DataFrame      # with compute_s added
    device: str

    @property
    def n_clients(self) -> int:
        return int(self.clients["client_id"].nunique())


def read_device(run_dir: Path) -> str:
    env = run_dir / "env.txt"
    if not env.exists():
        return "unknown"
    device, gpu = "unknown", ""
    for line in env.read_text().splitlines():
        if line.startswith("device:"):
            device = line.split(":", 1)[1].strip()
        elif line.startswith("gpu:"):
            gpu = line.split(":", 1)[1].strip()
    return f"{device} ({gpu})" if gpu else device


def load_run(label: str, path: str | Path) -> Run:
    p = Path(path)
    rounds = pd.read_csv(p / "rounds.csv")
    clients = pd.read_csv(p / "clients.csv")
    for cols, df, name in ((ROUND_COLS, rounds, "rounds.csv"), (CLIENT_COLS, clients, "clients.csv")):
        miss = [c for c in cols if c not in df.columns]
        if miss:
            raise SystemExit(f"{p}/{name} is missing columns {miss}")
    if "snapshot_opt_s" not in clients.columns:
        clients["snapshot_opt_s"] = 0.0
    clients["compute_s"] = clients["local_train_s"] + clients["snapshot_opt_s"].fillna(0.0)
    clients = clients.sort_values(["round", "client_id"]).reset_index(drop=True)
    ids = sorted(clients["client_id"].unique())
    if ids != list(range(len(ids))):
        raise SystemExit(f"{p}: client ids must be 0..n-1, found {ids}")
    missing_rounds = set(rounds["round"]) - set(clients["round"])
    if missing_rounds:
        raise SystemExit(f"{p}: clients.csv has no rows for rounds {sorted(missing_rounds)[:5]}")
    return Run(label, p, rounds, clients, read_device(p))


def condition_from_run(run_dir: Path) -> str:
    cond = Path(run_dir).name.split("__")[-1]
    return cond[:-5] if cond.endswith("_proc") else cond


# ------------------------------------------------------------------ the calculation
def message_seconds(n_bytes: pd.Series, bandwidth_mbps: Optional[float], delay_ms: float) -> pd.Series:
    """Vectorised version of src.network.transfer_seconds."""
    t = pd.Series(delay_ms / 1000.0, index=n_bytes.index, dtype=float)
    if bandwidth_mbps is not None:
        t = t + n_bytes.astype(float) * 8.0 / (bandwidth_mbps * 1e6)
    return t


def per_client_times(clients: pd.DataFrame, cfg: NetworkConfig) -> pd.DataFrame:
    n = int(clients["client_id"].nunique())
    slow = set(slow_client_ids(cfg.n_slow, n))
    factor = np.where(clients["client_id"].isin(slow), cfg.slow_factor, 1.0)
    out = clients.copy()
    out["down_s"] = message_seconds(out["download_bytes"], cfg.bandwidth_mbps, cfg.delay_ms)
    out["up_s"] = message_seconds(out["upload_bytes"], cfg.upload_bandwidth_mbps, cfg.delay_ms)
    out["eff_compute_s"] = out["compute_s"] * factor
    out["client_total_s"] = out["down_s"] + out["eff_compute_s"] + out["up_s"]
    return out


def round_times(clients: pd.DataFrame, cfg: NetworkConfig, server_overhead_s: float = 0.0) -> pd.DataFrame:
    """One row per round: round_time_s, straggler_wait_s, mean_download_s, mean_upload_s, max_compute_s."""
    t = per_client_times(clients, cfg)
    g = t.groupby("round")
    out = pd.DataFrame({
        "round_time_s": g["client_total_s"].max() + server_overhead_s,
        "fastest_client_s": g["client_total_s"].min(),
        "mean_download_s": g["down_s"].mean(),
        "mean_upload_s": g["up_s"].mean(),
        "max_compute_s": g["eff_compute_s"].max(),
    })
    out["straggler_wait_s"] = out["round_time_s"] - server_overhead_s - out["fastest_client_s"]
    return out


def time_to_target(rounds: pd.DataFrame, rt: pd.DataFrame, target: float) -> Tuple[Optional[int], Optional[float]]:
    """First round with test_acc >= target, and the total time up to and including that round."""
    acc = rounds.set_index("round")["test_acc"]
    hit = acc[acc >= target]
    if hit.empty:
        return None, None
    r = int(hit.index[0])
    return r, float(rt["round_time_s"].cumsum().loc[r])


def auto_target(runs: Sequence[Run], fraction: float = 0.95) -> float:
    """Target every run can reach: fraction x the lowest of the runs' best accuracies."""
    return round(fraction * min(float(r.rounds["test_acc"].max()) for r in runs), 4)


# ------------------------------------------------------------------ condition grids
def fmt(x: float) -> str:
    return f"{x:g}"


def e2_conditions(bandwidths: Sequence[float], delays: Sequence[float]) -> List[str]:
    codes = []
    for bw in [None] + list(bandwidths):
        for d in delays:
            toks = ([f"bw{fmt(bw)}"] if bw is not None else []) + ([f"d{fmt(d)}"] if d else [])
            codes.append("-".join(toks) if toks else "net0")
    return codes


def e3_conditions(nets: Sequence[str], slows: Sequence[str]) -> List[str]:
    codes = []
    for net in nets:
        codes.append(net)
        for s in slows:
            codes.append(s if net == "net0" else f"{net}-{s}")
    return codes


def summarize(run: Run, code: str, experiment: str, target: float, server_overhead_s: float) -> Optional[dict]:
    cfg = parse_condition(code)
    if cfg.n_slow > run.n_clients:
        print(f"  skip {code} for {run.label}: only {run.n_clients} clients")
        return None
    rt = round_times(run.clients, cfg, server_overhead_s)
    r_hit, t_hit = time_to_target(run.rounds, rt, target)
    up_round = run.clients.groupby("round")["upload_bytes"].sum().mean()
    down_round = run.clients.groupby("round")["download_bytes"].sum().mean()
    total = float(rt["round_time_s"].sum())
    return {
        "experiment": experiment, "run": run.label, "condition": code,
        "bandwidth_mbps": cfg.bandwidth_mbps, "delay_ms": cfg.delay_ms,
        "n_slow": cfg.n_slow, "slow_factor": cfg.slow_factor,
        "rounds": len(rt), "total_time_s": round(total, 2), "total_time_h": round(total / 3600, 3),
        "mean_round_s": round(float(rt["round_time_s"].mean()), 3),
        "mean_straggler_wait_s": round(float(rt["straggler_wait_s"].mean()), 3),
        "mean_download_s": round(float(rt["mean_download_s"].mean()), 3),
        "mean_upload_s": round(float(rt["mean_upload_s"].mean()), 3),
        "upload_MB_per_round": round(up_round / 1e6, 4), "download_MB_per_round": round(down_round / 1e6, 4),
        "final_acc": round(float(run.rounds["test_acc"].iloc[-1]), 4),
        "target_acc": target, "round_reached": r_hit,
        "time_to_target_s": None if t_hit is None else round(t_hit, 2),
        "time_to_target_h": None if t_hit is None else round(t_hit / 3600, 3),
    }


def build_table(runs: Sequence[Run], codes: Sequence[str], experiment: str, target: float,
                server_overhead_s: float) -> pd.DataFrame:
    rows = []
    for run in runs:
        for code in codes:
            row = summarize(run, code, experiment, target, server_overhead_s)
            if row:
                rows.append(row)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ plots
def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def plot_e2(df: pd.DataFrame, bandwidths: Sequence[float], delays: Sequence[float], out_dir: Path, tier: str) -> None:
    plt = _plt()
    labels = ["no limit"] + [f"{fmt(b)} Mbps" for b in bandwidths]
    bw_values = [None] + list(bandwidths)
    for metric, scale, ylabel, fname in (
            ("time_to_target_s", 1 / 60, "time to target accuracy (minutes)", f"E2_time_to_target_{tier}.png"),
            ("mean_round_s", 1.0, "mean round time (seconds)", f"E2_round_time_{tier}.png")):
        fig, axes = plt.subplots(1, len(delays), figsize=(4.2 * len(delays), 4), sharey=True, squeeze=False)
        for ax, d in zip(axes[0], delays):
            for run, sub in df.groupby("run", sort=False):
                ys = []
                for bw in bw_values:
                    m = sub[(sub["delay_ms"] == d) & (sub["bandwidth_mbps"].isna() if bw is None
                                                      else sub["bandwidth_mbps"] == bw)]
                    ys.append(float(m[metric].iloc[0]) * scale if len(m) and pd.notna(m[metric].iloc[0]) else np.nan)
                ax.plot(range(len(labels)), ys, marker="o", label=run)
            ax.set_xticks(range(len(labels)))
            ax.set_xticklabels(labels, rotation=30)
            ax.set_yscale("log")
            ax.set_title(f"delay {fmt(d)} ms")
            ax.grid(alpha=0.3)
        axes[0][0].set_ylabel(ylabel)
        axes[0][0].legend()
        fig.tight_layout()
        fig.savefig(out_dir / fname, dpi=150)
        plt.close(fig)


def plot_e3(df: pd.DataFrame, nets: Sequence[str], out_dir: Path, tier: str) -> None:
    plt = _plt()
    for metric, ylabel, fname in (("mean_round_s", "mean round time (seconds)", f"E3_round_time_{tier}.png"),
                                  ("mean_straggler_wait_s", "mean straggler wait (seconds)", f"E3_straggler_wait_{tier}.png")):
        fig, axes = plt.subplots(1, len(nets), figsize=(5.5 * len(nets), 4), squeeze=False)
        for ax, net in zip(axes[0], nets):
            sub = df[df["condition"].apply(lambda c: c == net or c.startswith(net + "-slow") or
                                           (net == "net0" and c.startswith("slow")))]
            conds = list(dict.fromkeys(sub["condition"]))
            runs = list(dict.fromkeys(sub["run"]))
            width = 0.8 / max(len(runs), 1)
            for i, run in enumerate(runs):
                vals = [float(sub[(sub["run"] == run) & (sub["condition"] == c)][metric].iloc[0]) for c in conds]
                ax.bar(np.arange(len(conds)) + i * width, vals, width, label=run)
            ax.set_xticks(np.arange(len(conds)) + width * (len(runs) - 1) / 2)
            ax.set_xticklabels([c.replace(net + "-", "") if c != net else "no slow clients" for c in conds],
                               rotation=30, ha="right")
            ax.set_title(f"network: {net}")
            ax.grid(alpha=0.3, axis="y")
        axes[0][0].set_ylabel(ylabel)
        axes[0][0].legend()
        fig.tight_layout()
        fig.savefig(out_dir / fname, dpi=150)
        plt.close(fig)


# ------------------------------------------------------------------ command: grid
def parse_floats(s: str) -> List[float]:
    return [float(x) for x in s.split(",") if x.strip() != ""]


def run_grid(args, root: Path) -> None:
    runs = []
    for spec in args.run:
        if "=" not in spec:
            raise SystemExit(f"--run needs label=path, got '{spec}'")
        label, path = spec.split("=", 1)
        runs.append(load_run(label, path))
    print("runs:")
    for r in runs:
        print(f"  {r.label:12s} {r.path}  clients={r.n_clients} rounds={len(r.rounds)} "
              f"best_acc={r.rounds['test_acc'].max():.4f}  measured on: {r.device}")
    if len({r.device for r in runs}) > 1:
        print("WARNING: the runs were measured on DIFFERENT hardware. Compute times are not comparable. "
              "Compare methods only when both were run on the same machine.")
    target = auto_target(runs) if args.target == "auto" else float(args.target)
    print(f"target accuracy: {target}  ({'auto: 0.95 x lowest best accuracy' if args.target == 'auto' else 'given'})")

    bws, delays = parse_floats(args.e2_bw), parse_floats(args.e2_delay)
    nets = [n for n in args.e3_net.split(",") if n]
    slows = [s for s in args.slow.split(",") if s]
    e2 = build_table(runs, e2_conditions(bws, delays), "E2", target, args.server_overhead)
    e3 = build_table(runs, e3_conditions(nets, [f"slow{s}" for s in slows]), "E3", target, args.server_overhead)

    d2, d3 = root / "results" / "E2_network", root / "results" / "E3_clientspeed"
    d2.mkdir(parents=True, exist_ok=True)
    d3.mkdir(parents=True, exist_ok=True)
    e2.to_csv(d2 / f"E2_summary_{args.tier}.csv", index=False)
    e3.to_csv(d3 / f"E3_summary_{args.tier}.csv", index=False)
    plot_e2(e2, bws, delays, d2, args.tier)
    plot_e3(e3, nets, d3, args.tier)

    show = ["run", "condition", "mean_round_s", "total_time_h", "round_reached", "time_to_target_h"]
    print("\nE2 (network):\n", e2[show].to_string(index=False))
    print("\nE3 (slow clients):\n", e3[show + ["mean_straggler_wait_s"]].to_string(index=False))
    print(f"\nsaved in {d2} and {d3}")
    print("time_to_target empty = the run never reached the target accuracy")


# ------------------------------------------------------------------ command: uplink
def run_uplink(args, root: Path) -> None:
    runs = [load_run(*spec.split("=", 1)) for spec in args.run]
    if len({r.device for r in runs}) > 1:
        print("WARNING: the runs were measured on DIFFERENT hardware. Compute times are not comparable.")
    ups, targets = parse_floats(args.up), parse_floats(args.targets)
    rows = []
    for up in ups:
        code = f"bw{fmt(args.down)}-up{fmt(up)}"
        for target in targets:
            for run in runs:
                s = summarize(run, code, "E2_uplink", target, 0.0)
                rows.append({"condition": code, "download_mbps": args.down, "upload_mbps": up, "run": run.label,
                             **{k: s[k] for k in ("mean_round_s", "target_acc", "round_reached", "time_to_target_s")}})
    df = pd.DataFrame(rows)
    out = root / "results" / "E2_network"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / f"E2_uplink_{args.tier}.csv", index=False)

    plt = _plt()
    fig, axes = plt.subplots(1, len(targets), figsize=(4.2 * len(targets), 4), sharey=True, squeeze=False)
    for ax, target in zip(axes[0], targets):
        for label, sub in df[df["target_acc"] == target].groupby("run", sort=False):
            ax.plot(range(len(ups)), sub["time_to_target_s"].astype(float), marker="o", label=label)
        ax.set_xticks(range(len(ups)))
        ax.set_xticklabels([fmt(u) for u in ups])
        ax.set_yscale("log")
        ax.set_xlabel("upload speed (Mbps)")
        ax.set_title(f"target accuracy {100 * target:g}%")
        ax.grid(alpha=0.3)
    axes[0][0].set_ylabel(f"time to target (s), download {fmt(args.down)} Mbps")
    axes[0][0].legend()
    fig.tight_layout()
    fig.savefig(out / f"E2_uplink_{args.tier}.png", dpi=150)
    plt.close(fig)

    wide = df.pivot_table(index=["target_acc", "upload_mbps"], columns="run", values="time_to_target_s", sort=False)
    wide["faster"] = wide.idxmin(axis=1)
    print(f"\nCalculated seconds to reach each target accuracy (download {fmt(args.down)} Mbps):\n")
    print(wide.reset_index().to_string(index=False))
    print(f"\nsaved E2_uplink_{args.tier}.csv and E2_uplink_{args.tier}.png in {out}")


# ------------------------------------------------------------------ command: validate
def validate_runs(reference: Run, emulated: Sequence[Run], tol: float) -> pd.DataFrame:
    """Compare the calculation with really emulated runs.

    reference: a REAL run with condition net0 (same config, same machine). Its logs predict the emulated runs.
    overhead per round = measured round time - slowest client compute time of the reference
                         (evaluation, aggregation, message passing, process start-up in round 1)

    formula_error_pct (needs the server_update_s and server_eval_s columns) tests the formula alone: the
    emulated run's own compute times + formula, against its measured round time without the server's own work.
    Round 1 is left out because it also contains the start-up of the client processes.
    """
    ref_cfg = parse_condition("net0")
    ref_rt = round_times(reference.clients, ref_cfg)
    ref_wall = reference.rounds.set_index("round")["round_wall_s"]
    ref_overhead = (ref_wall - ref_rt["round_time_s"]).dropna()
    rows = []
    for em in emulated:
        code = condition_from_run(em.path)
        cfg = parse_condition(code)
        common = sorted(set(em.rounds["round"]) & set(ref_rt.index))
        meas = em.rounds.set_index("round")["round_wall_s"].loc[common]
        # (1) cross-run prediction: reference compute times + formula + reference overhead
        pred = round_times(reference.clients, cfg)["round_time_s"].loc[common] + ref_overhead.loc[common]
        # (2) model-only check: the emulated run's OWN compute times + formula + reference overhead
        own_formula = round_times(em.clients, cfg)["round_time_s"].loc[common]
        own = own_formula + ref_overhead.loc[common]
        own_overhead = meas - own_formula
        err = (pred.sum() - meas.sum()) / meas.sum()
        formula_err = float("nan")
        later = [x for x in common if x > 1]
        if later and {"server_update_s", "server_eval_s"} <= set(em.rounds.columns):
            log = em.rounds.set_index("round").loc[later]
            no_server = (log["round_wall_s"] - log["server_update_s"] - log["server_eval_s"]).sum()
            formula_err = 100 * float((own_formula.loc[later].sum() - no_server) / no_server)
        err_model = (own.sum() - meas.sum()) / meas.sum()
        rows.append({
            "condition": code, "rounds": len(common),
            "measured_total_s": round(float(meas.sum()), 2), "predicted_total_s": round(float(pred.sum()), 2),
            "rel_error_pct": round(100 * float(err), 2),
            "model_only_error_pct": round(100 * float(err_model), 2),
            "formula_error_pct": round(formula_err, 2),
            "ref_overhead_mean_s": round(float(ref_overhead.loc[common].mean()), 2),
            "own_overhead_mean_s": round(float(own_overhead.mean()), 2),
            "tolerance_pct": 100 * tol, "result": "PASS" if abs(err) <= tol else "FAIL",
            "formula_result": "not logged" if formula_err != formula_err else
                              ("PASS" if abs(formula_err) <= 100 * tol else "FAIL"),
        })
    return pd.DataFrame(rows)


def run_validate(args, root: Path) -> int:
    ref = load_run("reference", args.reference)
    ems = [load_run(Path(p).name, p) for p in args.emulated]
    print(f"reference: {ref.path}  (condition {condition_from_run(ref.path)}, measured on {ref.device})")
    if condition_from_run(ref.path) != "net0":
        print("WARNING: the reference run should have condition net0")
    for e in ems:
        if e.device != ref.device:
            print(f"WARNING: {e.path} was measured on {e.device}, the reference on {ref.device}")
    table = validate_runs(ref, ems, args.tol)
    out = root / "results" / "E2_network"
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / f"E2_validation_{args.tier}.csv", index=False)
    print("\n" + table.to_string(index=False))
    print(f"\nsaved {out / f'E2_validation_{args.tier}.csv'}")
    failed = table[table["result"] == "FAIL"]
    if len(failed):
        print("\nSome conditions differ by more than the tolerance. Find the cause BEFORE using the grid:")
        print("  * formula_result PASS -> the formula is right; the two real runs had different compute or server times.")
        print("  * rel_error large but model_only_error small  -> compute times differ between the two real runs "
              "(a loaded machine). Repeat the runs when nothing else is running, or use more rounds.")
        print("  * both large and own_overhead_mean_s far from ref_overhead_mean_s -> the pauses or the formula "
              "are wrong. Run: python -m scripts.check_emulation_logs --run <emulated run>")
        return 1
    print("\nAll conditions are within the tolerance: the calculation can be used for the full grid.")
    return 0


# ------------------------------------------------------------------ CLI
def main(argv: Optional[Sequence[str]] = None, root: Optional[Path] = None) -> int:
    root = root or Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("grid", help="E2 and E3 tables and plots")
    g.add_argument("--tier", default="A")
    g.add_argument("--run", action="append", required=True, help="label=path/to/run, repeat for each method")
    g.add_argument("--target", default="auto", help="target accuracy, or 'auto'")
    g.add_argument("--e2-bw", default="100,10,1", help="Mbps values (no limit is always included)")
    g.add_argument("--e2-delay", default="0,50,200", help="delay values in ms")
    g.add_argument("--e3-net", default="net0,bw10-d50", help="network conditions for the slow-client study")
    g.add_argument("--slow", default="2x2,2x4,5x2,5x4", help="slow settings <n>x<factor>")
    g.add_argument("--server-overhead", type=float, default=0.0, help="constant seconds added to every round")

    u = sub.add_parser("uplink", help="time to target accuracy when uploads are slower than downloads")
    u.add_argument("--tier", default="A")
    u.add_argument("--run", action="append", required=True, help="label=path/to/run, repeat for each method")
    u.add_argument("--targets", default="0.30,0.40,0.45", help="target accuracies")
    u.add_argument("--down", type=float, default=100.0, help="download speed in Mbps")
    u.add_argument("--up", default="10,5,1,0.5,0.1", help="upload speeds in Mbps")

    v = sub.add_parser("validate", help="compare the calculation with really emulated runs")
    v.add_argument("--tier", default="A")
    v.add_argument("--reference", required=True, help="a real net0 run of the same config on the same machine")
    v.add_argument("--emulated", action="append", required=True, help="a really emulated run (repeat)")
    v.add_argument("--tol", type=float, default=0.05, help="allowed relative error of the total time")

    args = ap.parse_args(argv)
    if args.cmd == "grid":
        run_grid(args, root)
        return 0
    if args.cmd == "uplink":
        run_uplink(args, root)
        return 0
    return run_validate(args, root)


if __name__ == "__main__":
    sys.exit(main())
