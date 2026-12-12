"""Step 12 check: are the Tier B runs complete and comparable?

    python -m scripts.check_tierb_runs --fedavg logs/<B_fedavg run> --osfed logs/<B_osfed run> [--osfed ...]

Checks: every run finished all its rounds, all runs have the same number of rounds, the shared settings are
identical, all runs were measured on the same GPU, accuracies are valid numbers. Exit code 0 = PASS, 1 = FAIL.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
import yaml

SHARED = ["tier", "model", "norm", "partition", "n_clients", "rounds", "local_epochs", "batch_size", "lr",
          "lr_schedule", "momentum", "weight_decay", "seed", "samples_per_client"]


def device_of(run: Path) -> str:
    env = run / "env.txt"
    if not env.exists():
        return "unknown"
    device, gpu = "unknown", ""
    for line in env.read_text().splitlines():
        if line.startswith("device:"):
            device = line.split(":", 1)[1].strip()
        elif line.startswith("gpu:"):
            gpu = line.split(":", 1)[1].strip()
    return f"{device} ({gpu})" if gpu else device


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fedavg", required=True)
    ap.add_argument("--osfed", action="append", required=True)
    args = ap.parse_args()
    runs = {"fedavg": Path(args.fedavg)}
    for i, p in enumerate(args.osfed):
        runs[f"osfed{'' if len(args.osfed) == 1 else i + 1}"] = Path(p)

    info, cfgs, rows = {}, {}, []
    for label, p in runs.items():
        cfgs[label] = yaml.safe_load((p / "config_used.yaml").read_text())
        r = pd.read_csv(p / "rounds.csv")
        c = pd.read_csv(p / "clients.csv")
        info[label] = r
        rows.append({
            "run": label, "folder": p.name, "rounds_logged": len(r), "rounds_config": cfgs[label]["rounds"],
            "final_acc": round(float(r["test_acc"].iloc[-1]), 4), "best_acc": round(float(r["test_acc"].max()), 4),
            "total_time_h": round(float(r["round_wall_s"].sum()) / 3600, 2),
            "mean_round_s": round(float(r["round_wall_s"].mean()), 1),
            "upload_MB_per_round": round(float(r["upload_bytes_total"].mean()) / 1e6, 3),
            "download_MB_per_round": round(float(r["download_bytes_total"].mean()) / 1e6, 1),
            "device": device_of(p),
        })
    table = pd.DataFrame(rows)
    print(table.to_string(index=False), "\n")

    checks = []
    checks.append(("every run finished all its rounds",
                   all(row["rounds_logged"] == row["rounds_config"] for row in rows)))
    checks.append(("all runs have the same number of rounds", len({row["rounds_logged"] for row in rows}) == 1))
    base = cfgs["fedavg"]
    diffs = [(k, base.get(k), cfgs[l].get(k)) for l in cfgs if l != "fedavg" for k in SHARED if base.get(k) != cfgs[l].get(k)]
    for k, a, b in diffs:
        print(f"   setting differs: {k}: fedavg={a!r} other={b!r}")
    checks.append(("shared settings are identical (model, norm, partition, rounds, epochs, lr, seed ...)", not diffs))
    checks.append(("all runs were measured on the same device", len({row["device"] for row in rows}) == 1))
    checks.append(("accuracies are valid numbers", all(r["test_acc"].notna().all() and r["test_loss"].notna().all()
                                                       for r in info.values())))
    checks.append(("final accuracy is clearly above 10 percent", all(row["final_acc"] > 0.15 for row in rows)))
    ok_all = True
    for name, ok in checks:
        ok_all &= bool(ok)
        print(f"{'PASS' if ok else 'FAIL'}  {name}")
    print("\nOVERALL:", "PASS" if ok_all else "FAIL")
    sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
