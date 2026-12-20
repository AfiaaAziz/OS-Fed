"""Results of the small CNN over training seeds 1, 2 and 3, made only from logs/.

    python -m scripts.seed_summary

Writes results/seeds/seed_accuracy.csv and results/seeds/seed_times.csv.
"""
from pathlib import Path

import pandas as pd

from src.compute_times import load_run, summarize

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "seeds"
RUNS = {
    "fedavg": ["20261219_A_fedavg_cnn_noniid_wavg_s1__net0",
               "20261220_A_fedavg_cnn_noniid_wavg_s2__net0",
               "20261220_A_fedavg_cnn_noniid_wavg_s3__net0"],
    "osfed_initial": ["20261219_A_osfed_cnn_noniid_g4ec0_s1__net0",
                      "20261220_A_osfed_cnn_noniid_g4ec0_s2__net0",
                      "20261220_A_osfed_cnn_noniid_g4ec0_s3__net0"],
    "osfed_tuned": ["20261219_A_osfed_cnn_noniid_g4ec0_init01it200_s1__net0",
                    "20261220_A_osfed_cnn_noniid_g4ec0_init01it200_s2__net0",
                    "20261220_A_osfed_cnn_noniid_g4ec0_init01it200_s3__net0"],
    "osfed_tuned_ec": ["20261220_A_osfed_cnn_noniid_g4ec1_init01it200_s1__net0",
                       "20261220_A_osfed_cnn_noniid_g4ec1_init01it200_s2__net0",
                       "20261220_A_osfed_cnn_noniid_g4ec1_init01it200_s3__net0"],
}
CONDITIONS = ["net0", "bw100", "bw10", "bw1", "bw100-up10", "bw100-up5", "bw100-up1", "bw100-up0.5", "bw100-up0.1"]
TARGETS = [0.40, 0.45, 0.483]


def main() -> None:
    acc, times = [], []
    for method, names in RUNS.items():
        for seed, name in enumerate(names, 1):
            path = ROOT / "logs" / name
            r = pd.read_csv(path / "rounds.csv")
            traffic = (r["upload_bytes_total"] + r["download_bytes_total"]).cumsum() / 1e6
            row = {"method": method, "seed": seed, "rounds": len(r), "final_acc_pct": 100 * r["test_acc"].iloc[-1]}
            # best_acc_pct is picked with the test set: it shows instability and is not a result to compare
            row["best_acc_pct"] = 100 * r["test_acc"].max()
            row["best_round"] = int(r["round"][r["test_acc"].idxmax()])
            row["mean_change_last50_pts"] = round(100 * r["test_acc"].diff().abs().tail(50).mean(), 2)
            for t in TARGETS:
                hit = r.index[r["test_acc"] >= t]
                row[f"round_to_{100 * t:g}"] = int(r["round"][hit[0]]) if len(hit) else None
                row[f"traffic_MB_to_{100 * t:g}"] = round(traffic[hit[0]], 1) if len(hit) else None
            if "match_loss_mean" in r:
                row["captured_pct"] = round(100 * (1 - r["match_loss_mean"].mean()), 1)
            row["snapshot_s"] = round(pd.read_csv(path / "clients.csv")["snapshot_opt_s"].mean(), 3)
            acc.append(row)
            run = load_run(method, path)
            for code in CONDITIONS:
                for t in TARGETS:
                    s = summarize(run, code, "seeds", t, 0.0)
                    times.append({"method": method, "seed": seed, "condition": code, "target_acc": t,
                                  "mean_round_s": s["mean_round_s"], "time_to_target_s": s["time_to_target_s"]})
    acc, times = pd.DataFrame(acc), pd.DataFrame(times)
    OUT.mkdir(parents=True, exist_ok=True)
    acc.to_csv(OUT / "seed_accuracy.csv", index=False)
    times.to_csv(OUT / "seed_times.csv", index=False)
    print(acc.to_string(index=False))
    print("\nFinal test accuracy (%), mean and sample standard deviation over seeds 1-3:")
    print(acc.groupby("method")["final_acc_pct"].agg(["mean", "std"]).round(2).to_string())
    print("\nCalculated seconds to the target, per seed:")
    print(times.pivot_table(index=["target_acc", "condition"], columns=["method", "seed"],
                            values="time_to_target_s", sort=False).round(1).to_string())
    print(f"\nsaved seed_accuracy.csv and seed_times.csv in {OUT}")


if __name__ == "__main__":
    main()
