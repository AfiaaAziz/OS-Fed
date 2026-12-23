"""Figures for the paper (PDF, one IEEE column wide), made only from logs/ and results/.

    python report/make_figures.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "report" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "legend.fontsize": 7, "lines.linewidth": 1.3,
                     "axes.grid": True, "grid.alpha": 0.3, "pdf.fonttype": 42})
FED, OLD, NEW, EC, EC2 = "#0072B2", "#999999", "#D55E00", "#009E73", "#CC79A7"
CNN = [("FedAvg", "20261219_A_fedavg_cnn_noniid_wavg_s1__net0", FED, "-"),
       ("OS-Fed, tuned", "20261219_A_osfed_cnn_noniid_g4ec0_init01it200_s1__net0", NEW, "-"),
       ("OS-Fed, initial", "20261219_A_osfed_cnn_noniid_g4ec0_s1__net0", OLD, "-"),
       ("OS-Fed, initial + EC", "20261219_A_osfed_cnn_noniid_g4ec1_s1__net0", EC, ":"),
       ("OS-Fed, tuned + EC", "20261220_A_osfed_cnn_noniid_g4ec1_init01it200_s1__net0", EC2, "--")]
RES = [("FedAvg", "20261213_B_fedavg_resnet18_noniid_wavg_s1__net0", FED, "-"),
       ("OS-Fed, tuned", "20261219_B_osfed_resnet18_noniid_g4ec0_init01it200_s1__net0", NEW, "-"),
       ("OS-Fed, initial", "20261219_B_osfed_resnet18_noniid_g4ec0_s1__net0", OLD, "-")]


def rounds(run: str) -> pd.DataFrame:
    return pd.read_csv(ROOT / "logs" / run / "rounds.csv")


def save(fig, name: str) -> None:
    fig.tight_layout(pad=0.4)
    fig.savefig(OUT / name)
    plt.close(fig)
    print("saved", OUT / name)


for name, runs in (("acc_round_cnn.pdf", CNN), ("acc_round_resnet.pdf", RES)):
    fig, ax = plt.subplots(figsize=(3.45, 2.2))
    for label, run, color, style in runs:
        d = rounds(run)
        ax.plot(d["round"], 100 * d["test_acc"], style, color=color, label=label, lw=0.9 if "EC" in label else 1.3)
    ax.set(xlabel="Communication round", ylabel="Test accuracy (%)", ylim=(0, 100))
    ax.legend(ncol=2, loc="upper center")
    save(fig, name)

fig, axes = plt.subplots(1, 2, figsize=(3.45, 2.1), sharey=True)
for label, run, color, style in CNN[:2]:
    d = rounds(run)
    up, both = d["upload_bytes_total"], d["upload_bytes_total"] + d["download_bytes_total"]
    for ax, b in zip(axes, (up, both)):
        ax.plot(b.cumsum() / 1e6, 100 * d["test_acc"], style, color=color, label=label)
for ax, title in zip(axes, ("Upload only (MB)", "Upload + download (MB)")):
    ax.set_xscale("log")
    ax.set_xlabel(title)
axes[0].set_ylabel("Test accuracy (%)")
axes[1].legend(loc="lower right")
save(fig, "acc_traffic_cnn.pdf")

fig, axes = plt.subplots(1, 2, figsize=(3.45, 2.1))
for ax, tier, title in zip(axes, "AB", ("Small CNN", "ResNet-18")):
    t = pd.read_csv(ROOT / "results" / "E2_network" / f"E2_summary_{tier}.csv")
    for run, label, color, marker in (("fedavg", "FedAvg", FED, "o-"), ("osfed", "OS-Fed, tuned", NEW, "s--")):
        y = [t[(t.run == run) & (t.condition == c)]["mean_round_s"].iloc[0] for c in ("net0", "bw100", "bw10", "bw1")]
        ax.plot(range(4), y, marker, color=color, label=label)
    ax.set_yscale("log")
    ax.set_xticks(range(4), ["none", "100", "10", "1"])
    ax.set_xlabel("Bandwidth limit (Mbps)")
    ax.set_title(title, fontsize=8)
axes[0].set_ylabel("Mean round time (s)")
axes[0].legend(loc="upper left")
save(fig, "round_time.pdf")

fig, ax = plt.subplots(figsize=(3.45, 2.0))
for label, run, color, style in CNN[1:]:
    d = rounds(run)
    ax.plot(d["round"], 100 * (1 - d["match_loss_mean"]), style, color=color, label=label)
ax.set(xlabel="Communication round", ylabel="Update captured (%)", ylim=(0, 100))
ax.legend(loc="upper center")
save(fig, "captured_cnn.pdf")
