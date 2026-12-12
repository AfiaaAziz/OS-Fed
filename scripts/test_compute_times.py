"""Step 11 checks. No real logs needed (fabricated ones are made in a temporary folder).

    python -m scripts.test_compute_times
"""
from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from src.compute_times import (auto_target, e2_conditions, e3_conditions, main, message_seconds, round_times,
                               time_to_target)
from src.network import parse_condition, transfer_seconds


def hand_clients() -> pd.DataFrame:
    rows = []
    for r in (1, 2):
        for cid, comp in ((0, 3.0), (1, 5.0)):
            rows.append(dict(round=r, client_id=cid, compute_s=comp, upload_bytes=1_000_000, download_bytes=1_000_000))
    return pd.DataFrame(rows)


def test_hand_example() -> None:
    c = hand_clients()
    # 1,000,000 bytes at 8 Mbps = 1.0 s per message
    rt = round_times(c, parse_condition("bw8"))
    assert list(rt["round_time_s"]) == [7.0, 7.0], rt                      # client 1: 1 + 5 + 1
    assert list(rt["straggler_wait_s"]) == [2.0, 2.0], rt                  # 7 - 5
    rt = round_times(c, parse_condition("bw8-slow1x2"))                    # client 1 is 2x slower
    assert list(rt["round_time_s"]) == [12.0, 12.0], rt                    # 1 + 10 + 1
    assert list(rt["straggler_wait_s"]) == [7.0, 7.0], rt                  # 12 - 5
    rt = round_times(c, parse_condition("net0"))
    assert list(rt["round_time_s"]) == [5.0, 5.0], rt                      # no network: slowest compute
    rt = round_times(c, parse_condition("d200"))                           # delay only: 0.2 + 5 + 0.2
    assert np.allclose(rt["round_time_s"], 5.4), rt
    rt = round_times(c, parse_condition("bw8"), server_overhead_s=1.5)
    assert list(rt["round_time_s"]) == [8.5, 8.5] and list(rt["straggler_wait_s"]) == [2.0, 2.0]
    print("PASS hand example: bw8 -> 7 s, bw8-slow1x2 -> 12 s (wait 7 s), net0 -> 5 s, d200 -> 5.4 s, overhead +1.5 s")


def test_target_and_formula() -> None:
    rt = round_times(hand_clients(), parse_condition("bw8"))
    rounds = pd.DataFrame({"round": [1, 2], "test_acc": [0.2, 0.5]})
    assert time_to_target(rounds, rt, 0.5) == (2, 14.0)                    # 7 + 7
    assert time_to_target(rounds, rt, 0.9) == (None, None)
    s = pd.Series([0, 1, 12_288, 2_180_392, 44_730_000])
    for bw, d in ((None, 0.0), (10.0, 50.0), (1.0, 200.0), (0.5, 0.0)):
        got = message_seconds(s, bw, d)
        want = [transfer_seconds(int(b), bw, d) for b in s]
        assert np.allclose(got, want), (bw, d)
    assert e2_conditions([100, 10, 1], [0, 50, 200])[:4] == ["net0", "d50", "d200", "bw100"]
    assert len(e2_conditions([100, 10, 1], [0, 50, 200])) == 12 and "bw1-d200" in e2_conditions([100, 10, 1], [0, 50, 200])
    assert e3_conditions(["net0", "bw10-d50"], ["slow2x2", "slow5x4"]) == [
        "net0", "slow2x2", "slow5x4", "bw10-d50", "bw10-d50-slow2x2", "bw10-d50-slow5x4"]
    print("PASS time to target (round 2 = 14 s), vectorised formula == src.network.transfer_seconds, grid code lists")


def make_run(root: Path, name: str, compute: np.ndarray, up: int, down: int, acc: list, extra_round_s: list,
             device: str = "cpu") -> Path:
    """Fabricated run: compute (rounds x clients). round_wall_s = given extra on top of the slowest client."""
    d = root / name
    d.mkdir(parents=True)
    rows, rrows = [], []
    for r in range(compute.shape[0]):
        for c in range(compute.shape[1]):
            rows.append(dict(run_id=name, round=r + 1, client_id=c, n_samples=500, local_train_s=compute[r, c],
                             snapshot_opt_s=0.0, upload_bytes=up, download_bytes=down))
        rrows.append(dict(run_id=name, round=r + 1, test_acc=acc[r], test_loss=1.0, round_wall_s=extra_round_s[r]))
    pd.DataFrame(rows).to_csv(d / "clients.csv", index=False)
    pd.DataFrame(rrows).to_csv(d / "rounds.csv", index=False)
    (d / "env.txt").write_text(f"device: {device}\n")
    return d


def test_grid_end_to_end(tmp: Path) -> None:
    rng = np.random.default_rng(0)
    comp = 3.0 + 0.1 * rng.random((6, 10))
    fed = make_run(tmp, "20261201_A_fedavg_cnn_noniid_wavg_s1__net0", comp, 2_180_392, 2_180_392,
                   [0.2, 0.3, 0.4, 0.5, 0.55, 0.6], [0] * 6)
    osf = make_run(tmp, "20261201_A_osfed_cnn_noniid_g4ec0_s1__net0", comp + 0.5, 12_300, 2_180_392,
                   [0.1, 0.2, 0.3, 0.35, 0.4, 0.45], [0] * 6)
    code = main(["grid", "--tier", "A", "--run", f"fedavg={fed}", "--run", f"osfed={osf}"], root=tmp)
    assert code == 0
    e2 = pd.read_csv(tmp / "results" / "E2_network" / "E2_summary_A.csv")
    e3 = pd.read_csv(tmp / "results" / "E3_clientspeed" / "E3_summary_A.csv")
    for f in ("E2_time_to_target_A.png", "E2_round_time_A.png"):
        assert (tmp / "results" / "E2_network" / f).exists(), f
    for f in ("E3_round_time_A.png", "E3_straggler_wait_A.png"):
        assert (tmp / "results" / "E3_clientspeed" / f).exists(), f
    assert len(e2) == 2 * 12 and len(e3) == 2 * 10, (len(e2), len(e3))

    f1 = e2[(e2["run"] == "fedavg") & (e2["condition"] == "bw1")].iloc[0]
    o1 = e2[(e2["run"] == "osfed") & (e2["condition"] == "bw1")].iloc[0]
    # fedavg at 1 Mbps: 17.44 s down + 17.44 s up + about 3.1 s compute; osfed: 17.44 s down + 0.098 s up + about 3.6 s
    assert abs(f1["mean_round_s"] - (2 * 2_180_392 * 8 / 1e6 + comp.max(axis=1).mean())) < 1e-2, f1["mean_round_s"]
    assert abs(o1["mean_round_s"] - (2_180_392 * 8 / 1e6 + 12_300 * 8 / 1e6 + (comp + 0.5).max(axis=1).mean())) < 1e-2
    assert f1["mean_round_s"] > o1["mean_round_s"]
    # target auto = 0.95 x min(best acc) = 0.95 x 0.45 = 0.4275 -> osfed reaches it at round 6, fedavg at round 4
    assert f1["target_acc"] == 0.4275 and int(f1["round_reached"]) == 4 and int(o1["round_reached"]) == 6
    s0 = e3[(e3["run"] == "fedavg") & (e3["condition"] == "slow5x4")].iloc[0]
    assert s0["mean_straggler_wait_s"] > 5, s0                              # slow clients are 4x: large wait
    print(f"PASS grid end to end: 24 E2 rows, 20 E3 rows, 4 plots; bw1 round: fedavg {f1['mean_round_s']:.1f} s vs "
          f"osfed {o1['mean_round_s']:.1f} s; target {f1['target_acc']} reached at round {int(f1['round_reached'])} "
          f"(fedavg) and {int(o1['round_reached'])} (osfed)")


def test_validate(tmp: Path) -> None:
    rng = np.random.default_rng(1)
    comp = 3.0 + 0.1 * rng.random((3, 10))
    overhead = [8.0, 2.0, 2.0]                                              # round 1 includes process start-up
    acc = [0.2, 0.3, 0.4]
    ref = make_run(tmp, "20261201_A_fedavg_cnn_noniid_pcheck_s1__net0_proc", comp, 2_180_392, 2_180_392, acc,
                   list(comp.max(axis=1) + overhead))
    # emulated run that really paused (same compute, round time = formula + overhead): should PASS
    cfg = parse_condition("bw10-d50-slow2x2")
    good_rt = round_times(pd.read_csv(ref / "clients.csv").assign(compute_s=lambda d: d["local_train_s"]), cfg)
    good = make_run(tmp, "20261201_A_fedavg_cnn_noniid_pcheck_s1__bw10-d50-slow2x2_proc", comp, 2_180_392, 2_180_392,
                    acc, list(good_rt["round_time_s"].values + np.array(overhead)))
    # emulated run that did NOT pause although the condition says bw10: should FAIL
    bad = make_run(tmp, "20261201_A_fedavg_cnn_noniid_pcheck_s1__bw10_proc", comp, 2_180_392, 2_180_392, acc,
                   list(comp.max(axis=1) + overhead))
    assert main(["validate", "--tier", "A", "--reference", str(ref), "--emulated", str(good)], root=tmp) == 0
    assert main(["validate", "--tier", "A", "--reference", str(ref), "--emulated", str(bad)], root=tmp) == 1
    v = pd.read_csv(tmp / "results" / "E2_network" / "E2_validation_A.csv")
    assert v.iloc[0]["result"] == "FAIL" and abs(v.iloc[0]["rel_error_pct"]) > 5
    print("PASS validate: a really paused run is within 5 percent, a run without pauses is reported as FAIL")


if __name__ == "__main__":
    test_hand_example()
    test_target_and_formula()
    with tempfile.TemporaryDirectory() as t:
        test_grid_end_to_end(Path(t))
    with tempfile.TemporaryDirectory() as t:
        test_validate(Path(t))
    print("\nALL STEP 11 CHECKS PASSED")
