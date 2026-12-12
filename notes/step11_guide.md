# Step 11 guide: completion time from logs

Run everything from the repo root, venv active.

## 1. Where the files go

| File | Exact path in the repo |
|---|---|
| compute_times.py | src/compute_times.py |
| test_compute_times.py | scripts/test_compute_times.py |

    cp ~/Downloads/compute_times.py src/
    cp ~/Downloads/test_compute_times.py scripts/
    python -m scripts.test_compute_times

Expected last line: ALL STEP 11 CHECKS PASSED. (It uses fabricated logs in a temporary folder and writes nothing into your repo.)

New files that the program creates (all under results/):

    results/E2_network/E2_summary_A.csv
    results/E2_network/E2_time_to_target_A.png
    results/E2_network/E2_round_time_A.png
    results/E2_network/E2_validation_A.csv
    results/E3_clientspeed/E3_summary_A.csv
    results/E3_clientspeed/E3_round_time_A.png
    results/E3_clientspeed/E3_straggler_wait_A.png

## 2. Part 3 of the plan first: validate the calculation against the real emulated runs

Reference = the Step 9 net0 process run. Emulated = the four Step 10 runs. All on the same machine and the same pcheck config.

    REF=$(ls -d logs/*pcheck_s1__net0_proc | tail -1)
    python -m src.compute_times validate --tier A --reference "$REF" \
      --emulated $(ls -d logs/*pcheck_s1__bw10_proc | tail -1) \
      --emulated $(ls -d logs/*pcheck_s1__bw10-d50_proc | tail -1) \
      --emulated $(ls -d logs/*pcheck_s1__slow2x2_proc | tail -1) \
      --emulated $(ls -d logs/*pcheck_s1__bw10-d50-slow2x2_proc | tail -1)

How it works: for each emulated run it predicts the total time from the REFERENCE logs (compute times and bytes, plus the formula) plus the reference's own overhead per round (evaluation, aggregation, messages, start-up). It compares that with the measured total. The plan allows "a few percent": the default tolerance is 5 percent (--tol 0.05).

Columns in results/E2_network/E2_validation_A.csv:
- rel_error_pct: prediction from the reference run vs the measured total. This decides PASS or FAIL.
- model_only_error_pct: the same, but using the emulated run's OWN compute times. It isolates the formula from run-to-run noise.
- ref_overhead_mean_s and own_overhead_mean_s: the overhead per round of the reference and of the emulated run. They should be close.

If a condition FAILS, find the cause before using the grid:
- rel_error large, model_only_error small: the compute times of the two real runs differ (a loaded VM). Run both again with nothing else running, or use a quieter machine.
- both large, and own_overhead far from ref_overhead: the pauses or the formula are wrong. Run python -m scripts.check_emulation_logs --run <emulated run> and send me the output.

## 3. Quick pipeline test with the small runs (optional, 10 seconds)

    python -m src.compute_times grid --tier Atest --run fedavg=$(ls -d logs/*pcheck_s1__net0_proc | tail -1)

It writes files with the tier name Atest (E2_summary_Atest.csv ...). Delete them afterwards:

    rm results/E2_network/*Atest* results/E3_clientspeed/*Atest*

## 4. The real grid with the E1 baseline runs

Pass one run per method. Both must be on the SAME machine (the E1 runs from Colab). Each folder needs rounds.csv, clients.csv and env.txt. Find them with:

    ls logs/ | grep -E "fedavg|osfed"

Then (replace the two folder names):

    python -m src.compute_times grid --tier A \
      --run fedavg=logs/<fedavg_full_run_folder> \
      --run osfed=logs/<osfed_ec0_full_run_folder>

The program prints the runs, their best accuracy, the hardware they were measured on (it warns if the two differ) and the target accuracy. The default target is "auto": 0.95 x the lowest best accuracy of the runs, so every method can reach it. Use --target 0.40 to set your own value. With your E1 numbers (FedAvg 0.6584, OS-Fed ec0 0.4350) auto gives about 0.41.

Defaults: bandwidth no limit, 100, 10, 1 Mbps; delay 0, 50, 200 ms (12 network conditions); slow-client settings 2x2, 2x4, 5x2, 5x4 with and without the network bw10-d50. Change them with --e2-bw, --e2-delay, --slow, --e3-net.

Reading the tables (summary CSV columns): mean_round_s, total_time_h, mean_straggler_wait_s, mean_download_s, mean_upload_s, upload_MB_per_round, download_MB_per_round, final_acc, target_acc, round_reached, time_to_target_s. An empty time_to_target means the run never reached the target.

What to expect and say in the report:
- With no network limit FedAvg can be faster per round, because OS-Fed adds snapshot optimization time.
- At low bandwidth OS-Fed's tiny upload helps, but clients still download the full model each round, so the saving is limited by the download.
- A slow client makes every method wait for it: the straggler wait grows with the factor, and it does not depend on the method's message size.
- Accuracy does not change with the condition. Only time does.

## 5. Notes to add to notes/decisions.md

| # | Item | Decision |
|---|---|---|
| D25 | Time model | Client time = download + compute x slowdown + upload. Round time = slowest client. Straggler wait = slowest minus fastest client. Each client has its own link and device; the server link is not a bottleneck. Server evaluation and aggregation time is not included (the --server-overhead option can add a constant) |
| D26 | Target accuracy | auto = 0.95 x the lowest best accuracy among the compared runs (or the value you pass with --target). Time to target = total time up to the first round that reaches it |
| D27 | Source of compute times and validation | Compute times and bytes come from the E1 logs (both methods on the same machine). The calculation is validated against 4 really emulated runs of the pcheck config with a 5 percent tolerance |

## 6. Commit

    git add src/compute_times.py scripts/test_compute_times.py results/E2_network results/E3_clientspeed notes/decisions.md notes/run_log.md
    git commit -m "phase5: completion times"
    git push
