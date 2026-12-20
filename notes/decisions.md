# Decisions (fill in as you go; never code something the paper does not state before writing it here)

Status: DONE = decided, PROVISIONAL = decided for now, revisit at the step shown, OPEN = not decided yet.

| #   | Item | Decision | Status | Date | Who | Reason / where it is decided |
|-----|------|----------|--------|------|-----|------------------------------|
| D1  | Batch size for local training | 64 | DONE | 2026-11-21 | | Paper does not state it. Common default. |
| D2  | Momentum, weight decay | momentum 0, weight decay 0 (plain SGD) | DONE | 2026-11-21 | | Paper formula Δw = η Σ g is exact only for plain SGD. |
| D3  | Cosine schedule scope | Federated runs: lr 0.01 decays with cosine once per communication round over all rounds. Centralized check: constant 0.01 | DONE | 2026-11-21 | | Paper says "cosine schedule" but not the scope. |
| D4  | Snapshot initialization | random noise | DONE | 2026-11-24 | | Step 8.10 (1 client, 1 round, grid 4): random@50 iters gave best cos_sim 0.767 / lowest match_loss, slightly beating first_client_image. Check supplement. |
| D5  | L-BFGS settings | max_iter 50, lr 1.0, default history | DONE | 2026-11-24 | | Step 8.10: cos_sim kept rising to 50 iters and still ~0.5s on GPU; chosen as cheapest clearly-good. |
| D6  | ε in Eq. 5 | 1e-8 | PROVISIONAL | 2026-11-21 | | Small positive value. Revisit in Step 8. |
| D7  | Label format | Soft-label vector, one entry per class (length 10), M² of them | PROVISIONAL | 2026-11-21 | | Paper says "learnable label embeddings". Check supplement. |
| D8  | Loss L for the synthetic gradient | Cross-entropy with soft labels, mean over samples, same on client and server | PROVISIONAL | 2026-11-21 | | Paper says "a loss function". Mean reduction needed for Eq. 3. |
| D9  | BatchNorm | Tier A: SmallCNN with no BatchNorm. Tier B: GroupNorm, 8 groups, in both methods (used in the 2026-12-13 runs) | PROVISIONAL | 2026-12-13 | | GroupNorm has no running statistics, which a gradient cannot recover. Re-check after reading the supplement. |
| D10 | Preprocessing, augmentation | CIFAR-10 mean/std normalization, no augmentation | DONE | 2026-11-21 | | Paper does not state it. |
| D11 | CIFAR snapshot shape | 3×32×32 | PROVISIONAL | 2026-11-21 | | Inferred from Table 2 (0.12 MB = 10 × 12,288 bytes). Confirm by measuring. |
| D12 | ResNet-18 variant | CIFAR-style: 3×3 first layer, no max-pool. Measured parameters: 11,173,962 (44.73 MB with BatchNorm, 44.70 MB with GroupNorm) | DONE | 2026-11-21 | | Matches the paper's ~44.7 MB per client message. Re-check with your own run of scripts/check_models.py. |
| D13 | Clients per round | All 10 clients every round | DONE | 2026-11-21 | | Paper: C clients per round. |
| D14 | FedAvg weighting | Main: data-size weighted (wavg). Check on small CNN: equal weights (uavg) | DONE | 2026-11-21 | | Proposal says weighted; paper's Eq. 3 is equal-weight. |
| D15 | Minimum client size, Dirichlet split | 100 samples | DONE | 2026-11-21 | | Our choice. |
| D16 | Supplement read | Read (3 pages). It confirms uniform bilinear upsampling as the default. It does NOT state L-BFGS steps or learning rate, snapshot initialization, label form or ResNet-18 normalization, so D4, D5, D7 and D9 stay our own choices. No official code found | DONE | 2026-12-19 | | CVF Open Access supplemental PDF. |
| D17 | Byte counting rule | Main number: payload bytes (tensor data only). Also log wire bytes (torch.save size). Report upload, download and total separately. Paper convention = upload only | DONE | 2026-11-21 | | src/metrics.py payload_bytes and wire_bytes. |
| D18 | Seeds | Partition seed 100 (fixed). Training seeds 1, 2, 3 | DONE | 2026-11-21 | | Same partition for both methods. |
| D19 | Data storage | CIFAR-10 cached as uint8 tensors in data/raw/cifar10_uint8.pt, normalized per batch | DONE | 2026-11-21 | | Speed and RAM (10 client processes later). |
| D20 | Where small-CNN accuracy runs execute | Colab T4 GPU. The Ubuntu VM measured 83 min per round, which is too slow for the full run |
| D21 | Rounds and local epochs for E1 | 100 rounds, 5 local epochs (paper defaults; completed within Colab T4 GPU time budget) |

## Week-4 Gate decision (2026-11-24) — UPDATED after 100-round runs
**Chosen level: OS-Fed WITHOUT error compensation (fallback ladder Level 2).** Reason below.
- Snapshot + multi-grid + server gradient recovery all work. Upload 0.129 MB total / 10 clients = 12,928 B each (~3x32x32 float32 + labels), vs 2.18 MB/client (21.8 MB for 10 clients) FedAvg download — matches paper Table 2 (~0.12 MB).
- Snapshot matching at grid 4, 1 client, 1 round: cos_sim ~0.77 (vs 0.58 grid 1) (Step 8.10). D4=random init, D5=L-BFGS max_iter 50.
- **ec1 (error compensation ON) DIVERGED over 100 rounds**: early-round matching is poor on full-data updates (residual_ratio ~0.99), so the accumulated error e grows unbounded -> test_loss explodes at round ~58 -> NaN -> acc 0.1000. Classic error-feedback blowup under high compression with a small CNN. (run 20261124_A_osfed_cnn_noniid_g4ec1_s1)
- CORRECTION (2026-12-19): the ec0 numbers in the next line come from a separate 20-round run whose learning rate had already decayed to about 0 at round 20. Its logs were not kept, so do not quote them. The committed 100-round run shows at round 20: cos_sim 0.365, residual_ratio 0.926, accuracy 0.369; at round 100: accuracy 0.435.
- **ec0 (no error compensation) is STABLE**: residual recovers to ~0.32 and cos_sim to ~0.95 by round 20, accuracy rising (0.40 at round 20, still climbing), no blowup. (run 20261124_A_osfed_cnn_noniid_g4ec0_s1, 20 rounds)
- DECISION: report ec0 (stable) as our OS-Fed result for the small-CNN tier, labeled "OS-Fed without error compensation (student-scale, reduced)". Stabilizing ec1 (error clipping / server step damping / more L-BFGS iters to cut early residual) is optional improvement work, not required by the gate.
- 20-round ec1 earlier looked fine (0.4363) but 100 rounds revealed the instability — this is why the plan requires the residual_ratio check over many rounds.
| D22 | Link model | Each client has its own link. The server link is not a bottleneck. Every message costs bytes x 8 / (Mbps x 1e6) + delay, using payload bytes. Emulated by time.sleep on one computer |
| D23 | Which clients are slow | The n clients with the highest ids (for slow2x2 with 10 clients: 8 and 9). Extra pause = (factor - 1) x measured compute time |
| D24 | Conditions used | net0, bw100, bw10, bw1, d50, d200, slow2x2, slow5x4 and their combinations. Real emulated runs only for validation (pcheck config). The full grid comes from Step 11 calculation |
| D25 | Time model | Client time = download + compute x slowdown + upload. Round time = slowest client. Straggler wait = slowest minus fastest client. Each client has its own link and device; the server link is not a bottleneck. Server evaluation and aggregation time is not included (the --server-overhead option can add a constant) |
| D26 | Target accuracy | auto = 0.95 x the lowest best accuracy among the compared runs (or the value passed with --target). Time to target = total time up to the first round that reaches it |
| D27 | Source of compute times and validation | Compute times and bytes come from the E1 logs (both methods on the same machine). Validation repeated on 2026-12-20 (4-core VM, 4 FedAvg and 1 OS-Fed emulated runs, 3 rounds each). The formula itself PASSES: using each run's own compute times, it is within 0.1 to 1.5 percent of the measured round time, leaving out round 1 (process start-up) and the server's evaluation time. Predicting one real run from another still FAILS the 5 percent tolerance (6 to 39 percent), because compute and evaluation times change from run to run on this VM. So the grid is a calculation for the logged GPU compute times, not a forecast for another machine |
| D28 | Snapshot safeguards (ours, not in the paper) | L-BFGS uses a strong-Wolfe line search, the best snapshot seen is sent, and a snapshot with match loss >= 1 is replaced by a zero-gradient one of the same size. Reason: in the 2026-12-13 ResNet-18 run 96 of 300 client updates had match loss >= 1 and accuracy stayed at 0.10. All OS-Fed runs before 2026-12-19 were made WITHOUT this fix |
| D29 | Server step size (ours, not in the paper) | server_step, default 1.0 = the paper's update. Small local test (ResNet-18, 2 clients x 640 samples, 1 round, loss on 500 test images, start 2.58): step 1.0 gives 4.71, 0.25 gives 2.62, 0.1 gives 2.39. DECIDED 2026-12-19: 1.0, the paper's value. Kaggle quick runs (ResNet-18, all data, 5 rounds), fall in train_loss from round 1 to 5: step 1.0 0.0864, step 0.25 0.0138, step 0.1 0.0022. The small local test pointed the other way and did not hold on the full data |
| D30 | Snapshot start size and L-BFGS steps (ours, not in the paper) | New setting snapshot_init_scale (default 1.0 = all earlier runs). Test on 2026-12-19: small CNN, CIFAR-10, 4 clients x 2 seeds, 5 local epochs, global model pretrained centrally for 780 batches. Share of the update captured (1 - match loss): scale 1.0 with 50 steps 26.4%, scale 0.1 with 50 steps 40.0%, scale 1.0 with 200 steps 33.8%, scale 0.1 with 200 steps 45.5%. Chosen by match loss, not test accuracy. Full runs on 2026-12-19 (seed 1): CNN 0.4367 -> 0.5084, ResNet-18 0.2750 -> 0.2854. The ResNet-18 change is too small to count as an improvement with one seed, and its mean captured share did not rise (25.9% -> 25.1%). Seeds 2 and 3 are in D32 |
| D31 | Slow uploads (ours, not in the paper) | New condition token up<Mbps>: upload speed only, e.g. bw100-up1. Calculated time to 40% on the CNN (seed 1, download 100 Mbps): upload 1 Mbps FedAvg 59 s, OS-Fed tuned 40 s; to 48.3%: 79 s and 363 s. So OS-Fed is faster only for slow uploads and moderate targets. Checked on 2026-12-20 with one emulated run per method at bw100-up1: formula within 0.36% (FedAvg) and 0.21% (OS-Fed). On the CPU VM the OS-Fed round was slower than the FedAvg round, so the speed result holds for the logged GPU compute times only |
| D32 | Three training seeds, small CNN (2026-12-20) | Final accuracy, seeds 1/2/3: FedAvg 66.32/67.26/66.85 = 66.81 +- 0.47; OS-Fed tuned 50.84/53.32/52.15 = 52.10 +- 1.24 (sample std). Rounds to 48.3%: FedAvg 4/4/4, OS-Fed 88/30/54. Upload 1 Mbps, download 100 Mbps, calculated time to 40%: FedAvg 59/66/59 s, OS-Fed 40/34/37 s. OS-Fed with the first settings 43.67/43.39/42.75 = 43.27 +- 0.47, so our settings gain 7.2/9.9/9.4 points (mean 8.8). Made by scripts/seed_summary.py |
| D33 | Error compensation with the tuned snapshot settings (2026-12-20) | CNN, seeds 1/2/3, final 45.33/43.16/34.48 = 40.99 +- 5.74 (sample std), against 52.10 +- 1.24 without EC: worse with every seed. Reached 48.3% in 28/34/24 rounds (without EC 88/30/54) and peaked at 51.14/53.93/53.12 at rounds 40/39/41, then became unstable: mean change between rounds 8.2 points in the last 50 rounds (0.4 without EC), captured share below 1% at the end. The peak is picked with the test set, so it is not reported as a result. EC stays off in the main runs. Made by scripts/seed_summary.py |

## Results with the D28 fix (Kaggle T4, 2026-12-19, seed 1, snapshot start scale 1.0, 50 L-BFGS steps)
| Run | Final test accuracy | Before the fix |
|---|---|---|
| CNN FedAvg, 100 rounds | 0.6632 (repeat, same config) | 0.6584 |
| CNN OS-Fed ec0, 100 rounds | 0.4367 | 0.4350 |
| CNN OS-Fed ec1, 100 rounds | 0.3144, unstable (best 0.4839 at round 35) | 0.1000 (NaN) |
| ResNet-18 FedAvg, 30 rounds | not repeated | 0.6682 |
| ResNet-18 OS-Fed ec0, 30 rounds | 0.2750 | 0.1000 |
| CNN OS-Fed ec0, start scale 0.1, 200 steps, 100 rounds | 0.5084 | - |
| ResNet-18 OS-Fed ec0, start scale 0.1, 200 steps, 30 rounds | 0.2854 | - |
