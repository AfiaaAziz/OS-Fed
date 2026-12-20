# Run log: add one line BEFORE every run, including failed runs

| run_id | date | who | purpose | status | notes |
|---|---|---|---|---|---|
| (example) 20261207_A_fedavg_cnn_noniid_smoke_s1__net0 | 2026-12-07 | name | smoke test FedAvg | done | 2 clients, 1 round |
| 20261122_A_fedavg_cnn_noniid_smoke_s1__net0 | 2026-11-22 | oop | smoke test FedAvg (2 clients, 500 samples each, 1 round) | started |  |
| 20261122_A_fedavg_cnn_noniid_smoke_s1__net0 | 2026-11-22 | oop | smoke test FedAvg (2 clients, 500 samples each, 1 round) | done | final test_acc=0.1068 |
| 20261122_A_fedavg_cnn_noniid_r3_s1__net0 | 2026-11-22 | oop | FedAvg 10 clients full data 3 rounds (timing and sanity) | started |  |
| 20261122_A_fedavg_cnn_noniid_r3_s1__net0 | 2026-11-22 | oop | FedAvg 10 clients full data 3 rounds (timing and sanity) | done | final test_acc=0.4127 |
| 20261122_A_fedavg_cnn_noniid_wavg_s1__net0 | 2026-11-22 | oop | FedAvg main baseline, small CNN, non-IID, data-size weighted, seed 1 | started |  |
| 20261122_A_fedavg_cnn_noniid_r3_s1__net0 | 2026-11-22 |  | FedAvg 10 clients full data 3 rounds (timing and sanity) | started |  |
| 20261122_A_fedavg_cnn_noniid_r3_s1__net0 | 2026-11-22 |  | FedAvg 10 clients full data 3 rounds (timing and sanity) | done | final test_acc=0.4127 |
| 20261122_A_fedavg_cnn_noniid_wavg_s1__net0 | 2026-11-22 |  | FedAvg main baseline, small CNN, non-IID, data-size weighted, seed 1 | started |  |
| 20261122_A_fedavg_cnn_noniid_wavg_s1__net0 | 2026-11-22 |  | FedAvg main baseline, small CNN, non-IID, data-size weighted, seed 1 | done | final test_acc=0.6584 |
| 20261126_A_fedavg_cnn_noniid_pcheck_s1__net0 | 2026-11-26 | oop | step 9 check: single-process vs multi-process FedAvg, small data | started |  |
| 20261126_A_fedavg_cnn_noniid_pcheck_s1__net0 | 2026-11-26 | oop | step 9 check: single-process vs multi-process FedAvg, small data | done | final test_acc=0.1639 |
| 20261219_A_fedavg_cnn_noniid_smoke_s1__smokekaggle | 2026-12-19 |  | smoke test FedAvg (2 clients, 500 samples each, 1 round) | started |  |
| 20261219_A_fedavg_cnn_noniid_smoke_s1__smokekaggle | 2026-12-19 |  | smoke test FedAvg (2 clients, 500 samples each, 1 round) | done | final test_acc=0.1068 |
| 20261219_B_osfed_resnet18_noniid_g4ec0_s1_step1.0__quick | 2026-12-19 |  | Tier B osfed ResNet-18 (groupnorm), 30 rounds x 2 local epochs | started |  |
| 20261219_B_osfed_resnet18_noniid_g4ec0_s1_step0.25__quick | 2026-12-19 |  | Tier B osfed ResNet-18 (groupnorm), 30 rounds x 2 local epochs | started |  |
| 20261219_B_osfed_resnet18_noniid_g4ec0_s1_step0.1__quick | 2026-12-19 |  | Tier B osfed ResNet-18 (groupnorm), 30 rounds x 2 local epochs | started |  |
| 20261219_A_fedavg_cnn_noniid_wavg_s1__net0 | 2026-12-19 |  | FedAvg main baseline, small CNN, non-IID, data-size weighted, seed 1 | started |  |
| 20261219_A_fedavg_cnn_noniid_wavg_s1__net0 | 2026-12-19 |  | FedAvg main baseline, small CNN, non-IID, data-size weighted, seed 1 | done | final test_acc=0.6632 |
| 20261219_A_osfed_cnn_noniid_g4ec0_s1__net0 | 2026-12-19 |  | OS-Fed MAIN E1 (stable, no error comp): g4 ec0, 100 rounds | started |  |
| 20261219_A_osfed_cnn_noniid_g4ec0_s1__net0 | 2026-12-19 |  | OS-Fed MAIN E1 (stable, no error comp): g4 ec0, 100 rounds | done | final test_acc=0.4367 |
| 20261219_A_osfed_cnn_noniid_g4ec1_s1__net0 | 2026-12-19 |  | OS-Fed MAIN E1: g4 ec1, 10 clients, 100 rounds | started |  |
| 20261219_A_osfed_cnn_noniid_g4ec1_s1__net0 | 2026-12-19 |  | OS-Fed MAIN E1: g4 ec1, 10 clients, 100 rounds | done | final test_acc=0.3144 |
| 20261219_B_osfed_resnet18_noniid_g4ec0_s1__net0 | 2026-12-19 |  | Tier B osfed ResNet-18 (groupnorm), 30 rounds x 2 local epochs | started |  |
| 20261219_B_osfed_resnet18_noniid_g4ec0_s1__net0 | 2026-12-19 |  | Tier B osfed ResNet-18 (groupnorm), 30 rounds x 2 local epochs | done | final test_acc=0.2750 |
| 20261219_A_osfed_cnn_noniid_g4ec0_init01it200_s1__net0 | 2026-12-19 |  | OS-Fed better snapshot start: g4 ec0, init scale 0.1, 200 L-BFGS steps, 100 rounds | started |  |
| 20261219_A_osfed_cnn_noniid_g4ec0_init01it200_s1__net0 | 2026-12-19 |  | OS-Fed better snapshot start: g4 ec0, init scale 0.1, 200 L-BFGS steps, 100 rounds | done | final test_acc=0.5084 |
| 20261219_B_osfed_resnet18_noniid_g4ec0_init01it200_s1__net0 | 2026-12-19 |  | Tier B osfed ResNet-18 (groupnorm), 30 rounds x 2 local epochs, init scale 0.1, 200 L-BFGS steps | started |  |
| 20261219_B_osfed_resnet18_noniid_g4ec0_init01it200_s1__net0 | 2026-12-19 |  | Tier B osfed ResNet-18 (groupnorm), 30 rounds x 2 local epochs, init scale 0.1, 200 L-BFGS steps | done | final test_acc=0.2854 |
| 20261220_A_fedavg_cnn_noniid_wavg_s2__net0 | 2026-12-20 |  | FedAvg main baseline, small CNN, non-IID, data-size weighted, seed 2 | started |  |
| 20261220_A_fedavg_cnn_noniid_wavg_s2__net0 | 2026-12-20 |  | FedAvg main baseline, small CNN, non-IID, data-size weighted, seed 2 | done | final test_acc=0.6726 |
| 20261220_A_osfed_cnn_noniid_g4ec0_init01it200_s2__net0 | 2026-12-20 |  | OS-Fed better snapshot start: g4 ec0, init scale 0.1, 200 L-BFGS steps, 100 rounds | started |  |
| 20261220_A_osfed_cnn_noniid_g4ec0_init01it200_s2__net0 | 2026-12-20 |  | OS-Fed better snapshot start: g4 ec0, init scale 0.1, 200 L-BFGS steps, 100 rounds | done | final test_acc=0.5332 |
| 20261220_A_fedavg_cnn_noniid_wavg_s3__net0 | 2026-12-20 |  | FedAvg main baseline, small CNN, non-IID, data-size weighted, seed 3 | started |  |
| 20261220_A_fedavg_cnn_noniid_wavg_s3__net0 | 2026-12-20 |  | FedAvg main baseline, small CNN, non-IID, data-size weighted, seed 3 | done | final test_acc=0.6685 |
| 20261220_A_osfed_cnn_noniid_g4ec0_init01it200_s3__net0 | 2026-12-20 |  | OS-Fed better snapshot start: g4 ec0, init scale 0.1, 200 L-BFGS steps, 100 rounds | started |  |
| 20261220_A_osfed_cnn_noniid_g4ec0_init01it200_s3__net0 | 2026-12-20 |  | OS-Fed better snapshot start: g4 ec0, init scale 0.1, 200 L-BFGS steps, 100 rounds | done | final test_acc=0.5215 |
| 20261220_A_osfed_cnn_noniid_g4ec0_s2__net0 | 2026-12-20 |  | OS-Fed MAIN E1 (stable, no error comp): g4 ec0, 100 rounds, seed 2 | started |  |
| 20261220_A_osfed_cnn_noniid_g4ec0_s2__net0 | 2026-12-20 |  | OS-Fed MAIN E1 (stable, no error comp): g4 ec0, 100 rounds, seed 2 | done | final test_acc=0.4339 |
| 20261220_A_osfed_cnn_noniid_g4ec0_s3__net0 | 2026-12-20 |  | OS-Fed MAIN E1 (stable, no error comp): g4 ec0, 100 rounds, seed 3 | started |  |
| 20261220_A_osfed_cnn_noniid_g4ec0_s3__net0 | 2026-12-20 |  | OS-Fed MAIN E1 (stable, no error comp): g4 ec0, 100 rounds, seed 3 | done | final test_acc=0.4275 |
| 20261220_A_osfed_cnn_noniid_g4ec1_init01it200_s1__net0 | 2026-12-20 |  | OS-Fed better snapshot start WITH error compensation: g4 ec1, init scale 0.1, 200 L-BFGS steps, 100 rounds, seed 1 | started |  |
| 20261220_A_osfed_cnn_noniid_g4ec1_init01it200_s1__net0 | 2026-12-20 |  | OS-Fed better snapshot start WITH error compensation: g4 ec1, init scale 0.1, 200 L-BFGS steps, 100 rounds, seed 1 | done | final test_acc=0.4533 |
| 20261220_A_osfed_cnn_noniid_g4ec1_init01it200_s2__net0 | 2026-12-20 |  | OS-Fed better snapshot start WITH error compensation: g4 ec1, init scale 0.1, 200 L-BFGS steps, 100 rounds, seed 2 | started |  |
| 20261220_A_osfed_cnn_noniid_g4ec1_init01it200_s2__net0 | 2026-12-20 |  | OS-Fed better snapshot start WITH error compensation: g4 ec1, init scale 0.1, 200 L-BFGS steps, 100 rounds, seed 2 | done | final test_acc=0.4316 |
| 20261220_A_osfed_cnn_noniid_g4ec1_init01it200_s3__net0 | 2026-12-20 |  | OS-Fed better snapshot start WITH error compensation: g4 ec1, init scale 0.1, 200 L-BFGS steps, 100 rounds, seed 3 | started |  |
| 20261220_A_osfed_cnn_noniid_g4ec1_init01it200_s3__net0 | 2026-12-20 |  | OS-Fed better snapshot start WITH error compensation: g4 ec1, init scale 0.1, 200 L-BFGS steps, 100 rounds, seed 3 | done | final test_acc=0.3448 |
