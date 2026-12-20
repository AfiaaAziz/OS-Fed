# OS-Fed vs FedAvg: communication-efficient federated learning

PDC semester project. A reduced, student-scale adaptation of *OS-Fed: One Snapshot Is All You Need* (CVPR 2026),
compared with FedAvg on CIFAR-10 split over 10 clients (non-IID, Dirichlet 0.5).

In FedAvg every client uploads its full model. In OS-Fed every client uploads one small learned image with labels (a
"snapshot"), and the server recovers an approximate update from it. We also run the clients as separate processes and
emulate slow networks and slow clients.

## Results (seed 1)

| Model | Method | Final test accuracy | Upload per round, all clients |
|---|---|---|---|
| Small CNN, 100 rounds | FedAvg | 66.3% | 21.80 MB |
| | OS-Fed, first settings | 43.7% | 0.129 MB |
| | OS-Fed, our snapshot settings | 50.8% | 0.129 MB |
| ResNet-18, 30 rounds | FedAvg | 66.8% | 446.96 MB |
| | OS-Fed, first settings | 27.5% | 0.129 MB |
| | OS-Fed, our snapshot settings | 28.5% | 0.129 MB |

Small CNN over seeds 1, 2 and 3 (mean and sample standard deviation): FedAvg 66.8 ± 0.5%, OS-Fed with the first
settings 43.3 ± 0.5%, OS-Fed with our snapshot settings 52.1 ± 1.2%. With error
compensation added to our settings the result falls to 41.0 ± 5.7% and training becomes unstable. `python -m scripts.seed_summary` prints these numbers.

Clients still download the full model in both methods, so total traffic falls by at most half per round.

## Folders

| Folder | Content |
|---|---|
| `src/` | Data, models, FedAvg, OS-Fed, single-process and multi-process runners, network emulation, plots |
| `configs/` | One YAML file per experiment |
| `scripts/` | Tests, checks, and the Colab and Kaggle notebooks |
| `logs/` | Output of every run: `rounds.csv`, `clients.csv`, configuration, environment |
| `results/` | Tables and graphs made from the logs |
| `notes/` | Decisions (what the paper does not state, and what we chose) and run logs |

## Setup (Ubuntu, Python 3.10)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
```

Run every command from the project folder. CIFAR-10 is downloaded on first use.

## 1. Test the code

```bash
python -m scripts.test_fedavg
python -m scripts.test_osfed
python -m scripts.test_network
python -m scripts.test_compute_times
```

## 2. Short run with separate client processes (a few minutes on a CPU)

```bash
python -m src.run_process --config configs/A_fedavg_cnn_noniid_pcheck_s1.yaml
python -m src.run_process --config configs/A_osfed_cnn_noniid_pcheck_s1.yaml
```

Add an emulated network and slow clients, here 10 Mbps, 50 ms delay and 2 clients that are 2 times slower:

```bash
python -m src.run_process --config configs/A_osfed_cnn_noniid_pcheck_s1.yaml --condition bw10-d50-slow2x2
```

## 3. Full training runs (GPU)

```bash
python -m src.run_single --config configs/A_fedavg_cnn_noniid_wavg_s1.yaml
python -m src.run_single --config configs/A_osfed_cnn_noniid_g4ec0_init01it200_s1.yaml
```

On a Tesla T4 these took about 17 and 40 minutes. The ResNet-18 configurations start with `B_`. To run on Kaggle, open
`scripts/kaggle_tierb.ipynb`, choose a T4 GPU and turn the internet on.
`scripts/kaggle_ec_three_seeds.ipynb` is the last Kaggle run with its output: OS-Fed with our snapshot settings and error
compensation, seeds 1, 2 and 3. To run other configs, change the config path in cell 7c.

A run refuses to overwrite logs made with the same name on the same day. With `run_single`, add for example
`--condition try2` to give it another name. With `run_process`, the condition must be a network setting such as `bw10-d50`.

## 4. Tables and graphs

```bash
python -m src.make_plots
python -m src.make_plots --tier B --target 0.25
python -m src.compute_times grid --tier A \
  --run fedavg=logs/20261219_A_fedavg_cnn_noniid_wavg_s1__net0 \
  --run osfed=logs/20261219_A_osfed_cnn_noniid_g4ec0_init01it200_s1__net0
```

Time to a target accuracy when the upload is slower than the download (100 Mbps down by default):

```bash
python -m src.compute_times uplink --tier A --targets 0.30,0.40,0.45,0.483 \
  --run fedavg=logs/20261219_A_fedavg_cnn_noniid_wavg_s1__net0 \
  --run osfed=logs/20261219_A_osfed_cnn_noniid_g4ec0_init01it200_s1__net0
```

To emulate such a link with real processes, use a condition such as `bw100-up1` (100 Mbps down, 1 Mbps up).

The files are saved in `results/`.

## What to keep in mind

- Networks and slow clients are emulated on one computer. No real internet connection was tested.
- ResNet-18 uses 30 rounds with 2 local epochs. The paper uses 100 rounds with 5.
- Our main OS-Fed runs do not use the paper's error compensation, because it was unstable in our setup,
  also with our snapshot settings (three seeds).
- The paper does not state several snapshot settings. Our choices are listed in `notes/decisions.md`.
