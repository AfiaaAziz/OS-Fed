"""Step 12: create the Tier B (ResNet-18) configs from your Tier A configs.

Every setting of the source config is kept (grid size, error-compensation switch, snapshot optimizer settings,
batch size, learning rate ...). Only these keys are changed: tier, model, norm, rounds, local_epochs,
samples_per_client, ckpt_every, seed, purpose. So the OS-Fed settings stay exactly the ones your teammate used.

    python -m scripts.make_tierb_configs \
        --fedavg configs/A_fedavg_cnn_noniid_wavg_s1.yaml \
        --osfed  configs/A_osfed_cnn_noniid_g4ec0_s1.yaml  [--osfed configs/A_osfed_cnn_noniid_g4ec1_s1.yaml] \
        --rounds 30 --local-epochs 2 --norm group

File names follow section 18: A_..._cnn_... becomes B_..._resnet18_... (for example
configs/B_fedavg_resnet18_noniid_wavg_s1.yaml). Use the same --rounds and --local-epochs for BOTH methods.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import yaml


def tier_b_name(src: Path) -> str:
    name = src.name
    if not name.startswith("A_") or "_cnn_" not in name:
        raise SystemExit(f"{name}: expected a Tier A config name like A_<method>_cnn_<...>.yaml")
    return name.replace("A_", "B_", 1).replace("_cnn_", "_resnet18_", 1)


def convert(src: Path, expected_method: str, args, out_dir: Path) -> Path:
    cfg = yaml.safe_load(src.read_text())
    if cfg.get("method") != expected_method:
        raise SystemExit(f"{src}: method is '{cfg.get('method')}', expected '{expected_method}'")
    changes = {
        "tier": "B", "model": "resnet18", "norm": args.norm,
        "rounds": args.rounds, "local_epochs": args.local_epochs,
        "samples_per_client": None, "ckpt_every": args.ckpt_every,
        "purpose": f"Tier B {expected_method} ResNet-18 ({args.norm}norm), {args.rounds} rounds x {args.local_epochs} local epochs",
    }
    if args.seed is not None:
        changes["seed"] = args.seed
    out = dict(cfg)
    shown = []
    for k, v in changes.items():
        if cfg.get(k) != v:
            shown.append(f"    {k}: {cfg.get(k)!r} -> {v!r}")
        out[k] = v
    dest = out_dir / tier_b_name(src)
    if dest.exists() and not args.force:
        raise SystemExit(f"{dest} exists. Use --force to overwrite it.")
    dest.write_text(yaml.safe_dump(out, sort_keys=False))
    print(f"{src.name}  ->  {dest.name}")
    print("\n".join(shown))
    print("    kept unchanged:", ", ".join(k for k in cfg if k not in changes))
    return dest


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fedavg", required=True, help="Tier A FedAvg config")
    ap.add_argument("--osfed", action="append", required=True, help="Tier A OS-Fed config (repeat for ec0 and ec1)")
    ap.add_argument("--rounds", type=int, required=True)
    ap.add_argument("--local-epochs", type=int, required=True)
    ap.add_argument("--norm", default="group", choices=["group", "batch"], help="decision D9")
    ap.add_argument("--ckpt-every", type=int, default=10, help="each ResNet-18 checkpoint is about 45 MB")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--out-dir", default="configs")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    convert(Path(args.fedavg), "fedavg", args, out_dir)
    for p in args.osfed:
        convert(Path(p), "osfed", args, out_dir)
    print("\nSame rounds and local epochs for every method. Write the choice and the reason in notes/decisions.md.")


if __name__ == "__main__":
    main()
