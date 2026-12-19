"""OS-Fed safety checks. No CIFAR-10 needed (uses small random data).

    python -m scripts.test_osfed
"""
from __future__ import annotations

import torch
from torch import nn

from src.client import Client, clone_state
from src.data import FastLoader
from src.model import build_model
from src.osfed import OSFed, make_initial_image, optimize_snapshot, synthetic_gradient
from src.server import Server
from src.utils import set_seed

DEV = torch.device("cpu")
CFG = dict(seed=1, grid_size=4, lbfgs_max_iter=10, lbfgs_lr=1.0, snapshot_eps=1e-8, snapshot_init="random",
           error_compensation=True, local_epochs=1, momentum=0.0, weight_decay=0.0)


def make_client(cid: int) -> Client:
    g = torch.Generator().manual_seed(cid)
    x = torch.randint(0, 255, (128, 3, 32, 32), generator=g).to(torch.uint8)
    return Client(cid, FastLoader(x, torch.randint(0, 10, (128,), generator=g), seed=cid * 1000))


def test_snapshot_improves_and_reported_value_is_real() -> None:
    set_seed(1)
    model = build_model("cnn").eval()
    target = 0.1 * synthetic_gradient(model, torch.randn(1, 3, 32, 32), torch.randn(16, 10), 4, False)
    image, labels = nn.Parameter(torch.randn(1, 3, 32, 32)), nn.Parameter(torch.zeros(16, 10))
    res = optimize_snapshot(model, image, labels, target, 4, 20, 1.0, 1e-8)
    sent = synthetic_gradient(model, res["image"], res["label_logits"], 4, False)
    real = float((sent - target).square().sum() / target.square().sum())
    assert not res["rejected"] and real < 1 and abs(real - res["match_loss"]) < 1e-4, (real, res["match_loss"])
    print(f"PASS the sent snapshot has the reported match loss ({real:.3f} < 1)")


def test_bad_snapshot_is_replaced_by_zero_update() -> None:
    set_seed(1)
    model = build_model("cnn").eval()
    n = sum(p.numel() for p in model.parameters())
    target = torch.full((n,), float("nan"))          # cannot be matched
    image, labels = nn.Parameter(torch.randn(1, 3, 32, 32)), nn.Parameter(torch.zeros(16, 10))
    res = optimize_snapshot(model, image, labels, target, 4, 5, 1.0, 1e-8)
    norm = float(synthetic_gradient(model, res["image"], res["label_logits"], 4, False).norm())
    assert res["rejected"] and norm < 1e-4, norm
    print(f"PASS a useless snapshot is rejected and its gradient is zero (norm {norm:.1e})")


def test_server_step_scales_the_update() -> None:
    moved = []
    for step in (1.0, 0.1):
        set_seed(1)
        server = Server(build_model("cnn"), None, DEV)
        before = clone_state(server.model)
        g = torch.Generator().manual_seed(0)
        message = {"image": torch.randn(1, 3, 32, 32, generator=g), "label_logits": torch.randn(16, 10, generator=g)}
        OSFed({**CFG, "server_step": step}, build_model("cnn"), DEV).server_update(server, [message], [1])
        moved.append(before["fc2.bias"] - clone_state(server.model)["fc2.bias"])
    assert moved[0].norm() > 1e-3 and torch.allclose(moved[0] * 0.1, moved[1], atol=1e-6)
    print("PASS server_step scales the server update (1.0 = the paper's update)")


def test_init_scale() -> None:
    def start(**kw):
        g = torch.Generator().manual_seed(0)
        return make_initial_image("random", None, (3, 32, 32), DEV, torch.float32, generator=g, **kw)
    plain = torch.randn(1, 3, 32, 32, generator=torch.Generator().manual_seed(0))
    assert torch.equal(start(), plain) and torch.allclose(start(scale=0.1), 0.1 * plain)
    assert OSFed(CFG, build_model("cnn"), DEV).init_scale == 1.0
    print("PASS snapshot_init_scale scales the random start (default 1.0 = the old start)")


def run(rounds: int, resume_at: int = 0) -> dict:
    set_seed(1)
    server = Server(build_model("cnn"), None, DEV)
    method, clients = OSFed(CFG, build_model("cnn"), DEV), [make_client(c) for c in range(2)]
    for r in range(rounds):
        if resume_at and r == resume_at:             # same steps as run_single --resume
            state = method.state_dict()
            method, clients = OSFed(CFG, build_model("cnn"), DEV), [make_client(c) for c in range(2)]
            method.load_state_dict(state)
            for c in clients:
                c.loader.set_epoch(r)
        g = server.get_state()
        method.server_update(server, [method.client_update(c, g, 0.01)[0] for c in clients], [128, 128])
    return clone_state(server.model)


def test_resume_is_identical() -> None:
    a, b = run(3), run(3, resume_at=1)
    diff = max(float((a[k] - b[k]).abs().max()) for k in a)
    assert diff == 0.0, diff
    print("PASS a resumed run equals an uninterrupted run")


if __name__ == "__main__":
    test_snapshot_improves_and_reported_value_is_real()
    test_bad_snapshot_is_replaced_by_zero_update()
    test_server_step_scales_the_update()
    test_init_scale()
    test_resume_is_identical()
    print("\nALL OS-FED CHECKS PASSED")
