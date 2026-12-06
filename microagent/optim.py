"""Hybrid Muon (Newton-Schulz orthogonalized momentum) + AdamW optimizer."""

from typing import Iterable, List, Tuple

import torch
from torch.optim import Optimizer


@torch.no_grad()
def zeropower_via_newtonschulz5(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Compute approximate orthogonal polar factor of 2D gradient matrix G via 5 Newton-Schulz steps."""
    assert G.ndim == 2
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.float()
    transposed = False
    if X.size(0) > X.size(1):
        X = X.T
        transposed = True
    # Normalize spectral norm <= 1
    X = X / (X.norm() + 1e-7)
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.T
    return X.to(G.dtype)


class Muon(Optimizer):
    """Muon optimizer for 2D hidden Transformer weight matrices."""

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        lr: float = 0.02,
        momentum: float = 0.95,
        nesterov: bool = True,
        weight_decay: float = 0.01,
        ns_steps: int = 5,
    ):
        defaults = dict(
            lr=lr,
            momentum=momentum,
            nesterov=nesterov,
            weight_decay=weight_decay,
            ns_steps=ns_steps,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            beta = group["momentum"]
            nesterov = group["nesterov"]
            wd = group["weight_decay"]
            ns_steps = group["ns_steps"]

            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(g)
                buf = state["momentum_buffer"]
                buf.mul_(beta).add_(g)

                update = g.add(buf, alpha=beta) if nesterov else buf
                ortho = zeropower_via_newtonschulz5(update, steps=ns_steps)
                # Rectangular aspect-ratio RMS scaling from Muon paper
                aspect_scale = max(1.0, p.size(0) / p.size(1)) ** 0.5
                if wd != 0.0:
                    p.mul_(1.0 - lr * wd)
                p.add_(ortho, alpha=-lr * aspect_scale)

        return loss


class HybridMuonAdamW:
    """Routes 2D hidden Transformer matrices to Muon and embeddings/norms/gates to AdamW."""

    def __init__(
        self,
        model: torch.nn.Module,
        muon_lr: float = 0.02,
        adam_lr: float = 2e-3,
        weight_decay: float = 0.01,
    ):
        muon_params: List[torch.nn.Parameter] = []
        adam_decay_params: List[torch.nn.Parameter] = []
        adam_nodecay_params: List[torch.nn.Parameter] = []

        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if p.ndim == 2 and min(p.shape) >= 2 and "tok_emb" not in name and "lm_head" not in name:
                muon_params.append(p)
            elif p.ndim >= 2:
                adam_decay_params.append(p)
            else:
                adam_nodecay_params.append(p)

        self.muon_base_lr = muon_lr
        self.adam_base_lr = adam_lr
        self.optimizers: List[Optimizer] = []
        self.muon = (
            Muon(muon_params, lr=muon_lr, weight_decay=weight_decay)
            if muon_params
            else None
        )
        if self.muon is not None:
            self.optimizers.append(self.muon)

        adam_groups = []
        if adam_decay_params:
            adam_groups.append({"params": adam_decay_params, "weight_decay": weight_decay})
        if adam_nodecay_params:
            adam_groups.append({"params": adam_nodecay_params, "weight_decay": 0.0})
        self.adamw = torch.optim.AdamW(adam_groups, lr=adam_lr, betas=(0.9, 0.95), eps=1e-8)
        self.optimizers.append(self.adamw)

        self.param_counts: Tuple[int, int] = (
            sum(p.numel() for p in muon_params),
            sum(p.numel() for p in adam_decay_params) + sum(p.numel() for p in adam_nodecay_params),
        )

    def set_lr_scale(self, scale: float) -> None:
        if self.muon is not None:
            for g in self.muon.param_groups:
                g["lr"] = self.muon_base_lr * scale
        for g in self.adamw.param_groups:
            g["lr"] = self.adam_base_lr * scale

    def zero_grad(self, set_to_none: bool = True) -> None:
        for opt in self.optimizers:
            opt.zero_grad(set_to_none=set_to_none)

    def step(self) -> None:
        for opt in self.optimizers:
            opt.step()
