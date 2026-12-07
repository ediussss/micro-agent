"""Hybrid NorMuon (Polar Express orthogonalization + per-neuron norm + Cautious WD) + CautiousAdamW optimizer."""

import math
from typing import Iterable, List, Tuple

import torch
from torch.optim import Optimizer


def _compute_polar_express_coeffs(
    steps: int = 6, l0: float = 1e-3, cushion: float = 0.024, safety: float = 1.01
) -> List[Tuple[float, float, float]]:
    """Precompute optimal minimax quintic polynomials from Amsel et al. (2025) 'The Polar Express'."""
    def opt_quintic(l: float, u: float = 1.0) -> Tuple[float, float, float]:
        q = (3.0 * l + u) / 4.0
        r = (l + 3.0 * u) / 4.0
        a = b = c = 0.0
        for _ in range(35):
            pts = [l, q, r, u]
            A = torch.tensor([[x, x**3, x**5, (-1.0) ** i] for i, x in enumerate(pts)], dtype=torch.float64)
            sol = torch.linalg.solve(A, torch.ones(4, dtype=torch.float64))
            a, b, c, _ = sol.tolist()
            disc = max(0.0, (3.0 * b) ** 2 - 4.0 * (5.0 * c) * a)
            s1 = (-3.0 * b - math.sqrt(disc)) / (10.0 * c)
            s2 = (-3.0 * b + math.sqrt(disc)) / (10.0 * c)
            roots = sorted([math.sqrt(max(l * l, min(u * u, s))) for s in (s1, s2)])
            q, r = roots[0], roots[1]
        return a, b, c

    l, u = l0, 1.0
    out: List[Tuple[float, float, float]] = []
    for t in range(steps):
        l_eff = max(l, cushion * u)
        a, b, c = opt_quintic(l_eff, u)
        if t < steps - 1:
            a_s, b_s, c_s = a / safety, b / (safety**3), c / (safety**5)
        else:
            a_s, b_s, c_s = a, b, c
        out.append((a_s, b_s, c_s))
        l = a_s * l + b_s * (l**3) + c_s * (l**5)
        u = 2.0 - (a * l_eff + b * (l_eff**3) + c * (l_eff**5))
    return out


POLAR_EXPRESS_COEFFS = _compute_polar_express_coeffs(steps=6)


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
    X = X / (X.norm() + 1e-7)
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.T
    return X.to(G.dtype)


@torch.no_grad()
def zeropower_via_polar_express(G: torch.Tensor) -> torch.Tensor:
    """Compute optimal orthogonal polar factor via 6-step Polar Express minimax quintics."""
    assert G.ndim == 2
    X = G.float()
    transposed = X.size(0) > X.size(1)
    if transposed:
        X = X.T
    X = X / (X.norm() * 1.01 + 1e-7)
    for a, b, c in POLAR_EXPRESS_COEFFS:
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    return (X.T if transposed else X).to(G.dtype)


class Muon(Optimizer):
    """NorMuon + Polar Express + Cautious Weight Decay optimizer for 2D hidden Transformer matrices."""

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        lr: float = 0.022,
        momentum: float = 0.95,
        beta2: float = 0.95,
        nesterov: bool = True,
        weight_decay: float = 0.015,
        ns_steps: int = 5,
        use_normuon: bool = True,
        use_polar_express: bool = True,
        use_cautious_wd: bool = True,
    ):
        defaults = dict(
            lr=lr,
            momentum=momentum,
            beta2=beta2,
            nesterov=nesterov,
            weight_decay=weight_decay,
            ns_steps=ns_steps,
            use_normuon=use_normuon,
            use_polar_express=use_polar_express,
            use_cautious_wd=use_cautious_wd,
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
            beta2 = group["beta2"]
            nesterov = group["nesterov"]
            wd = group["weight_decay"]
            ns_steps = group["ns_steps"]
            use_nm = group["use_normuon"]
            use_pe = group["use_polar_express"]
            use_cwd = group["use_cautious_wd"]

            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(g)
                    if use_nm:
                        state["row_v"] = torch.zeros((g.size(0), 1), device=g.device, dtype=g.dtype)
                buf = state["momentum_buffer"]
                buf.mul_(beta).add_(g)

                update_in = g.add(buf, alpha=beta) if nesterov else buf
                ortho = (
                    zeropower_via_polar_express(update_in)
                    if use_pe
                    else zeropower_via_newtonschulz5(update_in, steps=ns_steps)
                )
                aspect_scale = max(1.0, p.size(0) / p.size(1)) ** 0.5
                if use_nm:
                    v = state["row_v"]
                    v.mul_(beta2).add_(ortho.pow(2).mean(dim=-1, keepdim=True), alpha=1.0 - beta2)
                    o_hat = ortho / (v.sqrt() + 1e-7)
                    target_norm = ortho.norm() * aspect_scale
                    u = o_hat * (target_norm / (o_hat.norm() + 1e-7))
                else:
                    u = ortho * aspect_scale

                if wd != 0.0:
                    if use_cwd:
                        mask = (u * p) >= 0
                        p.add_(p * mask, alpha=-lr * wd)
                    else:
                        p.mul_(1.0 - lr * wd)
                p.add_(u, alpha=-lr)

        return loss


class CautiousAdamW(Optimizer):
    """AdamW with Cautious Weight Decay (Chen et al. 2025) for embeddings, norms, and gates."""

    def __init__(
        self,
        params,
        lr: float = 2e-3,
        betas: Tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        cautious: bool = True,
    ):
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay, cautious=cautious)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr = group["lr"]
            b1, b2 = group["betas"]
            eps = group["eps"]
            wd = group["weight_decay"]
            cautious = group["cautious"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                st = self.state[p]
                if "step" not in st:
                    st["step"] = 0
                    st["m"] = torch.zeros_like(g)
                    st["v"] = torch.zeros_like(g)
                st["step"] += 1
                st["m"].mul_(b1).add_(g, alpha=1.0 - b1)
                st["v"].mul_(b2).addcmul_(g, g, value=1.0 - b2)
                bc1 = 1.0 - b1 ** st["step"]
                bc2 = 1.0 - b2 ** st["step"]
                u = (st["m"] / bc1) / ((st["v"] / bc2).sqrt() + eps)
                if wd != 0.0:
                    if cautious:
                        mask = (u * p) >= 0
                        p.add_(p * mask, alpha=-lr * wd)
                    else:
                        p.mul_(1.0 - lr * wd)
                p.add_(u, alpha=-lr)
        return loss


class HybridMuonAdamW:
    """Routes 2D hidden Transformer matrices to NorMuon+PolarExpress and embeddings/norms/gates to CautiousAdamW."""

    def __init__(
        self,
        model: torch.nn.Module,
        muon_lr: float = 0.022,
        adam_lr: float = 2.2e-3,
        weight_decay: float = 0.015,
        use_normuon: bool = True,
        use_polar_express: bool = True,
        use_cautious_wd: bool = True,
    ):
        muon_params: List[torch.nn.Parameter] = []
        adam_decay_params: List[torch.nn.Parameter] = []
        adam_nodecay_params: List[torch.nn.Parameter] = []

        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if "engram" in name and "tables" in name:
                # Sparse O(1) lookup tables must use AdamW with 0 weight decay so rare n-grams never erode!
                adam_nodecay_params.append(p)
            elif (
                p.ndim == 2
                and min(p.shape) >= 2
                and "tok_emb" not in name
                and "lm_head" not in name
                and "w_attn_gate" not in name
                and "w_router" not in name
            ):
                muon_params.append(p)
            elif p.ndim >= 2:
                adam_decay_params.append(p)
            else:
                adam_nodecay_params.append(p)

        self.muon_base_lr = muon_lr
        self.adam_base_lr = adam_lr
        self.optimizers: List[Optimizer] = []
        self.muon = (
            Muon(
                muon_params,
                lr=muon_lr,
                weight_decay=weight_decay,
                use_normuon=use_normuon,
                use_polar_express=use_polar_express,
                use_cautious_wd=use_cautious_wd,
            )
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
        self.adamw = CautiousAdamW(
            adam_groups, lr=adam_lr, betas=(0.9, 0.95), eps=1e-8, cautious=use_cautious_wd
        )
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
