import torch
from torch import optim
from typing import Optional, Callable
class SSFOptimzer(optim.Optimizer):
    def __init__(
        self,
        binary_params,
        lr: float = 0.01,
        eta: float = 0.0001,
        n: float = 0
    ):
        if lr < 0.0:
            raise ValueError(
            "Invalid learning rate: {}".format(lr)
            )
        if n <= 0:
            raise ValueError(
            "given n {} is invalid; should be > 0".format(n)
            )

        self.total_weights = {}

        defaults = dict(lr=lr, eta=eta, inv_n=1/n)
        super().__init__(binary_params, defaults)

    @torch.no_grad()
    def step(self, closure: Optional[Callable[[], float]] = ..., ar=None):
        

        for group in self.param_groups:
            params = group["params"]

            y = group["lr"]
            eta = group["eta"]
            inv_n = group["inv_n"]
            flips = {}

            if ar is not None:
                y = ar

            for param_idx, p in enumerate(params):
                if p.grad is None:
                    continue
                grad = p.grad
                state = self.state[p]
                mag=torch.where(grad.sign()==p.sign(),grad*eta,0.)

                
                if "momentum" not in state:
                    state["momentum"] = torch.zeros_like(p)
                m=state["momentum"]
                d=mag-m
                m.add_(y*d*((d*inv_n).square()+4*eta*d.abs()).sqrt())

                if "inertia" not in state:
                    i=state["inertia"] = torch.empty_like(p)
                    i.exponential_(1)
                i=state["inertia"]
                i.sub_(m.mul(y))
                
                mask= i<0
                nu=torch.empty_like(i[mask]).exponential_(1)
                i[mask] = nu
                m[mask]=eta*eta/m[mask]
                p[mask] *= -1
                flips[param_idx] = mask.sum().item()

        return flips

    def zero_grad(self) -> None:
        super().zero_grad()