"""Attribution math. Shared by every track: input is per-cell returns, nothing else.

Cells (average return of the frozen policy over the same start states):
    A  real sim dynamics,  true reward
    B  real sim dynamics,  reward model on (s, a, s')
    C  learned dynamics,   true reward on the imagined state
    D  learned dynamics,   reward model            (the MBPO training objective)

Shares (Shapley-style average over the two orderings):
    dynamics = 1/2 [(C - A) + (D - B)]
    reward   = 1/2 [(B - A) + (D - C)]
    dynamics + reward = D - A        (total gap)
    interaction       = D - B - C + A
"""
import numpy as np

CELLS = ("A", "B", "C", "D")


def attribute(A, B, C, D):
    """Works elementwise on scalars or per-start-state arrays."""
    A, B, C, D = (np.asarray(x, dtype=np.float64) for x in (A, B, C, D))
    return {
        "dynamics": 0.5 * ((C - A) + (D - B)),
        "reward": 0.5 * ((B - A) + (D - C)),
        "total": D - A,
        "interaction": D - B - C + A,
    }


def mean_sem(x):
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    return float(x.mean()), float(x.std(ddof=1) / np.sqrt(n)) if n > 1 else 0.0


def attribute_paired(cells):
    """cells: dict name -> per-start-state returns. Attribution is computed per start state
    (cells are paired through shared start states and policy noise), then averaged."""
    out = attribute(*(cells[c] for c in CELLS))
    return {k: mean_sem(v) for k, v in out.items()}
