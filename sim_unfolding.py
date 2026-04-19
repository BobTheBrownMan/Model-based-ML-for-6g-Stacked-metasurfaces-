"""
Stacked Intelligent Metasurface (SIM) — Deep Unfolding for MIMO Precoding
=========================================================================

System model (An et al., IEEE Wireless Comm. Mag., 2024):

    y = H_rx  @  Phi_SIM(theta)  @  G_tx  @  x  +  noise

where:
    theta         : phase shifts, shape (L, M)    — the optimisation variables
    Phi_SIM(theta): L-layer cascaded transformation, shape (M, M)
    G_tx          : TX antennas -> SIM input coupling, shape (M, N_tx)
    H_rx          : SIM output -> RX antennas coupling, shape (N_rx, M)

SIM layer cascade:
    Phi_SIM = Phi_L @ W_{L-1,L} @ Phi_{L-1} @ ... @ W_{1,2} @ Phi_1
    Phi_l   = diag(exp(j * theta_l))     (per-layer phase shift)
    W_{l,l+1}: fixed Rayleigh-Sommerfeld propagation matrix

Optimisation objective (minimise mismatch to target precoding T):
    L(theta) = || H_rx @ Phi_SIM(theta) @ G_tx  -  T ||_F^2

Deep unfolding: unroll K steps of gradient descent with learnable step sizes.
"""

import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt


# ============================================================
# 1. System configuration
# ============================================================
class SIMConfig:
    """All the knobs in one place."""
    N_tx = 4                  # number of TX antennas
    N_rx = 4                  # number of RX antennas
    L = 4                     # number of SIM layers
    M = 16                    # meta-atoms per layer
    wavelength = 0.01         # 30 GHz -> 10 mm
    layer_spacing = 0.05      # 5 mm between layers (5 * wavelength)
    atom_spacing = 0.005      # half-wavelength spacing
    # Unfolding hyperparameters
    K_unfold = 10             # number of unfolded iterations
    # Training hyperparameters
    batch_size = 32
    n_epochs = 50
    lr = 1e-2


# ============================================================
# 2. Inter-layer propagation matrix (Rayleigh-Sommerfeld)
# ============================================================
def build_propagation_matrix(cfg: SIMConfig) -> torch.Tensor:
    """
    Build a single (M x M) complex propagation matrix between two
    adjacent SIM layers, assuming the atoms are on a square grid.

    TODO: if this turns out to be buggy or slow, replace the body
    with a random unitary-ish matrix — the unfolding method doesn't
    depend on the EXACT physics of W, only that it's a fixed coupling.
    """
    M = cfg.M
    side = int(np.sqrt(M))
    assert side * side == M, "M must be a perfect square for the grid layout"

    # Atom positions on a square grid, centred at origin
    coords = np.array([(i, j) for i in range(side) for j in range(side)],
                       dtype=np.float64)
    coords = (coords - (side - 1) / 2) * cfg.atom_spacing

    W = np.zeros((M, M), dtype=np.complex128)
    d_z = cfg.layer_spacing
    k = 2 * np.pi / cfg.wavelength
    area = cfg.atom_spacing ** 2

    for n in range(M):
        for m in range(M):
            dx = coords[n, 0] - coords[m, 0]
            dy = coords[n, 1] - coords[m, 1]
            r = np.sqrt(dx * dx + dy * dy + d_z * d_z)
            cos_chi = d_z / r  # angle wrt propagation direction
            # Rayleigh-Sommerfeld scalar Green's function
            W[n, m] = area * cos_chi / r * (
                1.0 / (2 * np.pi * r) - 1j / cfg.wavelength
            ) * np.exp(1j * k * r)

    # Normalise so energy is roughly preserved through a layer
    W = W / np.linalg.norm(W, ord=2)
    return torch.tensor(W, dtype=torch.complex64)


# ============================================================
# 3. SIM forward model
# ============================================================
def sim_forward(theta: torch.Tensor, W: torch.Tensor) -> torch.Tensor:
    """
    Compute Phi_SIM = Phi_L @ W @ Phi_{L-1} @ W @ ... @ Phi_1.

    Args:
        theta: real tensor of shape (L, M) — phase shifts
        W    : complex tensor of shape (M, M) — inter-layer propagation
    Returns:
        Phi_SIM: complex tensor (M, M)
    """
    L, M = theta.shape
    # Start with Phi_1
    phase = torch.exp(1j * theta[0].to(torch.complex64))
    Phi = torch.diag(phase)
    for l in range(1, L):
        phase = torch.exp(1j * theta[l].to(torch.complex64))
        Phi = torch.diag(phase) @ W @ Phi
    return Phi


# ============================================================
# 4. Channel generation + loss
# ============================================================
def random_channel(n_rx_or_tx: int, m: int, device='cpu') -> torch.Tensor:
    """Rayleigh channel with unit variance per entry."""
    real = torch.randn(n_rx_or_tx, m, device=device)
    imag = torch.randn(n_rx_or_tx, m, device=device)
    return (real + 1j * imag) / np.sqrt(2)


def objective(theta, H_rx, G_tx, W, T):
    """
    Precoding mismatch loss:  || H_rx @ Phi_SIM @ G_tx - T ||_F^2
    """
    Phi = sim_forward(theta, W)
    E = H_rx @ Phi @ G_tx - T
    return (E.abs() ** 2).sum()


# ============================================================
# 5. Baseline: plain gradient descent (Adam) on the phases
# ============================================================
def baseline_adam(H_rx, G_tx, W, T, cfg: SIMConfig, n_iters=200):
    theta = nn.Parameter(torch.zeros(cfg.L, cfg.M))
    opt = torch.optim.Adam([theta], lr=cfg.lr)
    losses = []
    for _ in range(n_iters):
        opt.zero_grad()
        loss = objective(theta, H_rx, G_tx, W, T)
        loss.backward()
        opt.step()
        losses.append(loss.item())
    return theta.detach(), losses

# ============================================================
# 5b. Fair comparison: extract per-iteration losses from unfolded model
# ============================================================
def unfolded_trajectory(model: "UnfoldedSIM", H_rx, G_tx, T):
    """
    Run a trained unfolded model and record the loss AT EACH of its K steps.
    Mirrors UnfoldedSIM.forward, but logs the objective after every update.
    Used for plotting iteration-matched convergence against the Adam baseline.
    """
    cfg = model.cfg
    theta = torch.zeros(cfg.L, cfg.M, requires_grad=True)
    losses = [objective(theta, H_rx, G_tx, model.W, T).item()]  # step 0
    for k in range(cfg.K_unfold):
        loss = objective(theta, H_rx, G_tx, model.W, T)
        grad = torch.autograd.grad(loss, theta, create_graph=False)[0]
        theta = (theta - model.alphas[k].detach() * grad).detach().requires_grad_(True)
        losses.append(objective(theta, H_rx, G_tx, model.W, T).item())
    return theta.detach(), losses


def random_baseline_loss(H_rx, G_tx, W, T, cfg: SIMConfig, n_samples=100):
    """
    'Do nothing intelligent' floor: sample random phases, report mean loss.
    This is what the objective looks like with zero optimisation effort.
    """
    losses = []
    for _ in range(n_samples):
        theta = torch.rand(cfg.L, cfg.M) * 2 * np.pi
        losses.append(objective(theta, H_rx, G_tx, W, T).item())
    return float(np.mean(losses)), float(np.std(losses))

# ============================================================
# 6. Deep-unfolded network: K gradient steps, learnable step sizes
# ============================================================
class UnfoldedSIM(nn.Module):
    """
    At inference time this is a function:  (H_rx, G_tx, T) -> theta*.
    It runs K steps of gradient descent on the SIM phases with learned
    step sizes alpha_k.  Each alpha_k is a learnable scalar.
    """
    def __init__(self, cfg: SIMConfig, W: torch.Tensor):
        super().__init__()
        self.cfg = cfg
        self.register_buffer('W', W)
        # Learnable step sizes, one per unfolded layer
        self.alphas = nn.Parameter(torch.full((cfg.K_unfold,), 0.05))

    def forward(self, H_rx, G_tx, T):
        cfg = self.cfg
        # Start from zero phases
        theta = torch.zeros(cfg.L, cfg.M, requires_grad=True)
        for k in range(cfg.K_unfold):
            loss = objective(theta, H_rx, G_tx, self.W, T)
            # Manual gradient step — we need to keep the graph so the
            # step-size alpha_k gets gradients from the final loss
            grad = torch.autograd.grad(loss, theta, create_graph=True)[0]
            theta = theta - self.alphas[k] * grad
        return theta


def train_unfolded(model: UnfoldedSIM, cfg: SIMConfig):
    """Train the unfolded model over random channel realisations."""
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    history = []
    for epoch in range(cfg.n_epochs):
        epoch_losses = []
        for _ in range(cfg.batch_size):
            H_rx = random_channel(cfg.N_rx, cfg.M)
            G_tx = random_channel(cfg.M, cfg.N_tx)
            # Target: identity-like precoding (you can pick a better T)
            T = torch.eye(cfg.N_rx, cfg.N_tx, dtype=torch.complex64)

            opt.zero_grad()
            theta_star = model(H_rx, G_tx, T)
            final_loss = objective(theta_star, H_rx, G_tx, model.W, T)
            final_loss.backward()
            opt.step()
            epoch_losses.append(final_loss.item())
        mean_loss = np.mean(epoch_losses)
        history.append(mean_loss)
        print(f"Epoch {epoch+1:3d}/{cfg.n_epochs}  mean loss = {mean_loss:.4f}")
    return history


# ============================================================
# 7. Main — Day 1 smoke + Day 2 iteration-matched comparison
# ============================================================
if __name__ == "__main__":
    torch.manual_seed(0)
    np.random.seed(0)
    cfg = SIMConfig()

    print("Building propagation matrix...")
    W = build_propagation_matrix(cfg)
    print(f"  W shape = {W.shape}, W.abs().mean() = {W.abs().mean():.4f}")

    # -------- Train the unfolded model once --------
    print("\n--- Training unfolded model ---")
    model = UnfoldedSIM(cfg, W)
    training_history = train_unfolded(model, cfg)

    # -------- Fixed test channel for head-to-head comparison --------
    print("\n--- Evaluating on held-out test channel ---")
    torch.manual_seed(999)  # different seed from training
    H_test = random_channel(cfg.N_rx, cfg.M)
    G_test = random_channel(cfg.M, cfg.N_tx)
    T_test = torch.eye(cfg.N_rx, cfg.N_tx, dtype=torch.complex64)

    # 1) Random baseline
    rand_mean, rand_std = random_baseline_loss(H_test, G_test, W, T_test, cfg)
    print(f"  Random phases:     mean loss = {rand_mean:.4f} (±{rand_std:.4f})")

    # 2) Adam matched to K_unfold iterations
    _, adam_short_losses = baseline_adam(H_test, G_test, W, T_test, cfg,
                                         n_iters=cfg.K_unfold)
    print(f"  Adam K={cfg.K_unfold}:   final loss = {adam_short_losses[-1]:.4f}")

    # 3) Adam run for much longer as an optimistic reference
    _, adam_long_losses = baseline_adam(H_test, G_test, W, T_test, cfg,
                                        n_iters=200)
    print(f"  Adam K=200:        final loss = {adam_long_losses[-1]:.4f}")

    # 4) Unfolded model's per-iteration trajectory on the same channel
    _, unfolded_losses = unfolded_trajectory(model, H_test, G_test, T_test)
    print(f"  Unfolded K={cfg.K_unfold}: final loss = {unfolded_losses[-1]:.4f}")

    # -------- Plot: iteration-matched comparison --------
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    ax = axes[0]
    iters_short = range(len(unfolded_losses))
    ax.plot(iters_short, unfolded_losses, 'o-', label=f"Unfolded (K={cfg.K_unfold}, trained)")
    ax.plot(range(len(adam_short_losses) + 1)[1:], adam_short_losses,
            's-', label=f"Adam (K={cfg.K_unfold})")
    ax.axhline(rand_mean, ls='--', color='gray', label='Random phases (mean)')
    ax.fill_between(iters_short, rand_mean - rand_std, rand_mean + rand_std,
                    alpha=0.15, color='gray')
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Loss")
    ax.set_title(f"Iteration-matched comparison (K={cfg.K_unfold})")
    ax.legend()
    ax.grid(alpha=0.3)

    ax = axes[1]
    ax.plot(adam_long_losses, label="Adam (K=200, reference)")
    ax.axhline(unfolded_losses[-1], ls='-', color='C0',
               label=f"Unfolded final (K={cfg.K_unfold})")
    ax.axhline(rand_mean, ls='--', color='gray', label='Random phases')
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Loss")
    ax.set_title("Unfolded vs Adam at full convergence")
    ax.legend()
    ax.grid(alpha=0.3)
    ax.set_yscale('log')

    plt.tight_layout()
    plt.savefig("comparison.png", dpi=150)
    print("\nSaved comparison.png")