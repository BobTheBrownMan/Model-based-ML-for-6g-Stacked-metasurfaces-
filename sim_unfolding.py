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
        theta = torch.zeros(cfg.L, cfg.M, requires_grad=True)
        # Need grad enabled even inside no_grad() contexts for inner gradient step
        if not torch.is_grad_enabled():
            torch.set_grad_enabled(True)
            try:
                return self._forward_inner(H_rx, G_tx, T, theta)
            finally:
                torch.set_grad_enabled(False)
        return self._forward_inner(H_rx, G_tx, T, theta)

    def _forward_inner(self, H_rx, G_tx, T, theta):
        cfg = self.cfg
        for k in range(cfg.K_unfold):
            loss = objective(theta, H_rx, G_tx, self.W, T)
            # Manual gradient step — we need to keep the graph so the
            # step-size alpha_k gets gradients from the final loss
            grad = torch.autograd.grad(loss, theta, create_graph=True)[0]
            theta = theta - self.alphas[k] * grad
        return theta


def train_unfolded(model: UnfoldedSIM, cfg: SIMConfig, n_test=200):
    """
    Train the unfolded model on random channels (training set, freshly
    sampled each epoch). Evaluate on a FIXED test set of channels the
    model never trains on — this is the proper generalisation check.
    """
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)

    # Fixed test set — generated once with a dedicated seed
    torch.manual_seed(12345)
    test_channels = []
    for _ in range(n_test):
        H = random_channel(cfg.N_rx, cfg.M)
        G = random_channel(cfg.M, cfg.N_tx)
        T = torch.eye(cfg.N_rx, cfg.N_tx, dtype=torch.complex64)
        test_channels.append((H, G, T))
    torch.manual_seed(0)  # reset for training

    train_history = []
    test_history = []
    for epoch in range(cfg.n_epochs):
        # --- Training ---
        epoch_losses = []
        for _ in range(cfg.batch_size):
            H_rx = random_channel(cfg.N_rx, cfg.M)
            G_tx = random_channel(cfg.M, cfg.N_tx)
            T = torch.eye(cfg.N_rx, cfg.N_tx, dtype=torch.complex64)
            opt.zero_grad()
            theta_star = model(H_rx, G_tx, T)
            final_loss = objective(theta_star, H_rx, G_tx, model.W, T)
            final_loss.backward()
            opt.step()
            epoch_losses.append(final_loss.item())
        mean_train = float(np.mean(epoch_losses))
        train_history.append(mean_train)

        # --- Test evaluation (no grad, no training) ---
        with torch.no_grad():
            # --- Test evaluation (requires grad for internal unfolding steps) ---
            test_losses = []
            for H, G, T in test_channels:
                theta_star = model(H, G, T)
                loss = objective(theta_star, H, G, model.W, T)
                test_losses.append(loss.item())
            mean_test = float(np.mean(test_losses))
            test_history.append(mean_test)

        print(f"Epoch {epoch+1:3d}/{cfg.n_epochs}  train = {mean_train:.4f}  test = {mean_test:.4f}")

    return train_history, test_history

# ============================================================
# 8. Sensitivity sweep: performance vs number of SIM layers
# ============================================================
def sweep_layer_count(layer_counts, cfg_base: SIMConfig, n_test=100):
    """
    For each L in layer_counts, retrain the unfolded model from scratch
    and record the final test loss. Also record Adam-K10 and Adam-K200
    baselines on the same test channels for reference.
    """
    results = {
        "L": [],
        "unfolded": [],
        "adam_k10": [],
        "adam_k200": [],
        "random": [],
    }

    for L in layer_counts:
        print(f"\n========== Sweep: L = {L} ==========")
        # Clone config with new L
        cfg = SIMConfig()
        cfg.L = L
        cfg.N_tx = cfg_base.N_tx
        cfg.N_rx = cfg_base.N_rx
        cfg.M = cfg_base.M
        cfg.K_unfold = cfg_base.K_unfold
        cfg.batch_size = cfg_base.batch_size
        cfg.n_epochs = cfg_base.n_epochs

        torch.manual_seed(0)
        np.random.seed(0)
        W = build_propagation_matrix(cfg)

        # Train unfolded model
        model = UnfoldedSIM(cfg, W)
        _, _ = train_unfolded(model, cfg, n_test=n_test)

        # Evaluate all methods on a fresh test set with a fixed seed
        torch.manual_seed(99999)
        test_losses_unf = []
        test_losses_a10 = []
        test_losses_a200 = []
        test_losses_rand = []
        for _ in range(n_test):
            H = random_channel(cfg.N_rx, cfg.M)
            G = random_channel(cfg.M, cfg.N_tx)
            T = torch.eye(cfg.N_rx, cfg.N_tx, dtype=torch.complex64)

            # Unfolded
            theta_unf = model(H, G, T)
            test_losses_unf.append(objective(theta_unf, H, G, W, T).item())

            # Adam K=10
            _, loss_k10 = baseline_adam(H, G, W, T, cfg, n_iters=cfg.K_unfold)
            test_losses_a10.append(loss_k10[-1])

            # Adam K=200 (fewer reps to save time, same seed)
            _, loss_k200 = baseline_adam(H, G, W, T, cfg, n_iters=200)
            test_losses_a200.append(loss_k200[-1])

            # Random
            r_mean, _ = random_baseline_loss(H, G, W, T, cfg, n_samples=20)
            test_losses_rand.append(r_mean)

        results["L"].append(L)
        results["unfolded"].append(np.mean(test_losses_unf))
        results["adam_k10"].append(np.mean(test_losses_a10))
        results["adam_k200"].append(np.mean(test_losses_a200))
        results["random"].append(np.mean(test_losses_rand))

        print(f"L={L}: unfolded={results['unfolded'][-1]:.3f}  "
              f"adam10={results['adam_k10'][-1]:.3f}  "
              f"adam200={results['adam_k200'][-1]:.3f}  "
              f"random={results['random'][-1]:.3f}")

    return results


def plot_layer_sweep(results, save_path="layer_sweep.pdf"):
    """Plot final test loss vs number of SIM layers."""
    plt.figure(figsize=(6, 4))
    Ls = results["L"]
    plt.plot(Ls, results["unfolded"], 'o-', color='#1f77b4',
             label='Unfolded (K=10)', markerfacecolor='white',
             markeredgewidth=1.5, linewidth=1.8)
    plt.plot(Ls, results["adam_k10"], 's-', color='#d62728',
             label='Adam (K=10)', markerfacecolor='white',
             markeredgewidth=1.5, linewidth=1.8)
    plt.plot(Ls, results["adam_k200"], '^-', color='#2ca02c',
             label='Adam (K=200)', markerfacecolor='white',
             markeredgewidth=1.5, linewidth=1.8)
    plt.plot(Ls, results["random"], '--', color='gray',
             label='Random phases', linewidth=1.2)
    plt.xlabel('Number of SIM layers $L$')
    plt.ylabel(r'Test loss $\mathcal{L}(\boldsymbol{\theta}^*)$')
    plt.title('Effect of SIM layer count on precoding performance')
    plt.yscale('log')
    plt.legend(loc='best', framealpha=0.95)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches='tight')
    plt.savefig(save_path.replace('.pdf', '.png'), dpi=300, bbox_inches='tight')
    print(f"Saved {save_path}")

    # ============================================================
# 9. Wall-clock timing + discrete phase quantisation experiments
# ============================================================
import time


def timing_comparison(model, cfg: SIMConfig, n_channels=50):
    """
    Measure wall-clock inference time per channel for each method.
    Reports mean ± std in milliseconds. This converts the 'iteration-matched'
    claim into a real-world deployment-relevant metric.
    """
    torch.manual_seed(77777)
    channels = []
    for _ in range(n_channels):
        H = random_channel(cfg.N_rx, cfg.M)
        G = random_channel(cfg.M, cfg.N_tx)
        T = torch.eye(cfg.N_rx, cfg.N_tx, dtype=torch.complex64)
        channels.append((H, G, T))

    # Warm-up (first call is always slower due to graph building)
    _ = model(channels[0][0], channels[0][1], channels[0][2])
    _, _ = baseline_adam(channels[0][0], channels[0][1], model.W,
                         channels[0][2], cfg, n_iters=10)

    def time_method(method_fn):
        times = []
        for H, G, T in channels:
            t0 = time.perf_counter()
            method_fn(H, G, T)
            t1 = time.perf_counter()
            times.append((t1 - t0) * 1000)  # ms
        return float(np.mean(times)), float(np.std(times))

    unf_mean, unf_std = time_method(lambda H, G, T: model(H, G, T))
    a10_mean, a10_std = time_method(
        lambda H, G, T: baseline_adam(H, G, model.W, T, cfg, n_iters=10)
    )
    a200_mean, a200_std = time_method(
        lambda H, G, T: baseline_adam(H, G, model.W, T, cfg, n_iters=200)
    )

    print("\n--- Wall-clock inference time per channel ---")
    print(f"  Unfolded (K=10):  {unf_mean:6.2f} ± {unf_std:5.2f} ms")
    print(f"  Adam (K=10):      {a10_mean:6.2f} ± {a10_std:5.2f} ms")
    print(f"  Adam (K=200):     {a200_mean:6.2f} ± {a200_std:5.2f} ms")
    print(f"  Speedup vs Adam-K200: {a200_mean / unf_mean:.1f}x")

    return {
        "unfolded": (unf_mean, unf_std),
        "adam_k10": (a10_mean, a10_std),
        "adam_k200": (a200_mean, a200_std),
        "speedup": a200_mean / unf_mean,
    }


def quantise_phases(theta, n_bits):
    """Quantise phase values to 2^n_bits discrete levels in [0, 2*pi)."""
    n_levels = 2 ** n_bits
    levels = torch.linspace(0, 2 * np.pi, n_levels + 1)[:-1]
    # Wrap theta into [0, 2*pi)
    theta_wrapped = theta % (2 * np.pi)
    # Find nearest level for each entry
    diffs = (theta_wrapped.unsqueeze(-1) - levels).abs()
    nearest = diffs.argmin(dim=-1)
    return levels[nearest]


def discrete_phase_study(model, cfg: SIMConfig, bit_levels=(1, 2, 3, 4),
                          n_channels=100):
    """
    Evaluate the unfolded solver under discrete phase-shift constraints.
    Quantises the learned phases to 2^n_bits levels and measures the
    resulting loss degradation.
    """
    torch.manual_seed(88888)
    channels = []
    for _ in range(n_channels):
        H = random_channel(cfg.N_rx, cfg.M)
        G = random_channel(cfg.M, cfg.N_tx)
        T = torch.eye(cfg.N_rx, cfg.N_tx, dtype=torch.complex64)
        channels.append((H, G, T))

    results = {"bits": ["continuous"] + list(bit_levels), "loss_mean": [], "loss_std": []}

    # Continuous baseline (no quantisation)
    losses_cont = []
    for H, G, T in channels:
        theta_star = model(H, G, T)
        losses_cont.append(objective(theta_star, H, G, model.W, T).item())
    results["loss_mean"].append(float(np.mean(losses_cont)))
    results["loss_std"].append(float(np.std(losses_cont)))
    print(f"\n--- Discrete phase quantisation study ---")
    print(f"  Continuous:  {results['loss_mean'][0]:.3f} ± {results['loss_std'][0]:.3f}")

    # Quantised variants
    for n_bits in bit_levels:
        losses_q = []
        for H, G, T in channels:
            theta_star = model(H, G, T)
            theta_q = quantise_phases(theta_star.detach(), n_bits)
            losses_q.append(objective(theta_q, H, G, model.W, T).item())
        results["loss_mean"].append(float(np.mean(losses_q)))
        results["loss_std"].append(float(np.std(losses_q)))
        print(f"  {n_bits}-bit ({2**n_bits} levels): "
              f"{results['loss_mean'][-1]:.3f} ± {results['loss_std'][-1]:.3f}")

    return results


def plot_discrete_phase(results, save_path="discrete_phase.pdf"):
    """Bar chart of loss vs phase bit-resolution."""
    plt.figure(figsize=(6, 4))
    labels = [str(b) for b in results["bits"]]
    means = results["loss_mean"]
    stds = results["loss_std"]

    x = np.arange(len(labels))
    colors = ["#1f77b4"] + ["#ff7f0e"] * (len(labels) - 1)
    bars = plt.bar(x, means, yerr=stds, capsize=4,
                   color=colors, edgecolor="black", linewidth=0.8)
    plt.xticks(x, labels)
    plt.xlabel("Phase resolution")
    plt.ylabel(r"Test loss $\mathcal{L}(\boldsymbol{\theta}^*)$")
    plt.title("Effect of discrete phase quantisation on performance")
    plt.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches='tight')
    plt.savefig(save_path.replace('.pdf', '.png'), dpi=300, bbox_inches='tight')
    print(f"Saved {save_path}")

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

    # ============================================================
    # Layer-count sensitivity sweep
    # ============================================================
    print("\n" + "=" * 60)
    print("Starting layer-count sweep (this will take ~60-90 minutes)")
    print("=" * 60)
    layer_counts = [2, 4, 6, 8]
    sweep_results = sweep_layer_count(layer_counts, cfg, n_test=50)
    plot_layer_sweep(sweep_results)
    print("Sweep complete!")

    # ============================================================
    # Wall-clock timing
    # ============================================================
    timing_results = timing_comparison(model, cfg, n_channels=50)

    # ============================================================
    # Discrete phase quantisation study
    # ============================================================
    discrete_results = discrete_phase_study(model, cfg,
                                             bit_levels=(1, 2, 3, 4),
                                             n_channels=100)
    plot_discrete_phase(discrete_results)