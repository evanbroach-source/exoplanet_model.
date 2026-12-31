import os
import numpy as np
import matplotlib.pyplot as plt
from models.star import generate_mors_star, extract_si_tracks, extract_torque_budget

os.makedirs("figures/01_stellar_evolution", exist_ok=True)

#Full M-dwarf spectral range (~M6V to M0V; Mors grid minimum is 0.1 M_sun)
masses = [0.1, 0.15, 0.35, 0.5, 0.6]
rotators = {
    "Fast (1 d)": (1.0, "-"),
    "Moderate (5 d)": (5.0, "--"),
    "Slow (15 d)": (15.0, ":")
}
colors= {"Fast (1 d)": "tab:blue", "Moderate (5 d)": "tab:orange", "Slow (15 d)": "tab:green"}

#1. Pre compute all 15 M-dwarf evolutionary tracks (5 masses x 3 rotation periods)
grid_data = {}
for m in masses:
    grid_data[m] = {}
    for label, (p_init, _) in rotators.items():
        star = generate_mors_star(mass_msun=m, prot_init_days=p_init)
        grid_data[m][label] = (extract_si_tracks(star), extract_torque_budget(star))

# ============================================================
# Figure 1: Core M-Dwarf Benchmark (0.15 M_sun vs 0.5 M_sun)
# ============================================================

fig1, axes1 = plt.subplots(2, 2, figsize=(14, 9.5))
mdwarf_benchmark = [0.15, 0.5]

for col, m in enumerate(mdwarf_benchmark):
    regime = "Fully Convective" if m <= 0.35 else "Partially Convective"

    # Top Row: Rotational Spin Down
    ax_rot = axes1[0, col]
    for label, (_, ls) in rotators.items():
        tr, _ = grid_data[m][label]
        ax_rot.loglog(tr['age_myr'], tr['prot_days'], lw=2, ls=ls, color=colors[label], label=label)
    ax_rot.set_title(f"{m} $M_\\odot$ M-Dwarf ({regime})\nRotational Spin-Down")
    ax_rot.set_xlabel("Age [Myr]")
    ax_rot.set_ylabel("Rotation Period [days]")
    ax_rot.grid(True, which="both", ls="--", alpha=0.4)
    ax_rot.legend()

    # Bottom Row: Wind Torque vs Internal Core Envelope Coupling Torque
    ax_tq = axes1[1, col]
    for label, (_, ls) in rotators.items():
        tr, tq = grid_data[m][label]
        ax_tq.loglog(
            tr['age_myr'], np.abs(tq['torque_external_wind_Nm']),
            lw=2, ls=ls, color=colors[label], label=f"Wind: {label}"
        )
        if label == "Fast (1 d)" and not tq['is_fully_convective']:
            ax_tq.loglog(
                tr['age_myr'], np.abs(tq['torque_internal_env_Nm']),
                lw=2, ls="-.", color="crimson", label="Internal CE (Fast 1 d)"
            )
    ax_tq.set_title(f"{m} $M_\\odot$: Wind Braking vs. Internal CE Torque")
    ax_tq.set_xlabel("Age [Myr]")
    ax_tq.set_ylabel("Torque Magnitude $|\\tau|$ [N$\\cdot$m]")
    ax_tq.set_ylim(1e24, 1e33)
    ax_tq.grid(True, which="both", ls="--", alpha=0.4)
    ax_tq.legend(fontsize=8.5)

plt.tight_layout()
plt.savefig("figures/01_stellar_evolution/mdwarf_benchmark_torques.png", dpi=300)

# ====================================================================
# Figure 2: M-Dwarf Spectral Boundaries (0.10, 0.35, and 0.60 M_sun)
# ====================================================================
fig2, axes2 = plt.subplots(2, 3, figsize=(17, 9.5))
boundary_masses = [0.1, 0.35, 0.6]
subtypes = {0.1: "Late-M (~M6V)", 0.35: "Convective Boundary (~M3V)", 0.6: "Early-M (~M0V)"}

for col, m in enumerate(boundary_masses):
    # Top Row: Rotational Spin-Down
    ax_rot = axes2[0, col]
    for label, (_, ls) in rotators.items():
        tr, _ = grid_data[m][label]
        ax_rot.loglog(tr['age_myr'], tr['prot_days'], lw=2, ls=ls, color=colors[label], label=label)
    ax_rot.set_title(f"{m} $M_\\odot$ [{subtypes[m]}]\nRotational Spin-Down")
    ax_rot.set_xlabel("Age [Myr]")
    ax_rot.set_ylabel("Rotational Period [days]")
    ax_rot.grid(True, which="both", ls="--", alpha=0.4)
    if col == 0:
        ax_rot.legend()

    # Bottom Row: Wind Torque vs Internal Core Envelope Torque
    ax_tq = axes2[1, col]
    for label, (_, ls) in rotators.items():
        tr, tq = grid_data[m][label]
        ax_tq.loglog(
            tr['age_myr'], np.abs(tq['torque_external_wind_Nm']),
            lw=2, ls=ls, color=colors[label], label=f"Wind: {label}"
        )
        if label == "Fast (1 d)" and np.max(np.abs(tq['torque_internal_env_Nm'])) > 0:
            ax_tq.loglog(
                tr['age_myr'], np.abs(tq['torque_internal_env_Nm']),
                lw=2, ls="-.", color="crimson", label="Internal CE (Fast 1 d)"
            )
    ax_tq.set_title(f"{m} $M_\\odot$: Wind & Internal Torques")
    ax_tq.set_xlabel("Age [Myr]")
    ax_tq.set_ylabel("Torque Magnitude $|\\tau|$ [N$\\cdot$m]")
    ax_tq.set_ylim(1e24, 1e33)
    ax_tq.grid(True, which="both", ls="--", alpha=0.4)
    if col == 0:
        ax_tq.legend(fontsize=8.5)

plt.tight_layout()
plt.savefig("figures/01_stellar_evolution/mdwarf_boundaries_torques.png", dpi=300)

print("Saved M-Dwarf figures to figures/mdwarf_benchmark_torques.png and figures/mdwarf_boundaries_torques.png")
plt.show()


