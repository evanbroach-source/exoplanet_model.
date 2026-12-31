import os

import numpy as np
import matplotlib.pyplot as plt
from models.star import generate_mors_star, extract_si_tracks
os.makedirs("figures/01_stellar_evolution", exist_ok=True)

# 1. Run ALL stellar evolution calculations first
mass = 0.5
rotators = {
    "Super Fast Rotator (0.5 days)": 0.5,
    "Fast Rotator (1 day)": 1.0,
    "Moderate Rotator (5 days)": 5.0,
    "Slow Rotator (15 days)": 15.0,
    "Super Slow Rotator (30 days)": 30.0
}

tracks_dict = {}
print("\n--- Cumulative XUV Energy Emitted (1 Myr to 5 Gyr) ---")
for label, prot in rotators.items():
    star = generate_mors_star(mass_msun=mass, prot_init_days=prot)
    tr = extract_si_tracks(star)
    tracks_dict[label] = (star, tr)

    # Calculate and print cumulative XUV energy immediately
    mask = tr['age_myr'] <= 5000.0
    total_energy_j = np.trapezoid(tr['Lxuv_W'][mask], tr['time_s'][mask])
    print(f" {label:26s}: {total_energy_j:.3e} J")

# 2. Build the 2x2 publication figure AFTER all calculations finish
fig, axes = plt.subplots(2, 2, figsize=(14, 9.5))

# Panel A (Top-Left): Rotation Period Spin-Down
for label, (star, tr) in tracks_dict.items():
    axes[0, 0].loglog(tr['age_myr'], tr['prot_days'], lw=2, label=label)
axes[0, 0].set_title(f"Rotational Spin-Down ({mass} $M_\\odot$)")
axes[0, 0].set_xlabel("Age [Myr]")
axes[0, 0].set_ylabel("Rotation Period [days]")
axes[0, 0].grid(True, which="both", ls="--", alpha=0.4)
axes[0, 0].legend()

# Panel B (Top-Right): Total High-Energy XUV Luminosity
for label, (star, tr) in tracks_dict.items():
    axes[0, 1].loglog(tr['age_myr'], tr['Lxuv_W'], lw=2, label=label)
axes[0, 1].set_title("Total XUV Luminosity ($L_X + L_{EUV}$)")
axes[0, 1].set_xlabel("Age [Myr]")
axes[0, 1].set_ylabel("$L_{XUV}$ [W]")
axes[0, 1].grid(True, which="both", ls="--", alpha=0.4)
axes[0, 1].legend()

# Panel C (Bottom-Left): Spectral Breakdown - Fast Rotator
_, fast_tr = tracks_dict["Fast Rotator (1 day)"]
axes[1, 0].loglog(fast_tr['age_myr'], fast_tr['Lx_W'], lw=2, label="X-ray ($L_X$)")
axes[1, 0].loglog(fast_tr['age_myr'], fast_tr['Leuv_W'], lw=2, label="Total EUV ($L_{EUV}$)")
axes[1, 0].loglog(fast_tr['age_myr'], fast_tr['Llya_W'], lw=2, ls="--", label="Lyman-$\\alpha$ ($L_{Ly\\alpha}$)")
axes[1, 0].set_title("Spectral Breakdown: Fast Rotator (1 day)")
axes[1, 0].set_xlabel("Age [Myr]")
axes[1, 0].set_ylabel("Luminosity [W]")
axes[1, 0].grid(True, which="both", ls="--", alpha=0.4)
axes[1, 0].legend()

# Panel D (Bottom-Right): Spectral Breakdown - Slow Rotator
_, slow_tr = tracks_dict["Slow Rotator (15 days)"]
axes[1, 1].loglog(slow_tr['age_myr'], slow_tr['Lx_W'], lw=2, label="X-ray ($L_X$)")
axes[1, 1].loglog(slow_tr['age_myr'], slow_tr['Leuv_W'], lw=2, label="Total EUV ($L_{EUV}$)")
axes[1, 1].loglog(slow_tr['age_myr'], slow_tr['Llya_W'], lw=2, ls="--", label="Lyman-$\\alpha$ ($L_{Ly\\alpha}$)")
axes[1, 1].set_title("Spectral Breakdown: Slow Rotator (15 days)")
axes[1, 1].set_xlabel("Age [Myr]")
axes[1, 1].set_ylabel("Luminosity [W]")
axes[1, 1].grid(True, which="both", ls="--", alpha=0.4)
axes[1, 1].legend()

# 3. Save and display ONCE at the very end
plt.tight_layout()
plt.savefig("figures/01_stellar_evolution/mdwarf_05_xuv_rotators.png", dpi=300)
print("\nSaved complete 4-panel figure to: figures/01_stellar_evolution/mdwarf_05_xuv_rotators.png")
plt.show()