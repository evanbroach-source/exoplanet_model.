import os
import numpy as np
import matplotlib.pyplot as plt

from config.parameters import MYR_TO_SEC
from models.star import generate_flare_events
from simulation.solver import run_coupled_simulation

os.makedirs("figures/03_coupled_evolution", exist_ok=True)
M_OCEAN = 1.4e21 # 1 Earth ocean mass [kg]

# 1. Pre-generate discrete super flare windows during the active young M-dwarf phase (1 - 500 Myr)
# Kept to ~90 energetic super-flares so segmented LSODA integration runs in a few seconds
flares = generate_flare_events(
    t_start_s=1.0 * MYR_TO_SEC,
    t_end_s=500.0 * MYR_TO_SEC,
    flare_rate_per_day=5e-9, # ~900 major super flares during saturation phase
    e_min_j=5e26, # 5x10^33 erg minimum flare energy
    e_max_j=1e28, # 10^35 erg maximum flare energy
    duration_s=600.0, # 10 minute flare duration
    seed=42
)
print(f"Pre-generated {len(flares)} discrete super flare windows.")

# 2. Run Baseline Case A: Quiescent M-Dwarf (No Flares)
print("Running Case A: Quiescent M-dwarf evolution (1 Myr to 5 Gyr)...")
res_quiet = run_coupled_simulation(
    star_mass_msun=0.5,
    star_prot_days=1.0,
    planet_mass_mearth=3.0,
    planet_rcore_rearth=1.35,
    semi_major_axis_au=0.05,
    delta_iw=1.0,
    flare_events=[]
)

# 3. Run Case B: Flaring M-Dwarf (With Segmented Super Flares)
print("Running Case B: Flaring M-dwarf evolution (segmented Radau solver)...")
res_flare = run_coupled_simulation(
    star_mass_msun=0.5,
    star_prot_days=1.0,
    planet_mass_mearth=3.0,
    planet_rcore_rearth=1.35,
    semi_major_axis_au=0.05,
    delta_iw=1.0,
    flare_events=flares
)

# 4. Print 5 Gyr Final Atmospheric Survival Summary
print("\n=== 5 Gyr Atmospheric Survival Comparison ===")
for label, res in [("Quiescent (No Flares)", res_quiet), ("Flaring M-Dwarf", res_flare)]:
    print(f"\n[{label}]")
    print(f" Final Radius Rp: {res['Rp_rearth'][-1]:.3f} R_earth (Core: 1.350 R_earth)")
    print(f" Final Mean Mol Wt mu: {res['mu_g_mol'][-1]:.2f} g/mol")
    print(f" Final Heating Eff ep: {res['epsilon'][-1]:.4f}")
    print(f" Surviving H2/He: {res['M_atm_H2'][-1] / M_OCEAN:.3e} Earth Oceans")
    print(f" Surviving H2O: {res['M_atm_H2O'][-1] / M_OCEAN:.3f} Earth Oceans")
    print(f" Surviving CO2: {res['M_atm_CO2'][-1] / M_OCEAN:.3f} Earth Oceans")

# 5. Plot 4-Panel Coupled Evolution Diagnostic
fig, axes = plt.subplots(2, 2, figsize=(15, 9.5))

# Panel A: Atmospheric Species Evolution (Flaring Case)
ax = axes[0, 0]
ax.loglog(res_flare['age_myr'], np.maximum(res_flare['M_atm_H2'] / M_OCEAN, 1e-8), lw=2, label="$\\mathrm{H_2/He}$ (Primordial)")
ax.loglog(res_flare['age_myr'], np.maximum(res_flare['M_atm_H2O'] / M_OCEAN, 1e-8), lw=2, label="$\\mathrm{H_2O}$ (Secondary)")
ax.loglog(res_flare['age_myr'], np.maximum(res_flare['M_atm_CO2'] / M_OCEAN, 1e-8), lw=2, label="$\\mathrm{CO_2}$ (Secondary)")
ax.set_title("Atmospheric Composition Evolution (Flaring 0.5 $M_\\odot$)")
ax.set_xlabel("Age [Myr]")
ax.set_ylabel("Atmospheric Mass [Earth Oceans]")
ax.set_ylim(1e-6, 1e3)
ax.grid(True, which="both", ls="--", alpha=0.4)
ax.legend()

# Panel B: Dynamic Planetary Radius Rp(t) Contraction
ax = axes[0, 1]
ax.semilogx(res_quiet['age_myr'], res_quiet['Rp_rearth'], lw=2, ls="--", label="Quiescent $R_p(t)$")
ax.semilogx(res_flare['age_myr'], res_flare['Rp_rearth'], lw=2, color="crimson", label="Flaring $R_p(t)$")
ax.axhline(1.35, ls=":", color="black", label="Rocky Core Radius (1.35 $R_\\oplus$)")
ax.set_title("Dynamic Radius Contraction (Lopez & Fortney)")
ax.set_xlabel("Age [Myr]")
ax.set_ylabel("Planetary Radius [$R_\\oplus$]")
ax.grid(True, which="both", ls="--", alpha=0.4)
ax.legend()

# Panel C: Smooth Regime Switching (Mean Molecular Weight mu & Weight w_primary)
ax = axes[1, 0]
ax_twin = ax.twinx()
l1 = ax.semilogx(res_flare['age_myr'], res_flare['mu_g_mol'], lw=2, color="navy", label="Mean Mol. Weight $\\mu$ [g/mol]")
l2 = ax_twin.semilogx(res_flare['age_myr'], res_flare['w_primary'], lw=2, ls="--", color="teal", label="Primary Regime Weight $w_{\\mathrm{prim}}$")
ax.set_title("Primary-to-Secondary Regime Transition")
ax.set_xlabel("Age [Myr]")
ax.set_ylabel("Mean Molecular Weight $\\mu$ [g/mol]", color="navy")
ax_twin.set_ylabel("Logistic Primary Weight $w_{\\mathrm{prim}}$", color="teal")
ax.grid(True, which="both", ls="--", alpha=0.4)
lines = l1 + l2
ax.legend(lines, [l.get_label() for l in lines], loc="center right")

# Panel D: Dynamic XUV Heating Efficiency epsilon(t)
ax = axes[1, 1]
ax.semilogx(res_quiet['age_myr'], res_quiet['epsilon'], lw=2, ls="--", label="Quiescent $\\epsilon(t)$")
ax.semilogx(res_flare['age_myr'], res_flare['epsilon'], lw=2, color="darkorange", label="Flaring $\\epsilon(t)$")
ax.axhline(0.15, ls=":", color="gray", label="Fixed $\\epsilon = 0.15$ Assumption")
ax.set_title("Dynamic XUV Heating Efficiency $\\epsilon(M_p, R_p, F_{\\mathrm{XUV}})$")
ax.set_xlabel("Age [Myr]")
ax.set_ylabel("Heating Efficiency $\\epsilon$")
ax.grid(True, which="both", ls="--", alpha=0.4)
ax.legend()

plt.tight_layout()
plt.savefig("figures/03_coupled_evolution/coupled_super_earth_evolution.png", dpi=300)
print("\nSaved figure to: figures/03_coupled_evolution/coupled_super_earth_evolution.png")
plt.show()