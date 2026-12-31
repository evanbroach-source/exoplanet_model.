import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

from config.parameters import M_EARTH, R_EARTH, MYR_TO_SEC
from models.interior import compute_melt_fraction, compute_mantle_cooling_rate
from models.atmosphere import (
    compute_partial_pressures,
    compute_surface_temperature,
    compute_multispecies_exchange
)

os.makedirs("figures/02_interior_conservation", exist_ok=True)

# 1. Super-Earth Benchmark Parameters (3 M_earth rocky planet)
M_PLANET = 3.0 * M_EARTH
R_PLANET = 1.35 * R_EARTH # Approximate rocky super-Earth core radius [m]
M_MANTLE = 0.70 * M_PLANET # Silicate mantle mass (~70% of total mass) [kg]
T_EQ = 300.0 # Equilibrium irradiation temperature [K]
DELTA_IW = 1.0 # Oxidized mantle (+1 log unit above Iron-Wustite buffer)

# Initial Volatile Inventories [kg]
M_OCEAN = 1.4e21 # 1 Earth ocean mass [kg]
M_TOT_H2 = 0.01 * M_PLANET # 1% primordial H2/He envelope
M_TOT_H2O = 5.0 * M_OCEAN # 5 Earth oceans of water
M_TOT_CO2 = 2.0 * M_OCEAN # ~2.8e21 kg total carbon inventory

# Split initial inventories between interior melt and early atmosphere
T_mantle_0 = 2200.0
M_int_0 = {'H2_He': 0.02 * M_TOT_H2, 'H2O': 0.95 * M_TOT_H2O, 'CO2': 0.90 * M_TOT_CO2}
M_atm_0 = {'H2_He': 0.98 * M_TOT_H2, 'H2O': 0.05 * M_TOT_H2O, 'CO2': 0.10 * M_TOT_CO2}

# 7-Variable Differential State Vector:
# y = [T_mantle, M_int_H2, M_int_H2O, M_int_CO2, M_atm_H2, M_atm_H2O, M_atm_CO2]
y0 = [
    T_mantle_0,
    M_int_0['H2_He'], M_int_0['H2O'], M_int_0['CO2'],
    M_atm_0['H2_He'], M_atm_0['H2O'], M_atm_0['CO2']
]

# 2. Coupled Multi-Species Derivative Function (Zero Escape)
def closed_loop_multispecies_odes(t, y):
    T_mantle, m_int_h2, m_int_h2o, m_int_co2, m_atm_h2, m_atm_h2o, m_atm_co2 = y

    M_int_dict = {'H2_He': m_int_h2, 'H2O': m_int_h2o, 'CO2': m_int_co2}
    M_atm_dict = {'H2_He': m_atm_h2, 'H2O': m_atm_h2o, 'CO2': m_atm_co2}

    # Algebraic derived quantities at current timestep
    _, P_partials = compute_partial_pressures(M_atm_dict, M_PLANET, R_PLANET)
    T_surf = compute_surface_temperature(T_EQ, P_partials)

    # Differential cooling rate
    dT_dt = compute_mantle_cooling_rate(T_mantle, T_surf, R_PLANET, M_MANTLE)

    # Two-way species exchange rates (dM_atm/dt = -dM_int/dt)
    dM_atm = compute_multispecies_exchange(
        M_int_dict, M_atm_dict, T_mantle, M_PLANET, R_PLANET, M_MANTLE,
        delta_iw=DELTA_IW
    )

    return [
        dT_dt,
        -dM_atm['H2_He'], -dM_atm['H2O'], -dM_atm['CO2'],
        dM_atm['H2_He'], dM_atm['H2O'], dM_atm['CO2']
    ]

# 3. Integrate from 0 to 500 Myr using stiff Radau solver
t_span = (0.0, 500.0 * MYR_TO_SEC)
t_eval = np.linspace(0.0, 500.0 * MYR_TO_SEC, 1000)

sol = solve_ivp(
    closed_loop_multispecies_odes,
    t_span,
    y0,
    method="Radau",
    t_eval=t_eval,
    rtol=1e-9,
    atol=1e-11
)

# 4. Extract Results & Verify Mass Conservation for ALL Three Species
age_myr = sol.t / MYR_TO_SEC
T_mantle_arr = sol.y[0]
phi_arr = np.array([compute_melt_fraction(T) for T in T_mantle_arr])

species_totals = {'H2_He': M_TOT_H2, 'H2O': M_TOT_H2O, 'CO2': M_TOT_CO2}
idx_map = {'H2_He': (1, 4), 'H2O': (2, 5), 'CO2': (3, 6)}

print(f"\n=== 7-Variable Closed-Loop Conservation Audit (Delta IW = {DELTA_IW:+.1f}) ===")
print(f" Solver Status: {sol.message}")
max_overall_rel_err = 0.0

for sp, m_init_tot in species_totals.items():
    i_int, i_atm = idx_map[sp]
    m_sum = sol.y[i_int] + sol.y[i_atm]
    rel_err = np.max(np.abs(m_sum - m_init_tot)) / m_init_tot
    max_overall_rel_err = max(max_overall_rel_err, rel_err)
    print(f" [{sp:5s}] Max Relative Error: {rel_err:.3e} | Final Atm Mass: {sol.y[i_atm][-1]:.3e} kg")

assert max_overall_rel_err < 1e-12, f"Conservation check failed! Error: {max_overall_rel_err}"
print(" PASS: All species conserved to machine precision (< 1e-12)!")

# 5. Plot Multi-Species Outgassing & Crystallization
fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

# Panel A: Mantle Cooling & Smooth Melt Fraction
ax0_twin = axes[0].twinx()
l1 = axes[0].plot(age_myr, T_mantle_arr, lw=2, color="firebrick", label="Mantle Temp [K]")
l2 = ax0_twin.plot(age_myr, phi_arr, lw=2, ls="--", color="darkorange", label="Melt Fraction $\\phi$")
axes[0].set_title("Smooth Magma Ocean Crystallization")
axes[0].set_xlabel("Time [Myr]")
axes[0].set_ylabel("Mantle Temperature [K]", color="firebrick")
ax0_twin.set_ylabel("Melt Fraction $\\phi$", color="darkorange")
axes[0].grid(True, ls="--", alpha=0.4)
lines = l1 + l2
axes[0].legend(lines, [l.get_label() for l in lines], loc="center right")

# Panel B: Atmospheric Species Growth (in Earth Oceans)
axes[1].plot(age_myr, sol.y[4] / M_OCEAN, lw=2, label="$\\mathrm{H_2/He}$ (Primordial)")
axes[1].plot(age_myr, sol.y[5] / M_OCEAN, lw=2, label="$\\mathrm{H_2O}$ (Outgassed)")
axes[1].plot(age_myr, sol.y[6] / M_OCEAN, lw=2, label="$\\mathrm{CO_2}$ (Outgassed)")
axes[1].set_title(f"Atmospheric Inventory Growth ($\\Delta\\mathrm{{IW}}={DELTA_IW:+.1f}$)")
axes[1].set_xlabel("Time [Myr]")
axes[1].set_ylabel("Atmospheric Mass [Earth Oceans]")
axes[1].grid(True, ls="--", alpha=0.4)
axes[1].legend()

# Panel C: Total Conserved Inventories Check
for sp, (i_int, i_atm) in idx_map.items():
    axes[2].plot(age_myr, (sol.y[i_int] + sol.y[i_atm]) / M_OCEAN, lw=2, ls="--", label=f"Total {sp}")
axes[2].set_title("Multi-Species Mass Conservation Check")
axes[2].set_xlabel("Time [Myr]")
axes[2].set_ylabel("Total Planet Inventory [Earth Oceans]")
axes[2].grid(True, ls="--", alpha=0.4)
axes[2].legend()

plt.tight_layout()
plt.savefig("figures/02_interior_conservation/closed_loop_multispecies_conservation.png", dpi=300)
print("Saved figure to: figures/02_interior_conservation/closed_loop_multispecies_conservation.png")
plt.show()