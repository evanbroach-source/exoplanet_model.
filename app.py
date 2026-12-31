# app.py isn't required for the rest of the model/program to work
# it's simply something to allow others at my schools Astronomy class or researchers to test it in their web browser via streamlit

import os
import sys
import subprocess
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

# Configure writable data directory for fwl-mors (essential for cloud/Chromebook hosting)
fwl_dir = os.path.abspath("fwl_data")
os.makedirs(fwl_dir, exist_ok=True)
os.environ.setdefault("FWL_DATA", fwl_dir)

from config.parameters import MYR_TO_SEC
from models.star import generate_flare_events
from simulation.solver import run_coupled_simulation

st.set_page_config(
    page_title="M-Dwarf Exoplanet Atmosphere Evolution Lab",
    page_icon="🪐",
    layout="wide"
)

# --- One-Time Cloud Setup for Mors Stellar Tracks ---
@st.cache_resource
def ensure_mors_tracks():
    if not os.listdir(fwl_dir):
        # Locate mors executable inside the active python environment (works on windows & Linux)
        scripts_dir = os.path.dirname(sys.executable)
        mors_exe = os.path.join(scripts_dir, "mors.exe" if os.name == "nt" else "mors")
        subprocess.run([mors_exe, "download", "all"], check=True)
    return True

with st.spinner("Initializing stellar evolution grids (first load takes ~15 seconds)..."):
    ensure_mors_tracks()

# --- Header ---
st.title("🪐 M-Dwarf Super-Earth Atmosphere Evolution Simulator")
st.markdown(
    "Explore how **host star XUV/flare activity** and **planetary interior outgassing** "
    "interact over 5 billion years to shape secondary atmospheres on rocky super-Earths."
)

# --- Sidebar Controls (Student & Researcher Friendly) ---
st.sidebar.header("1. Host Star Parameters")
star_mass = st.sidebar.slider("Stellar Mass ($M_\\odot$)", 0.10, 0.60, 0.50, step=0.05)
star_prot = st.sidebar.slider("Initial Rotation Period (days)", 0.5, 20.0, 1.0, step=0.5,
                              help="Faster rotators (1 day) stay XUV-active much longer than slow rotators (15 days).")

flare_preset = st.sidebar.selectbox(
    "Super-Flare Activity Level (1–500 Myr)",
    options=["Quiescent (No Super-Flares)", "Moderate Activity", "Extreme Flaring M-Dwarf"],
    index=1
)
flare_rates = {
    "Quiescent (No Super-Flares)": 0.0,
    "Moderate Activity": 5e-9,
    "Extreme Flaring M-Dwarf": 1.5e-8
}

st.sidebar.header("2. Planet & Interior Parameters")
a_orb = st.sidebar.slider("Orbital Distance (AU)", 0.015, 0.140, 0.050, step=0.005)
mp = st.sidebar.slider("Planet Mass ($M_\\oplus$)", 1.0, 5.0, 3.0, step=0.25)
delta_iw = st.sidebar.slider(
    "Mantle Redox State ($\\Delta\\mathrm{IW}$)", -2.5, 2.5, 1.0, step=0.5,
    help="Negative = reduced mantle (locks carbon in interior); Positive = oxidized mantle (outgasses CO2)."
)

st.sidebar.header("3. Initial Volatile Inventory")
h2o_init = st.sidebar.slider("Initial $\\mathrm{H_2O}$ (Earth Oceans)", 0.5, 10.0, 5.0, step=0.5)
co2_init = st.sidebar.slider("Initial $\\mathrm{CO_2}$ (Earth Oceans)", 0.1, 5.0, 2.0, step=0.2)
h2_init = st.sidebar.slider("Primordial $\\mathrm{H_2/He}$ Envelope (% of $M_p$)", 0.05, 2.0, 0.5, step=0.05) / 100.0

# --- Run Simulation ---
M_OCEAN = 1.4e21
rcore = mp**0.27

flares = generate_flare_events(
    t_start_s=1.0 * MYR_TO_SEC,
    t_end_s=500.0 * MYR_TO_SEC,
    flare_rate_per_day=flare_rates[flare_preset],
    e_min_j=5e26,
    e_max_j=1e28,
    duration_s=600.0,
    seed=42
)

with st.spinner("Evolving star, magma ocean, and atmosphere over 5 Gyr..."):
    res = run_coupled_simulation(
        star_mass_msun=star_mass,
        star_prot_days=star_prot,
        planet_mass_mearth=mp,
        planet_rcore_rearth=rcore,
        semi_major_axis_au=a_orb,
        delta_iw=delta_iw,
        m_init_h2_mearth=h2_init * mp,
        m_init_h2o_oceans=h2o_init,
        m_init_co2_oceans=co2_init,
        flare_events=flares,
        n_eval=500
    )

# --- Classify Final 5 Gyr Atmospheric State ---
h2_fin = max(float(res['M_atm_H2'][-1] / M_OCEAN), 0.0)
h2o_fin = max(float(res['M_atm_H2O'][-1] / M_OCEAN), 0.0)
co2_fin = max(float(res['M_atm_CO2'][-1] / M_OCEAN), 0.0)
sec_tot = h2o_fin + co2_fin

if sec_tot < 1e-3 and h2_fin < 1e-3:
    outcome_label = "Bare Rock (Stripped)"
elif h2_fin > sec_tot:
    outcome_label = "Primordial H2/He Retained"
elif co2_fin >= h2o_fin:
    outcome_label = "CO2-Dominated Secondary"
else:
    outcome_label = "H2O-Dominated Secondary"

# --- Top Summary Metric Cards ---
st.subheader("5 Gyr Simulation Summary")
col1, col2, col3, col4, col5 = st.columns(5)
col1.metric("5 Gyr Atmosphere Type", outcome_label)
col2.metric("Final Radius ($R_\\oplus$)", f"{res['Rp_rearth'][-1]:.2f}", f"Core: {rcore:.2f}")
col3.metric("Surviving $\\mathrm{H_2O}$", f"{h2o_fin:.2f} Oceans")
col4.metric("Surviving $\\mathrm{CO_2}$", f"{co2_fin:.2f} Oceans")
col5.metric("Super-Flares Simulated", f"{len(flares)}")

# --- 4-Panel Evolution Plot ---
fig, axes = plt.subplots(2, 2, figsize=(14, 8.5))

# Panel A: Atmospheric Composition
ax = axes[0, 0]
ax.loglog(res['age_myr'], np.maximum(res['M_atm_H2'] / M_OCEAN, 1e-7), lw=2, label="$\\mathrm{H_2/He}$ (Primordial)")
ax.loglog(res['age_myr'], np.maximum(res['M_atm_H2O'] / M_OCEAN, 1e-7), lw=2, label="$\\mathrm{H_2O}$ (Secondary)")
ax.loglog(res['age_myr'], np.maximum(res['M_atm_CO2'] / M_OCEAN, 1e-7), lw=2, label="$\\mathrm{CO_2}$ (Secondary)")
ax.set_title("Atmospheric Species Evolution")
ax.set_xlabel("Age [Myr]")
ax.set_ylabel("Atmospheric Mass [Earth Oceans]")
ax.set_ylim(1e-5, 1e3)
ax.grid(True, which="both", ls="--", alpha=0.4)
ax.legend()

# Panel B: Dynamic Radius Rp(t)
ax = axes[0, 1]
ax.semilogx(res['age_myr'], res['Rp_rearth'], lw=2.2, color="crimson", label="Total Radius $R_p(t)$")
ax.axhline(rcore, ls=":", color="black", label=f"Rocky Core ({rcore:.2f} $R_\\oplus$)")
ax.set_title("Planetary Radius Contraction")
ax.set_xlabel("Age [Myr]")
ax.set_ylabel("Radius [$R_\\oplus$]")
ax.grid(True, which="both", ls="--", alpha=0.4)
ax.legend()

# Panel C: Primary-to-Secondary Regime Transition
ax = axes[1, 0]
ax_twin = ax.twinx()
l1 = ax.semilogx(res['age_myr'], res['mu_g_mol'], lw=2, color="navy", label="Mean Mol. Weight $\\mu$ [g/mol]")
l2 = ax_twin.semilogx(res['age_myr'], res['w_primary'], lw=2, ls="--", color="teal", label="Primary Regime Weight $w_{\\mathrm{prim}}$")
ax.set_title("Primary-to-Secondary Regime Switch")
ax.set_xlabel("Age [Myr]")
ax.set_ylabel("Mean Molecular Weight $\\mu$ [g/mol]", color="navy")
ax_twin.set_ylabel("Primary Weight $w_{\\mathrm{prim}}$", color="teal")
ax.grid(True, which="both", ls="--", alpha=0.4)
lines = l1 + l2
ax.legend(lines, [l.get_label() for l in lines], loc="center right")

# Panel D: Dynamic Heating Efficiency
ax = axes[1, 1]
ax.semilogx(res['age_myr'], res['epsilon'], lw=2.2, color="darkorange", label="Dynamic $\\epsilon(M_p, R_p, F_{\\mathrm{XUV}})$")
ax.axhline(0.15, ls=":", color="gray", label="Fixed $\\epsilon = 0.15$ Assumption")
ax.set_title("XUV Heating Efficiency Evolution")
ax.set_xlabel("Age [Myr]")
ax.set_ylabel("Heating Efficiency $\\epsilon$")
ax.grid(True, which="both", ls="--", alpha=0.4)
ax.legend()

plt.tight_layout()
st.pyplot(fig)

# --- CSV Export for Class Worksheets / Research ---
df_export = pd.DataFrame({
    "age_myr": res["age_myr"],
    "T_mantle_K": res["T_mantle"],
    "Rp_Rearth": res["Rp_rearth"],
    "mu_g_mol": res["mu_g_mol"],
    "heating_efficiency_eps": res["epsilon"],
    "M_atm_H2_oceans": np.maximum(res["M_atm_H2"] / M_OCEAN, 0.0),
    "M_atm_H2O_oceans": np.maximum(res["M_atm_H2O"] / M_OCEAN, 0.0),
    "M_atm_CO2_oceans": np.maximum(res["M_atm_CO2"] / M_OCEAN, 0.0),
})
st.download_button(
    label="📥 Download 5 Gyr Evolution Data (CSV)",
    data=df_export.to_csv(index=False).encode("utf-8"),
    file_name=f"super_earth_{star_mass}Msun_{a_orb}AU.csv",
    mime="text/csv"
)