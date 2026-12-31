import os
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

from config.parameters import MYR_TO_SEC
from models.star import generate_flare_events
from simulation.solver import run_coupled_simulation

os.makedirs("figures/04_monte_carlo", exist_ok=True)
os.makedirs("data", exist_ok=True)

M_OCEAN = 1.4e21 # 1 Earth ocean [kg]

def run_monte_carlo_ensemble(n_runs=200, star_mass_msun=0.5, seed=101):
    """
    Runs an N=200 Monte Carlo population ensemble varying 3 stellar activity drivers
    and 3 planetary/interior parameters, saving results to CSV.
    """
    rng = np.random.default_rng(seed)
    t_start_wall = time.time()

    # Sample 6 independent physical parameters across N=200 systems
    prot_samples = 10.0**rng.uniform(np.log10(0.5), np.log10(20.0), size=n_runs)
    flare_rate_samples = rng.uniform(0.0, 1.5e-9, size=n_runs)
    a_orb_samples = rng.uniform(0.015, 0.14, size=n_runs)
    delta_iw_samples = rng.uniform(-2.5, 2.5, size=n_runs)
    co2_init_samples = rng.uniform(0.05, 3.0, size=n_runs)
    h2o_init_samples = rng.uniform(0.5, 10.0, size=n_runs)
    mp_samples = rng.uniform(1.5, 5.0, size=n_runs)

    records = []
    print(f"Starting Monte Carlo Population Sweep (N = {n_runs}, M_star = {star_mass_msun} M_sun)...")

    for i in range(n_runs):
        prot = float(prot_samples[i])
        f_rate = float(flare_rate_samples[i])
        a_orb = float(a_orb_samples[i])
        diw = float(delta_iw_samples[i])
        h2o_0 = float(h2o_init_samples[i])
        co2_0 = float(co2_init_samples[i])
        mp = float(mp_samples[i])
        rcore = mp**0.27 # Standard rocky super Earth mass radius scaling

        # Generate stochastic flare sequence for this star (1 - 500 Myr active phase)
        flares = generate_flare_events(
            t_start_s=1.0 * MYR_TO_SEC,
            t_end_s=500.0 * MYR_TO_SEC,
            flare_rate_per_day=f_rate,
            e_min_j=2e27,
            e_max_j=1e28,
            duration_s=600.0,
            seed=seed + i
        )

        res = run_coupled_simulation(
            star_mass_msun=star_mass_msun,
            star_prot_days=prot,
            planet_mass_mearth=mp,
            planet_rcore_rearth=rcore,
            semi_major_axis_au=a_orb,
            delta_iw=diw,
            m_init_h2_mearth=0.005,
            m_init_h2o_oceans=h2o_0,
            m_init_co2_oceans=co2_0,
            t_start_myr=1.0,
            t_end_myr=5000.0,
            flare_events=flares,
            n_eval=300
        )

        # Extract key evolutionary metrics: crossover time, final inventories, survival state
        age = res['age_myr']
        w_prim = res['w_primary']
        cross_idx = np.where(w_prim < 0.5)[0]
        t_cross_myr = float(age[cross_idx[0]]) if len(cross_idx) > 0 else 5000.0

        h2_fin = float(res['M_atm_H2'][-1] / M_OCEAN)
        h2o_fin = float(res['M_atm_H2O'][-1] / M_OCEAN)
        co2_fin = float(res['M_atm_CO2'][-1] / M_OCEAN)
        sec_tot_fin = h2o_fin + co2_fin
        mu_fin = float(res['mu_g_mol'][-1])

        # Classify 5 Gyr atmospheric outcome
        if sec_tot_fin < 1e-3 and h2_fin < 1e-3:
            regime = "Bare Rock (Stripped)"
        elif h2_fin > sec_tot_fin:
            regime = "Primordial H2/He Retained"
        elif co2_fin >= h2o_fin:
            regime = "CO2-Dominated Secondary"
        else:
            regime = "H2O-Dominated Secondary"

        records.append({
            'run_id': i,
            'prot_init_d': prot,
            'flare_rate_per_day': f_rate,
            'n_superflares': len(flares),
            'a_orb_au': a_orb,
            'delta_iw': diw,
            'h2o_init_oceans': h2o_0,
            'co2_init_oceans': co2_0,
            'planet_mass_mearth': mp,
            'planet_rcore_rearth': rcore,
            't_cross_myr': t_cross_myr,
            'h2_final_oceans': h2_fin,
            'h2o_final_oceans': h2o_fin,
            'co2_final_oceans': co2_fin,
            'sec_total_final_oceans': sec_tot_fin,
            'mu_final_gmol': mu_fin,
            'final_regime': regime
        })

        if (i + 1) % 5 == 0 or (i + 1) == n_runs:
            elapsed = time.time() - t_start_wall
            print(f" Completed {i + 1}/{n_runs} runs ({elapsed:.1f}s elapsed)...")

    df = pd.DataFrame(records)
    csv_path = f"data/mc_ensemble_{n_runs}.csv"
    df.to_csv(csv_path, index=False)
    print(f"\nSaved full ensemble dataset to: {csv_path}")
    return df

def generate_monte_carlo_figures(df):
    """Generates 3 focused multi-panel figures separating stellar, interior, and coupled effects."""
    # ==========================================================================
    # FIGURE 1: Stellar Activity Forcing vs. Atmospheric Survival
    # ==========================================================================
    fig1, axes1 = plt.subplots(1, 2, figsize=(14, 5.5))

    sc1 = axes1[0].scatter(
        df['prot_init_d'], np.maximum(df['sec_total_final_oceans'], 1e-4),
        c=df['a_orb_au'], cmap='viridis', alpha=0.85, edgecolors='k', s=45
    )
    axes1[0].set_xscale('log')
    axes1[0].set_yscale('log')
    axes1[0].set_title("Secondary Atmosphere Survival vs. Initial Stellar Rotation")
    axes1[0].set_xlabel("Initial Stellar Rotation Period $P_{\\mathrm{rot, 0}}$ [days]")
    axes1[0].set_ylabel("5 Gyr Secondary Atmosphere ($\\mathrm{H_2O + CO_2}$) [Earth Oceans]")
    axes1[0].grid(True, which="both", ls="--", alpha=0.4)
    plt.colorbar(sc1, ax=axes1[0], label="Orbital Distance [AU]")

    sc2 = axes1[1].scatter(
        df['n_superflares'], df['t_cross_myr'],
        c=df['a_orb_au'], cmap='plasma', alpha=0.85, edgecolors='k', s=45
    )
    axes1[1].set_yscale('log')
    axes1[1].set_title("Primary-to-Secondary Crossover Time vs. Super-Flare Count")
    axes1[1].set_xlabel("Cumulative Super-Flares (1–500 Myr)")
    axes1[1].set_ylabel("Primary-to-Secondary Crossover Time $t_{\\mathrm{cross}}$ [Myr]")
    axes1[1].grid(True, which="both", ls="--", alpha=0.4)
    plt.colorbar(sc2, ax=axes1[1], label="Orbital Distance [AU]")

    plt.tight_layout()
    plt.savefig("figures/04_monte_carlo/fig1_stellar_forcing_erosion.png", dpi=300)

    # ==========================================================================
    # FIGURE 2: Interior Redox & Geochemical Composition
    # ==========================================================================
    fig2, axes2 = plt.subplots(1, 2, figsize=(14, 5.5))

    # Filter to planets that actually retained an atmosphere (> 1e-3 Earth Oceans)
    has_atm = df['sec_total_final_oceans'] > 1e-3
    co2_clean = np.maximum(df.loc[has_atm, 'co2_final_oceans'], 0.0)
    tot_clean = np.maximum(df.loc[has_atm, 'sec_total_final_oceans'], 1e-9)
    co2_frac = co2_clean / tot_clean

    sc3 = axes2[0].scatter(
        df.loc[has_atm, 'delta_iw'], co2_frac,
        c=df.loc[has_atm, 'mu_final_gmol'], cmap='coolwarm', alpha=0.85, edgecolors='k', s=45
    )
    axes2[0].set_ylim(-0.05, 1.05)
    axes2[0].set_title("Atmospheric $\\mathrm{CO_2}$ Fraction vs. Mantle Redox State")
    axes2[0].set_xlabel("Mantle Oxygen Fugacity $\\Delta\\mathrm{IW}$ [$\\log_{10} f\\mathrm{O}_2$]")
    axes2[0].set_ylabel("5 Gyr $\\mathrm{CO_2 / (H_2O + CO_2)}$ Mass Fraction")
    axes2[0].grid(True, ls="--", alpha=0.4)
    plt.colorbar(sc3, ax=axes2[0], label="Final Mean Molecular Weight $\\mu$ [g/mol]")

    sc4 = axes2[1].scatter(
        df['h2o_init_oceans'], np.maximum(df['sec_total_final_oceans'], 1e-4),
        c=df['planet_mass_mearth'], cmap='cividis', alpha=0.85, edgecolors='k', s=45
    )
    axes2[1].set_yscale('log')
    axes2[1].set_title("Volatile Retention vs. Initial Budget & Planet Mass")
    axes2[1].set_xlabel("Initial $\\mathrm{H_2O}$ Inventory [Earth Oceans]")
    axes2[1].set_ylabel("5 Gyr Surviving Secondary Atmosphere [Earth Oceans]")
    axes2[1].grid(True, which="both", ls="--", alpha=0.4)
    plt.colorbar(sc4, ax=axes2[1], label="Planet Mass [$M_\\oplus$]")

    plt.tight_layout()
    plt.savefig("figures/04_monte_carlo/fig2_interior_redox_composition.png", dpi=300)

    # ==========================================================================
    # FIGURE 3: Coupled Survival Regimes & Spearman Sensitivity Ranking
    # ==========================================================================
    fig3, axes3 = plt.subplots(1, 2, figsize=(15, 5.8))

    # Panel A: Population Regime Breakdown Bar Chart
    regime_counts = df['final_regime'].value_counts()
    axes3[0].bar(regime_counts.index, regime_counts.values, color=['#2b5c8f', '#d95f02', '#7570b3', '#666666'], edgecolor='k')
    axes3[0].set_title(f"5 Gyr Atmospheric Outcomes (N = {len(df)} Super-Earths)")
    axes3[0].set_ylabel("Number of Planets")
    axes3[0].tick_params(axis='x', rotation=18)
    axes3[0].grid(True, axis='y', ls="--", alpha=0.4)

    # Panel B: Spearman Rank Sensitivity Correlation with Secondary Survival
    drivers = {
        'Orbital Distance (AU)': 'a_orb_au',
        'Initial H2O Budget': 'h2o_init_oceans',
        'Planet Mass (Mp)': 'planet_mass_mearth',
        'Initial Star Prot': 'prot_init_d',
        'Mantle Redox (dIW)': 'delta_iw',
        'Super-Flare Rate': 'flare_rate_per_day'
    }
    labels = list(drivers.keys())
    corrs = [spearmanr(df[col], df['sec_total_final_oceans']).statistic for col in drivers.values()]
    sorted_idx = np.argsort(np.abs(corrs))

    bar_colors = ['crimson' if corrs[i] < 0 else 'seagreen' for i in sorted_idx]
    axes3[1].barh([labels[i] for i in sorted_idx], [corrs[i] for i in sorted_idx], color=bar_colors, edgecolor='k')
    axes3[1].axvline(0.0, color='black', lw=1)
    axes3[1].set_title("Sensitivity Ranking: Correlation with Secondary Survival")
    axes3[1].set_xlabel("Spearman Rank Correlation $\\rho$ (Green = Enhances, Red = Erodes)")
    axes3[1].set_xlim(-1.0, 1.0)
    axes3[1].grid(True, axis='x', ls="--", alpha=0.4)

    plt.tight_layout()
    plt.savefig("figures/04_monte_carlo/fig3_coupled_survival_regimes.png", dpi=300)
    print("Saved all 3 Monte Carlo figures to figures/04_monte_carlo/")
    plt.show()

if __name__ == "__main__":
    df_results = run_monte_carlo_ensemble(n_runs=200, star_mass_msun=0.5, seed=101)
    print("\n--- Population Regime Summary ---")
    print(df_results['final_regime'].value_counts())
    generate_monte_carlo_figures(df_results)