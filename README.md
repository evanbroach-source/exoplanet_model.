###
exoplanet_model.
Link to limited browser simulator:
https://exoplanetmodel-jpw49gq77lhpcyiiuvuhx2.streamlit.app

This model was made to look at how stellar activity histories and planetary interior processes interact to determine the long term survival and compositional evolution of secondary atmospheres on rocky super earths orbiting M-dwarfs.

Coupled M-dwarf XUV/flare activity, magma ocean crystallization, and secondary atmosphere evolution module.

 
# Architecture overview (config/, models/, simulation/, analysis/)


### Configuration ('config/parameters.py')
All physical constants, unit conversions, and model parameters are centralized in 'config/parameters.py' in strict SI units ('kg', 'm', 's', 'w', 'Pa') to prevent unit conversion bugs inside the ODE solver:

* Astrophysical Constants: Fundamental constants ($G$, $\sigma_{\mathrm{SB}}$, $M_\odot$, $R_\odot$, $L_odot$, $M_\oplus$, $R_oplus$, $\mathrm{AU}$) sourced from 'astropy.constants'.

* Interior & Solubility Constants: Silicate mantle heat capacity ($c_p$), latent heat of fusion ($L_{\mathrm{fusion}}$), solidus/liquidus temperatures, and Henry's law melt solubility scalings ($K_{\mathrm{H_2O}}$, $K_{\mathrm{CO2}}$, $K_{\mathrm{H_2}}$).

* Atmospheric & SPectral Scaling: Species molar masses ($\mathrm{H_2/He}$, $\mathrm{H_2O}$, $\mathrm{CO_2}$) and M-dwarf UV band ratios ($L_{\mathrm{FUV}}$, $L_{\mathrm{NUV}}$).


### Models ('models/star.py', 'models/interior.py', 'models/atmosphere.py')

# models/star.py:
Houses the stellar evolution and stellar radiation & wind modules 
(includes core - envelope differential rotation ODEs), torque diagnostics,
spectral bandsplitting (X-ray, EUV, FUV, Ly-alpha, NUV, Optical/IR) and stochastic flare generation

Uses the Johnstone et al. (2021) Mors evolutionary model for a given stellar mass and initial rotational period, converting applicable units to strict SI units.

# models/interior.py:
- Computes mantle melt fraction,
- latent heat capacity,
- mantle computing rate,
- equilibrium for atmospheric species

# models/atmosphere.py:
Houses atmosphere-interior conservation and escape physics for species.

- Computes mean molecular weight from species masses,
- total and species partial surface pressures,
- surface temperatures,
- two-way exchange rates,
- dynamic planetary radius using a smooth Lopez & Fortney envelope mass-radius scaling,
- dynamic heating efficiency epsilon inspired by Owen & Jackson / Kubyshinka et al. Scales down at high gravitational potential and low XUV irradiation (radiative cooling limit),
- species specific atmospheric escape rates using a smooth logistic switch between primary (H/He dominated) and secondary (high mu) stages


### Solver ('simulation/solver.py')
- single call coupled ODE solver integrating stellar XUV/flares,
- magma ocean cooling/redox partitioning,
- regime switching escape


### Analysis ('analysis/monte_carlo.py', 'analysis/test_closed_loop.py', 'analysis/test_coupled_planet.py', 'analysis/mass_torque_comparison.py')

# analysis/monte_carlo.py:
 Runs a 200 Monte Carlo population ensemble varying 3 stellar activity drivers and 3 planetary/interior parameters
- generates stochastic flare sequence for the star (1 - 500 Myr active phase),
- extracts crossover time, final inventories, survival state,
- classifies the 5 Gyr atmospheric outcome (Bare rock(stripped), Primordial H2/He retained, CO2 dominated secondary, and H2O dominated secondary)

Generates 3 figures:

- Figure 1: Stellar Activity Forcing vs. Atmospheric Survival
- Figure 2: Interior Redox & Geochemical Composition (Filtered to planets that retained atmospheres)
- Figure 3: Coupled Survival Regimes & Spearman Sensitivity Ranking

# analysis/test_closed_loop.py:
Verifies conservation between the interior and atmosphere species

Generates 1 figure (Plots Multi-Species Outgassing & Crystallization):

- Panel A: Mantle Cooling & Smooth Melt Fraction
- Panel B: Atmospheric Species Growth (in Earth Oceans)
- Panel C: Total Conserved Inventories Check

# analysis/test_coupled_planet.py:
Couples the closed loop test with the M-dwarf star.
Pre-generate discrete super flare windows during the active young M-dwarf phase (1 - 500 Myr)
Kept to ~90 energetic super-flares so segmented LSODA integration runs in a few seconds

- Case A: Runs a baseline case with no flares
- Case B: Flaring M-Dwarf (With Segmented Super Flares)
- Prints 5 Gyr final Atmospheric Summary

Generates 1 figure: 
- Panel A: Atmospheric Species Evolution (Flaring Case)
- Panel B: Dynamic Planetary Radius Rp(t) Contraction
- Panel C: Smooth Regime Switching (Mean Molecular Weight mu & Weight w_primary)
- Panel D: Dynamic XUV Heating Efficiency epsilon(t)

# analysis/mass_torque_comparison.py:
Compares stellar mass and torque against differing initial rotational periods (1, 5, and 15 days) and initial stellar masses (0.1, 0.15, 0.35, 0.5, 0.6)

Generates 2 figures:
- Figure 1: Core M-Dwarf Benchmark (0.15 M_sun vs 0.5 M_sun)
    Top panel/A: Rotational Spin Down
    Bottom Row/B: Wind Torque vs Internal Core Envelope Coupling Torque
- Figure 2: M-Dwarf Spectral Boundaries (0.10, 0.35, and 0.60 M_sun)
    Top Row: Rotational Spin-Down
    Bottom Row: Wind Torque vs Internal Core Envelope Torque

================================================================================================================================
### Quickstart: Installation & Usage

### 1. Clone & Set Up a Virtual Environment
```bash
git clone https://github.com<evanbroach-source>/exoplanet_model.git
cd exoplanet_model

# Create and activate a virtual environment
python -m venv .venv
# On Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# On macOS / Linux:
source .venv/bin/activate
```

### 2. Install Dependencies & Stellar Evolution Tracks
Install the required scientific Python packages (or install this repository directly in editable mode) and download the Spada et al. (2013) stellar evolution tracks required by `fwl-mors`:

```bash
pip install -r requirements.txt
# Optional: install as an importable local package once pyproject.toml is added
pip install -e .

# Download underlying stellar structure tracks for Mors (one-time setup)
mors download all
```

### 3. Run Validation & Coupled Simulations
Run any of the standalone analysis scripts from the root repository directory using Python's `-m` flag:

```bash
# 1. Stellar rotation, XUV decay, and core-envelope torque benchmarks
python -m analysis.mass_torque_comparison

# 2. Closed-loop magma ocean crystallization & volatile mass conservation check
python -m analysis.test_closed_loop

# 3. Single super-Earth 5 Gyr evolution (quiescent vs. stochastic super-flares)
python -m analysis.test_coupled_planet

# 4. Population synthesis (N = 200 Monte Carlo ensemble & sensitivity ranking)
python -m analysis.monte_carlo
```

### 4. Python API Example (Custom Single-Planet Run)
You can also import `run_coupled_simulation` directly into your own scripts or notebooks:

```python
from config.parameters import MYR_TO_SEC
from models.star import generate_flare_events
from simulation.solver import run_coupled_simulation

# Pre-generate discrete super-flares during the first 500 Myr
flares = generate_flare_events(
    t_start_s=1.0 * MYR_TO_SEC,
    t_end_s=500.0 * MYR_TO_SEC,
    flare_rate_per_day=5e-9,
    seed=42
)

# Evolve a 3 M_earth rocky super-Earth around a 0.5 M_sun M-dwarf to 5 Gyr
results = run_coupled_simulation(
    star_mass_msun=0.5,
    star_prot_days=1.0,
    planet_mass_mearth=3.0,
    planet_rcore_rearth=1.35,
    semi_major_axis_au=0.05,
    delta_iw=1.0,
    flare_events=flares
)

print(f"5 Gyr Surviving H2O: {results['M_atm_H2O'][-1] / 1.4e21:.2f} Earth Oceans")
print(f"5 Gyr Surviving CO2: {results['M_atm_CO2'][-1] / 1.4e21:.2f} Earth Oceans")

================================================================================================================================

## How to Cite
If you use this model, web simulator, or dataset in your research or coursework, please cite this repository (as well as the underlying stellar evolution tracks from Johnstone et al. 2021):
**Plain Text**
Evan A. Broach(2027). *Coupled M-Dwarf Stellar Activity and Planetary Interior-Atmosphere Evolution Model (v0.1.0)*. GitHub repository: https://github.com

**BibTeX:**
'''bibtex
@software{broach_2027_exoplanet_model.,
author = {Evan A. Broach},
title = {Coupled M-Dwarf Stellar Activity and Planetary Interior--Atmosphere Evolution Model},
year = {2027},
version = {0.1.0},
publisher = {GitHub},
url = {https://github.com}





