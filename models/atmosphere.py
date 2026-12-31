import numpy as np
from config.parameters import G, MU_H2_HE, MU_H2O, MU_CO2
from models.interior import compute_melt_fraction, compute_equilibrium_atm_species

SPECIES_MU = {'H2_He': MU_H2_HE, 'H2O': MU_H2O, 'CO2': MU_CO2}

def compute_mean_molecular_weight(M_atm_dict):
    """Computes atmospheric mean molecular weight [kg/mol] from species masses."""
    total_moles = sum(max(M_atm_dict[sp], 0.0) / SPECIES_MU[sp] for sp in SPECIES_MU)
    total_mass = sum(max(M_atm_dict[sp], 0.0) for sp in SPECIES_MU)
    if total_moles <= 0.0 or total_mass <= 0.0:
        return MU_CO2
    return total_mass / total_moles

def compute_partial_pressures(M_atm_dict, M_planet, R_planet):
    """Computes total and species partial surface pressures [Pa]."""
    g = (G * M_planet) / (R_planet**2)
    area = 4.0 * np.pi * R_planet**2

    total_moles = sum(max(M_atm_dict[sp], 0.0) / SPECIES_MU[sp] for sp in SPECIES_MU)
    M_total = sum(max(M_atm_dict[sp], 0.0) for sp in SPECIES_MU)
    P_total = (M_total * g) / area

    P_partials = {}
    for sp in SPECIES_MU:
        if total_moles > 0.0:
            mole_frac = (max(M_atm_dict[sp], 0.0) / SPECIES_MU[sp]) / total_moles
            P_partials[sp] = mole_frac * P_total
        else:
            P_partials[sp] = 0.0

    return P_total, P_partials

def compute_surface_temperature(T_eq, P_partials, P_ref=1e5):
    """Grey-gas greenhouse parameterization weighted by H2O, CO2, and H2/He. (Softened at P -> 0 for BDF stability)"""
    tau_ir = (
        1.2 * ((max(P_partials['H2O'], 0.0) + 1.0) / P_ref)**0.5
        + 0.8 * ((max(P_partials['CO2'], 0.0) + 1.0) / P_ref)**0.5
        + 0.3 * ((max(P_partials['H2_He'], 0.0) + 1.0) / P_ref)**0.5
    )
    return T_eq * (1.0 + 0.75 * tau_ir)**0.25

def compute_multispecies_exchange(
    M_int_dict, M_atm_dict, T_mantle, M_planet, R_planet, M_mantle,
    delta_iw=0.0, tau_degas=3.15576e13
):
    """
    Computes two-way exchange rates dM_atm/dt [kg/s] for H2/He, H2O, and CO2.
    Guarantees exact conservation: dM_int[sp]/dt = -dM_atm[sp]/dt.
    """
    M_vol_totals = {sp: M_int_dict[sp] + M_atm_dict[sp] for sp in SPECIES_MU}
    phi = compute_melt_fraction(T_mantle)
    M_melt = phi * M_mantle

    _, P_partials = compute_partial_pressures(M_atm_dict, M_planet, R_planet)
    M_atm_eq = compute_equilibrium_atm_species(M_vol_totals, P_partials, M_melt, delta_iw=delta_iw)

    dM_atm_dt = {sp: (M_atm_eq[sp] - M_atm_dict[sp]) / tau_degas for sp in SPECIES_MU}
    return dM_atm_dt

# Adds escape physics
import astropy.constants as const
K_B = const.k_B.value # Boltzmann constant [J/K]
N_A = const.N_A.value # Avogadro constant [mol^-1]

def compute_planetary_radius(M_planet, R_core, M_h2_he, T_eq):
    """
    Computes dynamic planetary radius Rp(t) [m] using a smooth Lopez & Fortney
    envelope mass-radius scaling. Softened near zero to prevent infinite Jacobian slopes.
    """
    f_env = max(M_h2_he, 0.0) / M_planet
    # Add 1e-8 softening floor so d(Rp)/d(f_env) stays finite as f_env -> 0
    f_soft = np.sqrt(f_env**2 + 1e-16) - 1e-8
    delta_r_env = (
        2.06 * const.R_earth.value
        * ((M_planet / const.M_earth.value)**(-0.21))
        * (((f_soft + 1e-7) / 0.05)**0.59 - (1e-7 / 0.05)**0.59)
        * ((T_eq / 500.0)**0.044)
    )
    return R_core + max(delta_r_env, 0.0)

def compute_heating_efficiency(M_planet, R_planet, F_xuv):
    """
    Analytical variable heating efficiency epsilon(Mp, Rp, F_XUV) inspired by Owen & Jackson / Kubyshinka et al. Scales down at high gravitational potential
    and low XUV irradiation (radiative cooling limit)
    """
    phi_grav = (G * M_planet) / R_planet
    phi_earth = (G * const.M_earth.value) / const.R_earth.value
    # Base efficiency drops with deeper potential well, capped cleanly in (0.01, 0.30)
    eps_pot = 0.15 * (phi_earth / phi_grav)**0.6
    # Radiative cooling attenuation at very low F_xuv (< 0.1 W/m^2)
    flux_factor = 0.5 * (1.0 + np.tanh(np.log10(max(F_xuv, 1e-8) / 0.05)))
    return float(np.clip(eps_pot * (0.2 + 0.8 * flux_factor), 0.005, 0.30))

def compute_escape_rates(
        M_atm_dict, M_planet, R_planet, R_core, T_eq, T_surf, 
        F_xuv, F_fuv, M_dot_wind, v_wind, a_orb
):
    """
    Computes species specific atmospheric escape rates [kg/s] using a smooth
    logistic switch between primary (H/He dominated) and secondary (high mu) stages
    """
    M_total = sum(max(M_atm_dict[sp], 0.0) for sp in SPECIES_MU)
    if M_total <= 1e3:
        return {'H2_He': 0.0, 'H2O': 0.0, 'CO2': 0.0}, {'epsilon': 0.0, 'w_primary': 0.0}
    
    # Hydrogen mass fraction X_H and smooth logistic regime weight (transition near X_H = 0.05)
    x_h = max(M_atm_dict['H2_He'], 0.0) / M_total
    w_primary = 0.5 * (1.0 + np.tanh((x_h - 0.05) / 0.02))
    w_secondary = 1.0 - w_primary

    # --- 1. Primary regime: Hydrodynamic XUV + core powered H/He loss ---
    eps = compute_heating_efficiency(M_planet, R_planet, F_xuv)
    # Energy limited hydrodynamic escape [kg/s] (absorption radius ~ 1.15 Ep)
    r_xuv = 1.15 * R_planet
    mdot_xuv_hydro = (eps * np.pi * F_xuv * r_xuv**2) / ((G * M_planet) / R_planet)

    #Core powered mass loss approximation driven by interior/bolometric thermal energy
    v_esc = np.sqrt(2.0 * G * M_planet / R_planet)
    cs_sound = np.sqrt(K_B * max(T_surf, T_eq) / (MU_H2_HE / N_A))
    mdot_core_powered = 1e6 * (cs_sound / v_esc)**2 * np.exp(-0.5 * (v_esc / cs_sound)**2)

    loss_h2_primary = w_primary * (mdot_xuv_hydro + mdot_core_powered)

    # --- 2. Secondary regime: diffusion limited, Jeans & Stellar wind ion pickup ---
    # Jeans escape of residual light H2/He
    lambda_jeans = (G * M_planet * (MU_H2_HE / N_A)) / (R_planet * K_B * max(T_eq * 1.5, 250.0))
    mdot_jeans_h2 = 1e4 * (1.0 + lambda_jeans) * np.exp(-min(lambda_jeans, 100.0))

    #Diffusion limited H escape from FUV photolysis of H2O
    x_h2o = max(M_atm_dict['H2O'], 0.0) / M_total
    mdot_diff_h2o = 4e2 * x_h2o * (F_fuv / 0.01)

    # Non-thermal stellar wind ion pickup (unmagnetized rocky super-Earth cross section)
    geom_factor = 0.25 * (R_planet / a_orb)**2
    mdot_wind_pickup = 2.5 * M_dot_wind * geom_factor

    x_co2 = max(M_atm_dict['CO2'], 0.0) / M_total
    loss_h2_sec = w_secondary * mdot_jeans_h2
    loss_h2o_sec = w_secondary * (mdot_diff_h2o + mdot_wind_pickup * x_h2o)
    loss_co2_sec = w_secondary * (mdot_wind_pickup * x_co2)

    # Smooth taper near zero species inventory so masses never go negative
    taper = {sp: 1.0 - np.exp(-max(M_atm_dict[sp], 0.0) / 1e12) for sp in SPECIES_MU}

    losses = {
        'H2_He': taper['H2_He'] * (loss_h2_primary + loss_h2_sec),
        'H2O': taper['H2O'] * loss_h2o_sec,
        'CO2': taper['CO2'] * loss_co2_sec
    }
    diagnostics = {'epsilon': eps, 'w_primary': w_primary}
    return losses, diagnostics

