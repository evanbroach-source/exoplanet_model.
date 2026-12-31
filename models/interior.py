import numpy as np
from config.parameters import (
    STEFAN_BOLTZMANN, CP_MANTLE, L_FUSION, T_SOLIDUS, T_LIQUIDUS,
    K_SOL_H2O, K_SOL_CO2, K_SOL_H2
)

def compute_melt_fraction(T_mantle):
    """
    Smoothly computes mantle melt fraction phi in [0, 1] using a tanh curve
    centered on the solidus-liquidus midpoint so solve_ivp sees smooth derivatives.
    """
    t_mid = 0.5 * (T_SOLIDUS + T_LIQUIDUS)
    width = 0.25 * (T_LIQUIDUS - T_SOLIDUS)
    return 0.5 * (1.0 + np.tanh((T_mantle - t_mid) / width))

def compute_dphi_dT(T_mantle):
    """Analytical derivative d(phi)/dT for smooth latent heat capacity."""
    t_mid = 0.5 * (T_SOLIDUS + T_LIQUIDUS)
    width = 0.25 * (T_LIQUIDUS - T_SOLIDUS)
    sech2 = 1.0 / np.cosh((T_mantle - t_mid) / width)**2
    return 0.5 * sech2 / width

def compute_mantle_cooling_rate(T_mantle, T_surf, R_planet, M_mantle, emissivity=0.05):
    """Computes dT_mantle/dt [K/s] including smooth latent heat of crystallization."""
    surface_area = 4.0 * np.pi * R_planet**2
    q_rad = emissivity * STEFAN_BOLTZMANN * (T_mantle**4 - T_surf**4)
    luminosity_int = surface_area * q_rad

    c_eff = CP_MANTLE + L_FUSION * compute_dphi_dT(T_mantle)
    return -luminosity_int / (M_mantle * c_eff)

def compute_equilibrium_atm_species(M_vol_totals, P_partials, M_melt, delta_iw=0.0):
    """
    Computes equilibrium atmospheric masses [kg] for H2/He, H2O, and CO2
    given partial pressures [Pa], molten mantle mass [kg], and mantle redox
    state delta_iw (log10 fO2 relative to the Iron-Wustite buffer).
    """
    if M_melt <= 1e-6:
        return dict(M_vol_totals)

    # Oxidized mantles (delta_iw > 0) degas CO2 efficiently; reduced mantles retain carbon
    redox_co2_factor = 0.5 * (1.0 + np.tanh(delta_iw / 1.5))
    effective_k_co2 = K_SOL_CO2 * (1.0 - 0.85 * redox_co2_factor)

    # Equilibrium dissolved mass fractions in silicate melt
    x_h2 = K_SOL_H2 * max(P_partials['H2_He'], 0.0)
    x_h2o = K_SOL_H2O * (np.sqrt(max(P_partials['H2O'], 0.0) + 1.0) - 1.0)
    x_co2 = effective_k_co2 * max(P_partials['CO2'], 0.0)

    M_atm_eq = {}
    for sp, x_diss in [('H2_He', x_h2), ('H2O', x_h2o), ('CO2', x_co2)]:
        m_diss_eq = min(x_diss * M_melt, M_vol_totals[sp])
        M_atm_eq[sp] = M_vol_totals[sp] - m_diss_eq

    return M_atm_eq