import numpy as np
from scipy.integrate import solve_ivp

from config.parameters import AU, M_EARTH, R_EARTH, MYR_TO_SEC
from models.star import generate_mors_star, extract_si_tracks, compute_spectral_bands
from models.interior import compute_mantle_cooling_rate
from models.atmosphere import (
    compute_mean_molecular_weight,
    compute_partial_pressures,
    compute_surface_temperature,
    compute_multispecies_exchange,
    compute_planetary_radius,
    compute_escape_rates,
    compute_heating_efficiency
)

_STAR_CACHE = {}

def run_coupled_simulation(
    star_mass_msun=0.5,
    star_prot_days=1.0,
    planet_mass_mearth=3.0,
    planet_rcore_rearth=1.35,
    semi_major_axis_au=0.05,
    delta_iw=1.0,
    m_init_h2_mearth=0.005,
    m_init_h2o_oceans=5.0,
    m_init_co2_oceans=2.0,
    t_start_myr=1.0,
    t_end_myr=5000.0,
    flare_events=None,
    n_eval=500
):
    """
    Fast single-call coupled ODE solver integrating stellar XUV/flares,
    magma ocean cooling/redox partitioning, and regime-switching escape.
    """
    # 1. Reuse cached stellar tracks (rounded to 0.5 d) for fast Monte Carlo sweeps
    cache_key = (round(float(star_mass_msun), 3), round(float(star_prot_days) * 2.0) / 2.0)
    if cache_key not in _STAR_CACHE:
        star = generate_mors_star(mass_msun=cache_key[0], prot_init_days=cache_key[1])
        tr = extract_si_tracks(star)
        bands = compute_spectral_bands(tr)
        mdot_w_arr = 2e9 * (tr['Lx_W'] / 1e20)**0.7
        _STAR_CACHE[cache_key] = (
            tr['time_s'], bands['Lxuv_W'], bands['Lfuv_total_W'], tr['Lbol_W'], mdot_w_arr, tr
        )
    t_star, lxuv_arr, lfuv_arr, lbol_arr, mdot_w_arr, tr = _STAR_CACHE[cache_key]

    # 2. Planetary constants in strict SI units
    M_planet = planet_mass_mearth * M_EARTH
    R_core = planet_rcore_rearth * R_EARTH
    M_mantle = 0.70 * M_planet
    a_orb = semi_major_axis_au * AU
    inv_4pi_a2 = 1.0 / (4.0 * np.pi * a_orb**2)
    M_ocean = 1.4e21

    tot_h2 = m_init_h2_mearth * M_EARTH
    tot_h2o = m_init_h2o_oceans * M_ocean
    tot_co2 = m_init_co2_oceans * M_ocean

    y0 = np.array([
        2200.0,
        0.02 * tot_h2,
        0.95 * tot_h2o,
        0.90 * tot_co2,
        0.98 * tot_h2,
        0.05 * tot_h2o,
        0.10 * tot_co2
    ], dtype=float)

    if flare_events is None:
        flare_events = []

    if len(flare_events) > 0:
        f_starts = np.array([f[0] for f in flare_events], dtype=float)
        f_ends = np.array([f[1] for f in flare_events], dtype=float)
        f_powers = np.array([f[2] / (f[1] - f[0]) for f in flare_events], dtype=float)
    else:
        f_starts = np.empty(0, dtype=float)

    def get_flare_power(t_sec):
        if len(f_starts) == 0:
            return 0.0
        idx = np.searchsorted(f_starts, t_sec, side="right") - 1
        if idx >= 0 and t_sec <= f_ends[idx]:
            return f_powers[idx]
        return 0.0

    # 3. Single-lookup ODE derivative function
    def coupled_odes(t, y):
        T_mantle, m_int_h2, m_int_h2o, m_int_co2, m_atm_h2, m_atm_h2o, m_atm_co2 = y

        M_int = {'H2_He': max(m_int_h2, 0.0), 'H2O': max(m_int_h2o, 0.0), 'CO2': max(m_int_co2, 0.0)}
        M_atm = {'H2_He': max(m_atm_h2, 0.0), 'H2O': max(m_atm_h2o, 0.0), 'CO2': max(m_atm_co2, 0.0)}

        idx = int(np.searchsorted(t_star, t)) -1
        if idx < 0:
            idx = 0
        elif idx > len(t_star) - 2:
            idx = len(t_star) - 2
        dt_star = t_star[idx + 1] - t_star[idx]
        frac = (t - t_star[idx]) / dt_star if dt_star > 0.0 else 0.0
        if frac < 0.0:
            frac = 0.0
        elif frac > 0.0:
            frac = 1.0
        

        lxuv_q = lxuv_arr[idx] + frac * (lxuv_arr[idx + 1] - lxuv_arr[idx])
        lfuv_q = lfuv_arr[idx] + frac * (lfuv_arr[idx + 1] - lfuv_arr[idx])
        lbol_q = lbol_arr[idx] + frac * (lbol_arr[idx + 1] - lbol_arr[idx])
        mdot_w = mdot_w_arr[idx] + frac * (mdot_w_arr[idx + 1] - mdot_w_arr[idx])

        p_flare = get_flare_power(t)
        F_xuv = (lxuv_q + 0.7 * p_flare) * inv_4pi_a2
        F_fuv = (lfuv_q + 0.3 * p_flare) * inv_4pi_a2
        F_bol = lbol_q * inv_4pi_a2

        T_eq = ((1.0 - 0.3) * F_bol / (4.0 * 5.670374419e-8))**0.25
        R_planet = compute_planetary_radius(M_planet, R_core, M_atm['H2_He'], T_eq)

        _, P_partials = compute_partial_pressures(M_atm, M_planet, R_planet)
        T_surf = compute_surface_temperature(T_eq, P_partials)

        dT_dt = compute_mantle_cooling_rate(T_mantle, T_surf, R_planet, M_mantle)
        dM_exch = compute_multispecies_exchange(
            M_int, M_atm, T_mantle, M_planet, R_planet, M_mantle, delta_iw=delta_iw
        )

        losses, _ = compute_escape_rates(
            M_atm, M_planet, R_planet, R_core, T_eq, T_surf,
            F_xuv, F_fuv, mdot_w, 400e3, a_orb
        )

        return [
            dT_dt,
            -dM_exch['H2_He'],
            -dM_exch['H2O'],
            -dM_exch['CO2'],
            dM_exch['H2_He'] - losses['H2_He'],
            dM_exch['H2O'] - losses['H2O'],
            dM_exch['CO2'] - losses['CO2']
        ]

    # 4. Single-Call Integration with Flare Timestamps Embedded in t_eval
    t0_s = t_start_myr * MYR_TO_SEC
    tf_s = t_end_myr * MYR_TO_SEC

    base_grid = np.geomspace(t0_s, tf_s, n_eval)
    if len(flare_events) > 0:
        flare_midpoints = np.array([0.5 * (ts + te) for ts, te, _ in flare_events if t0_s < ts < tf_s])
        t_eval = np.unique(np.concatenate([base_grid, flare_midpoints]))
    else:
        t_eval = base_grid
    t_eval[0] = t0_s
    t_eval[-1] = tf_s
    # Physically scaled absolute tolerances: [T_mantle (K), 6x volatile masses (kg)]
    atol_vec = np.array([1e-3, 1e12, 1e12, 1e12, 1e12, 1e12, 1e12], dtype=float)
    sol = solve_ivp(
        coupled_odes,
        (t0_s, tf_s),
        y0,
        method="LSODA",
        t_eval=t_eval,
        rtol=1e-5,
        atol=atol_vec
    )

    t_out = sol.t
    y_out = sol.y

    # 5. Post-Integration Derived Diagnostics
    n_steps = len(t_out)
    rp_arr = np.zeros(n_steps)
    mu_arr = np.zeros(n_steps)
    eps_arr = np.zeros(n_steps)
    w_prim_arr = np.zeros(n_steps)

    lbol_eval = np.interp(t_out, t_star, lbol_arr)
    lxuv_eval = np.interp(t_out, t_star, lxuv_arr)

    for k in range(n_steps):
        M_atm_k = {'H2_He': y_out[4, k], 'H2O': y_out[5, k], 'CO2': y_out[6, k]}
        T_eq_k = ((1.0 - 0.3) * (lbol_eval[k] * inv_4pi_a2) / (4.0 * 5.670374419e-8))**0.25
        rp_arr[k] = compute_planetary_radius(M_planet, R_core, M_atm_k['H2_He'], T_eq_k)
        mu_arr[k] = compute_mean_molecular_weight(M_atm_k) * 1000.0
        F_xuv_k = lxuv_eval[k] * inv_4pi_a2
        eps_arr[k] = compute_heating_efficiency(M_planet, rp_arr[k], F_xuv_k)
        tot_m = sum(max(v, 0.0) for v in M_atm_k.values())
        x_h_k = max(M_atm_k['H2_He'], 0.0) / tot_m if tot_m > 0 else 0.0
        w_prim_arr[k] = 0.5 * (1.0 + np.tanh((x_h_k - 0.05) / 0.02))

    return {
        'age_myr': t_out / MYR_TO_SEC,
        'time_s': t_out,
        'T_mantle': y_out[0],
        'M_int_H2': y_out[1],
        'M_int_H2O': y_out[2],
        'M_int_CO2': y_out[3],
        'M_atm_H2': y_out[4],
        'M_atm_H2O': y_out[5],
        'M_atm_CO2': y_out[6],
        'Rp_rearth': rp_arr / R_EARTH,
        'mu_g_mol': mu_arr,
        'epsilon': eps_arr,
        'w_primary': w_prim_arr,
        'star_tracks': tr
    }
