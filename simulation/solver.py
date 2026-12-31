import numpy as np
from scipy.integrate import solve_ivp

from config.parameters import AU, M_EARTH, R_EARTH, MYR_TO_SEC
from models.star import generate_mors_star, extract_si_tracks, compute_spectral_bands
from models.interior import compute_melt_fraction, compute_mantle_cooling_rate
from models.atmosphere import (
    compute_mean_molecular_weight,
    compute_partial_pressures,
    compute_surface_temperature,
    compute_multispecies_exchange,
    compute_planetary_radius,
    compute_escape_rates,
    compute_heating_efficiency
)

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
    n_eval=1500
):
    """
    Couples stellar radiation/wind (star.py), magma ocean thermal/redox evolution
    (interior.py), and dynamic-radius regime-switching escape (atmosphere.py)
    from t_start_myr to t_end_myr in strict SI units.
    """
    # 1. Pre-compute baseline stellar evolution & spectral band tracks
    star = generate_mors_star(mass_msun=star_mass_msun, prot_init_days=star_prot_days)
    tr = extract_si_tracks(star)
    bands = compute_spectral_bands(tr)
    # Approximate stellar wind mass loss rate scaling with Lx [kg/s]
    mdot_wind_arr = 2e9 * (tr['Lx_W'] / 1e20)**0.7

    # 2. Convert planetary parameters to SI
    M_planet = planet_mass_mearth * M_EARTH
    R_core = planet_rcore_rearth * R_EARTH
    M_mantle = 0.70 * M_planet
    a_orb = semi_major_axis_au * AU
    M_ocean = 1.4e21

    # Initial volatile split (mostly dissolved in hot 2200 K magma ocean except H2/He)
    tot_h2 = m_init_h2_mearth * M_EARTH
    tot_h2o = m_init_h2o_oceans * M_ocean
    tot_co2 = m_init_co2_oceans * M_ocean

    y0 = np.array([
        2200.0, # T_mantle [K]
        0.02 * tot_h2, # M_int_H2 [kg]
        0.95 * tot_h2o, # M_int_H2O [kg]
        0.90 * tot_co2, # M_int_CO2 [kg]
        0.98 * tot_h2, # M_atm_H2 [kg]
        0.05 * tot_h2o, # M_atm_H2O [kg]
        0.10 * tot_co2 # M_atm_CO2 [kg]
    ], dtype=float)

    if flare_events is None:
        flare_events = []

    # Pre-extract flare arrays for O(log N) binary search instead of slow Python loops
    if len(flare_events) > 0:
        f_starts = np.array([f[0] for f in flare_events], dtype=float)
        f_ends = np.array([f[1] for f in flare_events], dtype=float)
        f_powers = np.array([f[2] / (f[1] - f[0]) for f in flare_events], dtype=float)
    else:
        f_starts = np.empty(0, dtype=float)

    # Instant binary-search lookup for active flare power at time t [s]
    def get_flare_power(t_sec):
        if len(f_starts) == 0:
            return 0.0
        idx = np.searchsorted(f_starts, t_sec, side="right") - 1
        if idx >= 0 and t_sec <= f_ends[idx]:
            return f_powers[idx]
        return 0.0

    # 3. Coupled ODE Derivative Function (Pure Differential State Vector)
    def coupled_odes(t, y):
        T_mantle, m_int_h2, m_int_h2o, m_int_co2, m_atm_h2, m_atm_h2o, m_atm_co2 = y

        M_int = {'H2_He': max(m_int_h2, 0.0), 'H2O': max(m_int_h2o, 0.0), 'CO2': max(m_int_co2, 0.0)}
        M_atm = {'H2_He': max(m_atm_h2, 0.0), 'H2O': max(m_atm_h2o, 0.0), 'CO2': max(m_atm_co2, 0.0)}

        # Interpolate stellar luminosities at current age t [s]
        lxuv_q = np.interp(t, tr['time_s'], bands['Lxuv_W'])
        lfuv_q = np.interp(t, tr['time_s'], bands['Lfuv_total_W'])
        lbol_q = np.interp(t, tr['time_s'], tr['Lbol_W'])
        mdot_w = np.interp(t, tr['time_s'], mdot_wind_arr)

        # Add active flare power (split 70% XUV, 30% FUV during flare window)
        p_flare = get_flare_power(t)
        F_xuv = (lxuv_q + 0.7 * p_flare) / (4.0 * np.pi * a_orb**2)
        F_fuv = (lfuv_q + 0.3 * p_flare) / (4.0 * np.pi * a_orb**2)
        F_bol = lbol_q / (4.0 * np.pi * a_orb**2)

        # Equilibrium temperature (Bond albedo A = 0.3)
        T_eq = ((1.0 - 0.3) * F_bol / (4.0 * 5.670374419e-8))**0.25

        # Dynamic planetary radius Rp(t)
        R_planet = compute_planetary_radius(M_planet, R_core, M_atm['H2_He'], T_eq)

        # Surface pressure & greenhouse surface temperature
        _, P_partials = compute_partial_pressures(M_atm, M_planet, R_planet)
        T_surf = compute_surface_temperature(T_eq, P_partials)

        # Interior cooling & two way volatile exchange
        dT_dt = compute_mantle_cooling_rate(T_mantle, T_surf, R_planet, M_mantle)
        dM_exch = compute_multispecies_exchange(
            M_int, M_atm, T_mantle, M_planet, R_planet, M_mantle, delta_iw=delta_iw
        )

        # Regime switching atmospheric escape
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

    # 4. Build Integration Segments Around Flare Windows (Prevents Step-Size Skipping)
    t0_s = t_start_myr * MYR_TO_SEC
    tf_s = t_end_myr * MYR_TO_SEC

    breakpoints = [t0_s, tf_s]
    for ts, te, _ in flare_events:
        if t0_s < ts < tf_s:
            breakpoints.append(ts)
        if t0_s < te < tf_s:
            breakpoints.append(te)
    breakpoints = sorted(set(breakpoints))

    all_t = []
    all_y = []
    y_curr = y0.copy()

    for i in range(len(breakpoints) - 1):
        seg_start, seg_end = breakpoints[i], breakpoints[i + 1]
        if seg_end <= seg_start:
            continue

        # Allocate dense points inside short flare windows, uniform spacing otherwise
        n_seg = 10 if (seg_end - seg_start) <= 3600.0 else max(3, int(n_eval * (seg_end - seg_start) / (tf_s - t0_s)))
        t_seg_eval = np.linspace(seg_start, seg_end, n_seg)
        t_seg_eval[0] = seg_start
        t_seg_eval[-1] = seg_end

        sol_seg = solve_ivp(
            coupled_odes,
            (seg_start, seg_end),
            y_curr,
            method="BDF",
            t_eval=t_seg_eval,
            rtol=1e-5,
            atol=1e-7
        )

        y_seg = np.asarray(sol_seg.y)
        t_seg = np.asarray(sol_seg.t)

        # Fallback if a tiny flare segment stepped over t_eval without logging points
        if y_seg.ndim != 2 or y_seg.shape[1] == 0:
            sol_seg = solve_ivp(
                coupled_odes,
                (seg_start, seg_end),
                y_curr,
                method="BDF",
                rtol=1e-5,
                atol=1e-7
            )
            y_seg = np.asarray(sol_seg.y)
            t_seg = np.asarray(sol_seg.t)

        if i == 0:
            all_t.append(t_seg)
            all_y.append(y_seg)
        elif y_seg.shape[1] > 1:
            all_t.append(t_seg[1:])
            all_y.append(y_seg[:, 1:])

        y_curr = y_seg[:, -1]

    t_out = np.concatenate(all_t)
    y_out = np.hstack(all_y)

    # 5. Compute Derived Diagnostic Time Series Post Integration
    n_steps = len(t_out)
    rp_arr = np.zeros(n_steps)
    mu_arr = np.zeros(n_steps)
    eps_arr = np.zeros(n_steps)
    w_prim_arr = np.zeros(n_steps)

    for k in range(n_steps):
        M_atm_k = {'H2_He': y_out[4, k], 'H2O': y_out[5, k], 'CO2': y_out[6, k]}
        lbol_k = np.interp(t_out[k], tr['time_s'], tr['Lbol_W'])
        lxuv_k = np.interp(t_out[k], tr['time_s'], bands['Lxuv_W'])
        T_eq_k = ((1.0 - 0.3) * (lbol_k / (4.0 * np.pi * a_orb**2)) / (4.0 * 5.670374419e-8))**0.25
        rp_arr[k] = compute_planetary_radius(M_planet, R_core, M_atm_k['H2_He'], T_eq_k)
        mu_arr[k] = compute_mean_molecular_weight(M_atm_k) * 1000.0 # [g/mol]
        F_xuv_k = lxuv_k / (4.0 * np.pi * a_orb**2)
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