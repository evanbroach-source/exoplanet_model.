# --- Houses the stellar evolution and stellar radiation & wind modules 
# (includes core - envelope differential rotation ODEs), torque diagnostics,
# spectral bandsplitting (X-ray, EUV, FUV, Ly-alpha, NUV, Optical/IR) and stochastic flare generation

import mors
import numpy as np
import matplotlib.pyplot as plt
from config.parameters import L_SUN, MYR_TO_SEC, GYR_TO_SEC

def generate_mors_star(mass_msun=0.5, prot_init_days=1.0):
    """
    Runs the Johnstone et al. (2021) Mors evolutionary model for a given stellar mass and initial rotational period.
    """
    star = mors.Star(
        Mstar=mass_msun,
        Prot=prot_init_days
    )
    return star

def extract_si_tracks(star):
    """
    Extracts time and high-energy luminosity tracks from a Mors Star object.
    and converts them into strict SI units (seconds and watts).
    """
    #Time array in Myr -> convert to SI seconds
    age_myr = star.Tracks['Age']
    time_s = age_myr * MYR_TO_SEC

    #Rotational period in days and surface angular velocity in rad/s
    prot_days = star.Tracks['Prot']
    omega_env_rad_s = (2.0 * np.pi) / (prot_days * 86400.0)

    #X-ray, EUV, and Lyman-alpha luminosities (Mors outputs erg/s -> convert to watts)
    erg_s_to_watt = 1e-7
    lx_w = star.Tracks['Lx'] * erg_s_to_watt
    leuv_w = star.Tracks['Leuv'] * erg_s_to_watt
    llya_w = star.Tracks['Lly'] * erg_s_to_watt

    return {
        'age_myr': age_myr,
        'time_s': time_s,
        'prot_days': prot_days,
        'omega_env': omega_env_rad_s,
        'Lx_W': lx_w,
        'Leuv_W': leuv_w,
        'Llya_W': llya_w,
        'Lxuv_W': lx_w + leuv_w
    }
def extract_torque_budget(star):
        """
        Extracts full angular momentum and torque diagnostics from a Mors Star object
        in SI units (N*m, kg*m^2, and kg*m^2/s).
        """
        #Unit conversion factors from cgs to SI
        cgs_to_si_torque = 1e-7
        cgs_to_si_inertia = 1e-7
        cgs_myr_to_si_didt = 1e-7 / MYR_TO_SEC

        #Determine interior convective structure
        mass_msun = float(star.Tracks['Mstar'])
        is_fully_convective = mass_msun <= 0.35

        # External and internal torques [N*m]
        torque_env_wind = star.Tracks['torqueEnvWind'] * cgs_to_si_torque # external wind loss
        torque_env_dl = star.Tracks['torqueEnvDL'] * cgs_to_si_torque # early disk locking torque
        torque_env_ce = star.Tracks['torqueEnvCE'] * cgs_to_si_torque # internal transfer to envelope
        torque_core_ce = star.Tracks['torqueCoreCE'] * cgs_to_si_torque # internal transfer to core

        # Structural evolution torques (due to core growth and radius contraction) [N*m]
        torque_env_struct = (star.Tracks['torqueEnvMom'] + star.Tracks['torqueEnvCG']) * cgs_to_si_torque
        torque_core_struct = (star.Tracks['torqueCoreMom'] + star.Tracks['torqueCoreCG']) * cgs_to_si_torque

        # Net torques applied to envelope and core [N*m]
        torque_env_net = star.Tracks['torqueEnv'] * cgs_to_si_torque
        torque_core_net = star.Tracks['torqueCore'] * cgs_to_si_torque

        #Moments of inertia [kg*m^2] and rates of change [kg*m^2/s]
        i_env = star.Tracks['Ienv'] * cgs_to_si_inertia
        i_core = star.Tracks['Icore'] * cgs_to_si_inertia
        di_env_dt = star.Tracks['dIenvdt'] * cgs_myr_to_si_didt
        di_core_dt = star.Tracks['dIcoredt'] * cgs_myr_to_si_didt

        #Conservation check: Internal  core envelope torques must sum to zero
        internal_balance_err = np.max(np.abs(torque_env_ce + torque_core_ce))

        return {
            "is_fully_convective": is_fully_convective,
            'torque_env_net_Nm': torque_env_net,
            'torque_core_net_Nm': torque_core_net,
            'torque_internal_env_Nm': torque_env_ce,
            'torque_internal_core_Nm': torque_core_ce,
            'torque_external_wind_Nm': torque_env_wind,
            'torque_disk_lock_Nm': torque_env_dl,
            'torque_env_structural_Nm': torque_env_struct,
            'torque_core_structural_Nm': torque_core_struct,
            'I_env_kgm2': i_env,
            'I_core_kgm2': i_core,
            'dI_env_dt_SI': di_env_dt,
            'dI_core_dt_SI': di_core_dt,
            'max_internal_torque_error_Nm': internal_balance_err
        }

if __name__ == "__main__":
   for m in [0.5, 0.15, 0.35, 0.6, 0.1]:
        for p_init in [1.0, 5.0, 15.0]:
            star = generate_mors_star(mass_msun=m, prot_init_days=p_init)
            tr = extract_si_tracks(star)
            tq = extract_torque_budget(star)

            print(f"\n=== Star Mass: {m} M_sun | Init Prot: {p_init} days(Fully Convective: {tq['is_fully_convective']}) ===")
            print(f" Initial Lxuv: {tr['Lxuv_W'][0]:.3e} W")
            print(f"5 Gyr Lxuv: {tr['Lxuv_W'][-1]:.3e} W")
            print(f" Peak Wind Torque: {np.min(tq['torque_external_wind_Nm']):.3e} N*m")
            print(f" Max Internal CE Torque: {np.max(np.abs(tq['torque_internal_env_Nm'])):.3e} N*m")
            print(f" Internal Balance Error: {tq['max_internal_torque_error_Nm']:.3e} N*m")
            print(f" Initial Prot: {tr['prot_days'][0]:.3f} days")
            print(f" Final Prot: {tr['prot_days'][-1]:.3f} days")
      


              