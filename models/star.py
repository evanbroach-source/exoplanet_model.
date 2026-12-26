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

if __name__ == "__main__":
    #Test run: 0.5 Solar Mass M-dwarf starting as a fast rotator (1 day period)
    star_fast = generate_mors_star(mass_msun=0.5, prot_init_days=1.0)
    print("Available Mors Track Keys:", list(star_fast.Tracks.keys()))

    tracks = extract_si_tracks(star_fast)
    lxuv_2_5gyr = np.interp(2500.0, tracks['age_myr'], tracks['Lxuv_W'])
    print(f"Initial Lxuv: {tracks['Lxuv_W'][0]:.3e} W")
    print(f"2.5 Gyr Lxuv: {lxuv_2_5gyr:.3e} W")
    print(f"5 Gyr Lxuv: {tracks['Lxuv_W'][-1]:.3e} W")