import astropy.constants as const
import astropy.units as u

# --- Fundamental Physical Constants (Strict SI Units, other units will be converted back at the end) ---
G = const.G.value  # Gravitational constant [m^3 kg^-1 s^-2]
M_SUN = const.M_sun.value  # Solar mass [kg]
R_SUN = const.R_sun.value  # Solar radius [m]
L_SUN = const.L_sun.value  # Solar luminosity [W]
M_EARTH = const.M_earth.value  # Earth mass [kg]
R_EARTH = const.R_earth.value  # Earth radius [m]
AU = const.au.value  # Astronomical unit [m]

# --- Time Conversions (SI Seconds) ---
DAY_TO_SEC = 86400.0  # Days to seconds
Year_TO_SEC = (1.0 * u.yr).to(u.s).value  # Years to seconds
MYR_TO_SEC = 1e6 * Year_TO_SEC  # Million years to seconds
GYR_TO_SEC = 1e9 * Year_TO_SEC  # Billion years to seconds

# Quick sanity check when running this file directly
if __name__ == "__main__":
    print (f"Solar Mass: {M_SUN:.4e} kg")
    print (f"1 Gyr in seconds: {GYR_TO_SEC:.4e} s")