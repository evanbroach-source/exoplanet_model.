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

# --- Planetary & Interior Thermal Constants (Strict SI Units) ---
STEFAN_BOLTZMANN = const.sigma_sb.value # [W m^-2 K^-4]
CP_MANTLE = 1200.0 # Specific heat capacity of silicates mantle [J kg^-1 K^-1]
L_FUSION = 4.0e5 # Latent heat of fusion for silicates [J kg^-2]
T_SOLIDUS = 1400.0 # Mantle solidus temperature [k]
T_LIQUIDUS = 1800.0 # Mantle liquidus temperature [k]

# --- Multi-Species Molar Masses [kg mol^-1] ---
MU_H2_HE = 0.00234 # Primordial solar H2/He mixture (~2.34 g/mol)
MU_H2O = 0.018015 # Water vapor (~18.015 g/mol)
MU_CO2 = 0.04401 # Carbon dioxide (~44.01 g/mol)

# --- Volatile Solubility & Redox Partitioning Constants (Strict SI Units) ---
K_SOL_H2O = 2.0e-6 #H2O melt solubility scaling [Pa^-0.5]
K_SOL_CO2 = 4.4e-12 #CO2 carbonate/melt solubility scaling [Pa^-1]
K_SOL_H2 = 1.0e-13 # Very low H2 magma solubility [Pa^-1]

# --- Spectral Band Scaling Fractions (Relative to Lbol / L_FUV for M-Dwarfs) ---
FUV_TO_LYA_RATIO = 0.35 # Non Ly-alpha FUV continuum relative to Ly-alpha
NUV_TO_LBOL_RATIO = 1.5e-4 # Quiescent M-Dwarf NUV fraction of Lbol