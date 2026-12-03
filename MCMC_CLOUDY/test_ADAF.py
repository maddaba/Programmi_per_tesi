import numpy as np
import matplotlib.pyplot as plt

from config import CFG, c, G, h, kB, Msun
from ADAF import build_adaf_spectrum

# Model suspected of causing the CLOUDY error
mass = 1e10
mdot = 10**(-3.5)

# Calculate ADAF spectrum
nu, lnu, nulnu, info = build_adaf_spectrum(
    mass,
    mdot,
    CFG
)

# Integrated luminosity
L_SED = np.trapz(lnu, nu)

# Luminosity at 5100 Angstrom
nu_5100 = c / (5100 * 1e-8)
L5100 = nu_5100 * np.interp(nu_5100, nu, lnu)

# BLR radius
R_BLR = (
    c * 86400
    * 10**(-21.3 + 0.519*np.log10(L5100))
)

# Schwarzschild radius
R_s = 2 * G * mass * Msun / c**2

# Compton temperature (Thomson approximation)
T_Compton = (
    np.trapz(h * nu * lnu, nu)
    / (4 * kB * L_SED)
)

# Print results
print("\nADAF MODEL")
print("------------------------------")

for key, value in info.items():
    print(f"{key}: {value}")

print("------------------------------")
print(f"L_SED = {L_SED:.6e} erg/s")
print(f"L5100 = {L5100:.6e} erg/s")
print(f"R_BLR = {R_BLR:.6e} cm")
print(f"R_s = {R_s:.6e} cm")
print(f"R_BLR/R_s = {R_BLR/R_s:.6e}")
print(f"T_Compton = {T_Compton:.6e} K")
print(f"nu_min = {nu.min():.6e} Hz")
print(f"nu_max = {nu.max():.6e} Hz")

# Plot SED
plt.figure(figsize=(9, 6))

plt.loglog(nu, nulnu, label="ADAF")

plt.axvline(
    nu_5100,
    color="red",
    linestyle="--",
    label="5100 Angstrom"
)

plt.axvline(
    13.605693 * 1.602176634e-12 / h,
    color="black",
    linestyle=":",
    label="1 Ryd"
)

plt.xlabel(r"$\nu$ [Hz]")
plt.ylabel(r"$\nu L_\nu$ [erg/s]")

plt.title(
    f"ADAF: M={mass:.1e}, mdot={mdot:.3e}"
)

plt.grid(alpha=0.2)
plt.legend()
plt.tight_layout()
plt.show()