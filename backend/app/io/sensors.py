"""Band tables for multispectral sensors (centre wavelength and FWHM in micrometres).

Values are nominal band centres / bandwidths published by the providers:
- Sentinel-2A MSI spectral response (ESA, S2-SRF document, nominal values)
- Landsat 8/9 OLI (USGS)
- ASTER VNIR+SWIR (JPL / METI)
"""
from __future__ import annotations

SENTINEL2 = {
    # name: (centre_um, fwhm_um, native_res_m)
    "B01": (0.443, 0.021, 60), "B02": (0.490, 0.066, 10), "B03": (0.560, 0.036, 10),
    "B04": (0.665, 0.031, 10), "B05": (0.705, 0.015, 20), "B06": (0.740, 0.015, 20),
    "B07": (0.783, 0.020, 20), "B08": (0.842, 0.106, 10), "B8A": (0.865, 0.021, 20),
    "B09": (0.945, 0.020, 60), "B11": (1.610, 0.091, 20), "B12": (2.190, 0.175, 20),
}
# B10 (cirrus, 1.375 um) is not delivered in L2A products.

LANDSAT_OLI = {
    "B1": (0.443, 0.016), "B2": (0.482, 0.060), "B3": (0.561, 0.057), "B4": (0.655, 0.037),
    "B5": (0.865, 0.028), "B6": (1.609, 0.085), "B7": (2.201, 0.187),
}

ASTER = {
    "B1": (0.556, 0.07), "B2": (0.661, 0.06), "B3N": (0.807, 0.10),
    "B4": (1.656, 0.10), "B5": (2.167, 0.04), "B6": (2.209, 0.04),
    "B7": (2.262, 0.05), "B8": (2.336, 0.07), "B9": (2.400, 0.07),
}
# ASTER SWIR detector failed in April 2008; SWIR data after 2008-04-01 are unusable.
ASTER_SWIR_FAILURE = "2008-04-01"

MULTISPECTRAL_TABLES = {"sentinel-2": SENTINEL2, "landsat-8/9": LANDSAT_OLI, "aster": ASTER}

HYPERSPECTRAL_SENSORS = {"emit", "prisma", "enmap", "hyperion", "aviris", "generic-hyperspectral"}

# A scene with fewer valid bands than this is never unmixed into a full mineral library.
MIN_BANDS_FOR_UNMIXING = 30
