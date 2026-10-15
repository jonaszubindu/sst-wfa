#!/usr/bin/env python
"""Small Ca II 8542 test cube in SSTRED layout from fullReg_wfa's example data
(TEST ONLY).

  python tools/make_test_cube.py out.fits [--fullreg DIR] [--pad] [--empty-tuning N]

fullReg_wfa/example/CaII_8542_QS_{data,wavelength}.fits: CRISP quiet Sun,
6 scans, 500x200 px, 9 tunings -0.3 ... +0.3 A in 75 mA steps, intensity
in units of the quiet Sun (int16-scaled; decoded as in the example's
readData). Written as (nscan, 4, ntune, ny, nx) float32 in absolute-like
units, with WCS-TAB corners at (-519", -227"), 0.058"/px, 30 s cadence.
--pad    NaN corners (as SSTRED pads a rotated field) and a zero strip
--empty-tuning N   tuning N without data in scan 1 (all NaN)
"""
import argparse
import pathlib

import numpy as np
from astropy.io import fits

ap = argparse.ArgumentParser(description=__doc__,
                             formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("out")
ap.add_argument("--fullreg", default=str(pathlib.Path.home() / "Documents/GitHub/fullReg_wfa"))
ap.add_argument("--pad", action="store_true")
ap.add_argument("--empty-tuning", type=int, default=None)
a = ap.parse_args()

ex = pathlib.Path(a.fullreg) / "example"
wav = fits.getdata(ex / "CaII_8542_QS_wavelength.fits").astype(np.float64)
dat = fits.getdata(ex / "CaII_8542_QS_data.fits", ext=1).astype(np.float64)
nw = wav.size
_, ny, nx = dat.shape
ns = dat.shape[0] // (4 * nw)
dat = dat.reshape(ns, 4, nw, ny, nx)
dat[:, 0] /= 15000.0                     # scaling of the example's readData
dat[:, 1:] /= 500000.0
cube = (dat * 3.1e-8).astype(np.float32)  # absolute-like units

if a.pad:
    yy, xx = np.mgrid[:ny, :nx]
    corner = (yy + xx < 60) | ((ny - yy) + (nx - xx) < 80)
    cube[:, :, :, corner] = np.nan
    cube[:, :, :, :, -6:] = 0.0
if a.empty_tuning is not None:
    cube[1, :, a.empty_tuning] = np.nan

wav_nm = (8542.091 + wav) / 10.0
scale, xc, yc = 0.058, -519.0, -227.0
t = 8 * 3600 + 30.0 * np.arange(ns)
coords = np.zeros((ns, nw, 2, 2, 4))
for k in range(ns):
    for w in range(nw):
        for i in range(2):
            for j in range(2):
                coords[k, w, i, j] = [xc + (j - 0.5) * (nx - 1) * scale,
                                      yc + (i - 0.5) * (ny - 1) * scale, wav_nm[w], t[k]]
h = fits.Header()
for k, v in [("CTYPE1", "HPLN-TAB"), ("CTYPE2", "HPLT-TAB"), ("CTYPE3", "WAVE-TAB"),
             ("CTYPE4", "STOKES"), ("CTYPE5", "UTC--TAB"), ("CUNIT3", "nm"), ("CUNIT5", "s"),
             ("PS3_0", "WCS-TAB"), ("PS3_1", "HPLN+HPLT+WAVE+TIME"), ("PV3_3", 3),
             ("BUNIT", "W m^-2 Hz^-1 sr^-1"), ("DATEREF", "2022-05-16T00:00:00.000000"),
             ("INSTRUME", "CRISP"),
             ("COMMENT", "TEST CUBE from fullReg_wfa example/CaII_8542_QS_data.fits")]:
    h[k] = v
col = fits.Column(name="HPLN+HPLT+WAVE+TIME", format=f"{coords.size}D",
                  dim=f"(4,2,2,{nw},{ns})", array=coords[None])
c2 = fits.Column(name="HPLN-INDEX", format="2E", array=np.array([[1, nx]], dtype=np.float32))
c3 = fits.Column(name="HPLT-INDEX", format="2E", array=np.array([[1, ny]], dtype=np.float32))
fits.HDUList([fits.PrimaryHDU(cube, h),
              fits.BinTableHDU.from_columns([col, c2, c3], name="WCS-TAB")]
             ).writeto(a.out, overwrite=True)
print("wrote", a.out, cube.shape, "(nscan, stokes, tune, y, x)")
