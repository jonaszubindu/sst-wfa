#!/usr/bin/env python
"""wfa_invert.py reproduces fullReg_wfa's own getBlos / getBhorAzi.

  python tests/test_against_fullreg.py TEST_CUBE.fits OUT_DIR

TEST_CUBE from tools/make_test_cube.py (without --pad). Runs wfa_invert.py
with --line-centre nominal and --alpha-t 0 (each scan alone: fullReg's
python functions take one noise array for the whole series, while
wfa_invert.py measures the noise per scan) and compares every scan with
getBlos / getBhorAzi on the same normalised data and noise.
"""
import os
import pathlib
import subprocess
import sys

import numpy as np
from astropy.io import fits

here = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(here), os.environ.get("FULLREG_DIR",
                                          str(pathlib.Path.home() / "Documents/GitHub/fullReg_wfa"))]
import wfa_fullReg as TR          # noqa: E402
from sstred import SSTRedCube    # noqa: E402

cube_path, out = sys.argv[1], pathlib.Path(sys.argv[2])
a_s, beta = 50.0, 0.01
subprocess.run([sys.executable, str(here / "wfa_invert.py"), cube_path, "--out", str(out),
                "--line-centre", "nominal", "--alpha-t", "0", "--alpha-s", str(a_s),
                "--beta", str(beta), "--nthreads", "4", "--overwrite"],
               check=True, stdout=subprocess.DEVNULL)
lin = TR.line(8542)
cube = SSTRedCube(cube_path)
wav = cube.wavelengths_A(0) - lin.cw
worst = {}
for k in range(cube.nscan):
    m, h = fits.getdata(out / f"wfa_scan{k:04d}.fits", header=True)
    names = [h[f"PAR{i:02d}"] for i in range(m.shape[0])]
    obs = cube.scan(k)[None].astype(np.float64) / h["ICQS"]
    sig = np.zeros((4, wav.size))
    sig[1], sig[2], sig[3] = h["SIGQ"], h["SIGU"], h["SIGV"]
    blos = TR.getBlos(wav, obs, sig, lin, 0.0, a_s, beta=beta, nthreads=4, verbose=False)[0]
    bhor, azi = TR.getBhorAzi(wav, obs, sig, lin, 0.0, a_s, beta=beta, nthreads=4,
                              verbose=False)
    for name, ref, scl in (("Blos", blos, np.abs(blos).max()),
                           ("Bhor", bhor[0], bhor.max())):
        d = np.abs(m[names.index(name)] - ref).max() / scl
        worst[name] = max(worst.get(name, 0), d)
    w = np.degrees(azi[0]) % 180
    da = np.abs((m[names.index("azi_deg")] - w + 90) % 180 - 90)
    worst["azi [deg] (99th pct)"] = max(worst.get("azi [deg] (99th pct)", 0),
                                        np.percentile(da, 99))
for name, d in worst.items():
    print(f"{name}: max deviation {d:.1e}" + ("" if "azi" in name else " (relative to max)"))
ok = worst["Blos"] < 1e-3 and worst["Bhor"] < 1e-3 and worst["azi [deg] (99th pct)"] < 0.5
print("OK: same as fullReg_wfa" if ok else "MISMATCH")
sys.exit(0 if ok else 1)
