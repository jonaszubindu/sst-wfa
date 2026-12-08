# Handover: state, history, open items (2026-10-14)

Read `README.md` first for installation and usage. Facts marked
**(to confirm)** were not visible from the code side and should be checked
with the owner (Jonas Zbinden) or on the machines.

## Scientific context

Chromospheric counterpart of the Fe I 6302 ME inversions in
[sst-milne](https://github.com/jonaszubindu/sst-milne) for the same
SST/CRISP datasets of forming sunspots (AR 13010, 2022-05-16, penumbra
forming 08:30–13:00 UT in the southern sector, Zbinden et al. 2026, A&A
705, A35; plus 2–3 comparison datasets), which in turn complement the HMI
moat-flow study [moat-flow-onset](https://github.com/jonaszubindu/moat-flow-onset)
(`VETTING.md` there). Purpose: B_los (chromosphere and photosphere),
B_hor and azimuth per scan, regularised in space and time, to compare the
chromospheric field (canopy, MMFs, penumbra onset) with the photospheric
ME maps. What to measure has not been decided yet.

## Where things are

| what | where |
|---|---|
| this repo | Mac `~/Desktop/sst-wfa` (local git only, not yet on GitHub) |
| fullReg_wfa (upstream, unmodified) | Mac `~/Documents/GitHub/fullReg_wfa`, built (`WFA_fullReg.cpython-311-darwin.so`, conda env `Milne`); server / cluster: not yet cloned or built |
| Ca II 8542 cubes | **(to confirm)** `nb_8542*_im.fits` next to the 6302 cubes (e.g. sml `/sml/zbindenj/idl/SST_data/4th_batch/2022-05-16/CRISP/`, cluster `20250617/crisp/`); no 8542 cube has been run yet |
| earlier pixel-by-pixel 8542 WFA | `~/Desktop/flare-ribbon-precursor/scripts/crisp8542_wfa.py` (another project; untested; same g_eff and core window) |

## History

1. 2026-10-14: fullReg_wfa built on the Mac (`wfa_build/setup_macos_arm64.py`);
   its example reproduced, 1 vs 8 threads identical.
2. `wfa_invert.py` checked against fullReg's `getBlos`/`getBhorAzi` on
   the example data in SSTRED layout (`tests/test_against_fullreg.py`:
   B_los, B_hor deviations 1e-7, azimuth 1e-5 deg); padding + empty tuning,
   folder input, resume, `--tchunk` windows and quicklooks tested on the
   test cubes.

## Problems already solved (do not re-debug)

- **fullReg_wfa on Apple silicon**: `setup.py` assumes MacPorts and
  `-march=native`; Eigen 3.3.7 needs C++17 under libc++ (`std::result_of`);
  Apple clang 21 emits `__kmpc_dispatch_deinit` for Eigen's dynamic OpenMP
  loop, missing in the env's llvm-openmp 16 → no-op stub in the build copy
  (older compilers emit the same code without it). Unlike pyMilne, Eigen's
  threading must stay on (it is the solver's parallelism).
- **Memory**: fullReg's python wrapper needs the whole series as float64
  5-D array (~23 GB for a 1300² × 20 × 21-tuning cube); `wfa_invert.py`
  builds the per-pixel sums scan by scan instead.
- **Q/U normalisation**: `getBhorAzi` divides by the number of points in
  the window *including* those skipped inside ±vdop; reproduced (otherwise
  4 % differences from upstream).
- SSTRED padding, empty tunings, NaN in FITS headers, ffmpeg on the Mac:
  handled as in sst-milne (see its HANDOVER).
- **Constant-filled padding** (2026-12-08): the 2025-06-17 07:35 8542
  cmapcorr export fills ~15 % of the field (corners of the rotated frame)
  with a constant profile, I > 0 and Q/U/V identical between pixels. It
  passed the NaN/zero test, made up most of the "quiet Sun" and drove the
  Q/U/V noise to the 1e-5 floor (data weights ~10^4 too high,
  regularisation ineffective). `const_fill()` now masks pixels whose
  Q/U/V equal a neighbour's at every tuning (to 1e-6 I; real data never
  closer than 1e-4), header `NFILL`; a noise estimate at the floor prints
  a WARNING; `check_cubes.py` reports it as FILL. No other 2025-06-17/25
  cube (6302 or 8542) has it.

## Open items / decisions for the owner

1. **Run on a real 8542 cube** (AR 13010 first): check tunings/sampling
   in the log, the line centre (`LAMC`), the noise, and choose α from
   overviews (`Blos` vs `Blos_raw`); the defaults are fullReg's example
   values (quiet Sun, ±0.3 Å sampling).
2. **Windows**: core ±0.3 Å for B_los and B_hor follows fullReg's
   example and the earlier flare script; the photospheric wing window
   (0.6–1.8 Å) depends on the actual wing sampling.
3. **Push to GitHub** (`jonaszubindu/sst-wfa`, private?) and clone on
   the sml server / cluster; build fullReg there (Eigen >= 3.4 in the env).
4. Seeing-induced I→V crosstalk and the 6302 vs 8542 co-alignment for
   comparisons with the ME maps.
5. G for Q/U: fullReg uses 1.211 (LS coupling with g_u = 1.33); 1.18 is
   also quoted in the literature (~1 % in B_hor).
