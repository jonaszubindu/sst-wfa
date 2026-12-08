# SST/CRISP Ca II 8542: regularised weak-field approximation

Weak-field-approximation (WFA) magnetic fields from SSTRED Ca II 8542
narrowband cubes, regularised in space **and time**, with overview plots
and movies. The chromospheric counterpart of
[sst-milne](https://github.com/jonaszubindu/sst-milne) (ME inversions of
the Fe I 6302 cubes of the same datasets); same layout, options, output
conventions and Slurm workflow.

Built on [fullReg_wfa](https://github.com/jaimedelacruz/fullReg_wfa)
(J. de la Cruz Rodríguez & J. Leenaarts, ISP-SU; method: Morosin et al.
2020, A&A 642, A210, extended to time; cite de la Cruz Rodríguez &
Leenaarts, in prep., as its README asks). Its C++ backend
(derivatives, sparse BiCGSTAB solve, OpenMP) does the numerics; its python
functions `getBlos` / `getBhorAzi` need the whole series in memory as one
float64 `(nt, ny, nx, 4, nw)` array, so `wfa_invert.py` builds the same
per-pixel sums scan by scan from the memory-mapped cube — same expressions,
constants and weight scaling — and calls the same solver
(`tests/test_against_fullreg.py`: identical to 1e-7).

Agents and new maintainers: read `HANDOVER.md` (state, solved problems,
open decisions) and `CLAUDE.md` (working conventions).

## fullReg_wfa

Not part of this repository: clone
https://github.com/jaimedelacruz/fullReg_wfa (here
`~/Documents/GitHub/fullReg_wfa`; elsewhere set `FULLREG_DIR`). Pure
numpy otherwise; runs in the same env as sst-milne.

Apple-silicon Mac (its `setup.py` assumes MacPorts and `-march=native`):

```bash
conda activate Milne          # numpy, cython, eigen3, astropy, matplotlib
python wfa_build/setup_macos_arm64.py ~/Documents/GitHub/fullReg_wfa
```

It leaves `WFA_fullReg.cpython-311-darwin.so` next to `wfa_fullReg.py`;
the deviations from `setup.py` are documented in the file (C++17 for
Eigen 3.3.7, Apple clang OpenMP, and a no-op `__kmpc_dispatch_deinit`
for the env's older OpenMP runtime so Eigen's threaded solver works).

Linux (server / cluster; GCC >= 10, Eigen >= 3.4 in the env:
`conda install -c conda-forge 'eigen>=3.4'`):

```bash
git clone https://github.com/jaimedelacruz/fullReg_wfa.git
sst-wfa/wfa_build/build_linux.sh fullReg_wfa     # on the node type you run on
sbatch sst-wfa/slurm/build_fullreg.sbatch        # ... or as a job on a compute node
```

`build_linux.sh` checks GCC and Eigen, builds with fullReg's own
`setup.py` and runs a smoke test (a solve with 1 and N threads).

## Run

```bash
conda activate Milne
python wfa_invert.py nb_8542_2022-05-16T..._im.fits --out wfa_AR13010
python wfa_quicklook.py wfa_AR13010 --movie            # + --scan N, --all-overviews
python wfa_invert.py /path/to/SST_data/ --out wfa_all  # every nb_8542*_im.fits, one sub-folder per cube
```

What it does per scan: read (memory-mapped) → leave out tunings without
data in most of the field, mark padding (NaN/zero, or constant-filled:
Q/U/V identical to a neighbour, header `NFILL`) invalid → normalise to
the quiet-Sun intensity at the far-wing tuning → noise in Q, U, V from the
quiet Sun there → line centre from the quiet-Sun mean profile → per-pixel
WFA sums (fullReg's formulas) in three windows:

| quantity | Stokes | window (default) | formation |
|---|---|---|---|
| `Blos` | V | \|Δλ\| ≤ 0.35 Å (`--core`) | chromosphere |
| `Blos_wing` | V | 0.55 ≤ \|Δλ\| ≤ 1.8 Å (`--wing`, `--wing-max`) | photosphere (only if ≥ 2 tunings there) |
| `Bhor`, azimuth | Q, U | 0.06 ≤ \|Δλ\| ≤ 0.35 Å (`--vdop`, `--qu-range`) | chromosphere |

Window edges lie between sample points of the 2025 CRISP 8542 programme
(±0, 100, …, 400, 600, 800, 1200 mÅ from the line centre), so the per-scan
line-centre fit does not move points in and out of a window.

Then the regularised solves for the scans together (B_los, B_los wing,
B_hor² cos 2φ, B_hor² sin 2φ). Padding pixels carry no data weight and
come out NaN.

Regularisation, as in fullReg_wfa (defaults = its example):
`--alpha-s 50` (spatial), `--alpha-t 50` (between consecutive scans;
`0` = scans independent), `--beta 0.01` (low norm), `--bnorm 300` G.
Weights are scaled as in `getBlos`/`getBhorAzi`, with `nt` = number of
scans of the whole run. Larger α → smoother; compare `Blos` with
`Blos_raw` in the overview to tune it.

Other options: `--scans 0-99`, `--crop x0 x1 y0 y1`, `--bin 2`,
`--nthreads 8`, `--line-centre nominal` (window origin 8542.091 Å
instead of the quiet-Sun minimum), `--tchunk N --toverlap M` (solve
windows of N scans overlapping by M, for memory), `--overwrite`. Finished
windows are skipped, so an interrupted run resumes.

Output `wfa_scanNNNN.fits`: 15 planes — Blos, Blos_wing, Bhor [G],
azi_deg, inc_deg [deg], BQ2, BU2 [G²] (B_hor² cos/sin 2φ, the regularised
unknowns), Blos_raw, Blos_wing_raw, Bhor_raw (unregularised, per pixel),
chi2_V (V fit, per point), I_core, I_wing (normalised), Vmax, Lmax (in
I_QS) (names in `PAR00`…). Header: `DATE-OBS`, `SCAN`, `MU`,
`XCEN`/`YCEN`, `PIXSCALE`, `BIN`, `CROP`, `ICQS`, `WINGWAV`, `NTUNE`,
`NVALID`, `NFILL`, `LAMC` (line centre), `GEFF` (1.1025), `GBAR` (1.211), `CORE`,
`WING`, `QURANGE`, `NCORE`/`NWING`/`NQU`, `SIGQ/U/V`, `ALPHAS`, `ALPHAT`,
`BETA`, `BNORM`, `NTREF`, `TSCANS` (scans solved together).

Memory and speed: the solve needs ~280 bytes per pixel and scan of a
window (printed at the start; measured ~220): a 1300×1300 cube with 20
scans ~10 GB, a 2900×2900 cube with 50 scans ~120 GB → `--tchunk` (or
`--bin 2`) on smaller machines. 6 M unknowns solve in ~7 s on 8 M-series
threads; fullReg solves to machine precision.

## Data validity check

Before inverting, check the cubes (works for Fe I 6302 and Ca II 8542
alike; identical script in sst-milne and sst-wfa):

```bash
python tools/check_cubes.py /path/to/SST_data/ --plot validity --csv validity
```

Per cube it reports maps that are entirely NaN or zero (per Stokes,
tuning and scan), Q/U/V zero-filled where I has data (the inversions would
silently fit Q = 0 there), padding filled with a constant profile
(I > 0, Q/U/V identical between pixels), infinite values, partial maps, scans the
inversions would skip and tunings they would leave out, intensity jumps
between scans, noisy scans, and time/wavelength inconsistencies; ERROR /
WARN / INFO lines, a summary table and exit code 1 on any ERROR.
`--stride 4` (default) samples every 4th row and column: whole-map
problems are always found, isolated bad pixels need `--stride 1` (reads
the whole cube). `--quiet` drops the INFO lines; `--pattern
'nb_8542*_im.fits'` restricts a folder to one line.

## On a Slurm cluster

One cube per array task on a whole node (the solver threads with OpenMP
inside one process):

```bash
sbatch sst-wfa/slurm/build_fullreg.sbatch             # once
find /path/to/SST_data -name 'nb_8542*_im.fits' | sort > cubes8542.txt
sbatch --array=0-$(( $(wc -l < cubes8542.txt) - 1 )) \
    sst-wfa/slurm/wfa_invert_array.sbatch cubes8542.txt /path/to/wfa_out
python sst-wfa/tools/wfa_status.py cubes8542.txt /path/to/wfa_out
sbatch sst-wfa/slurm/wfa_quicklook.sbatch /path/to/wfa_out
sst-wfa/tools/pull_quicklooks.sh ~/Desktop/wfa_quicklooks ubelix:/unibe/scratch/zbindenj/wfa_out
```

Defaults: `FULLREG_DIR=/unibe/scratch/zbindenj/fullReg_wfa`,
`SST_WFA_DIR=/unibe/scratch/zbindenj/sst-wfa`, `CONDA_ENV=milne`
(override with `sbatch --export=ALL,FULLREG_DIR=...`). Logs
`wfa_<job>_<task>.out`.

## Tests

```bash
python tools/make_test_cube.py test/nb_8542_2022-05-16T08:00:00_test_im.fits
python tests/test_against_fullreg.py test/nb_8542_2022-05-16T08:00:00_test_im.fits wfa_cmp
python tools/make_test_cube.py pad/nb_8542_2022-05-16T08:00:00_pad_im.fits --pad --empty-tuning 2
python wfa_invert.py pad --out wfa_pad --quicklook
```

The test cube is fullReg_wfa's own example data (CRISP quiet Sun, 6
scans, 500×200 px, 9 tunings ±0.3 Å) in SSTRED layout; `--pad` adds
NaN/zero padding, `--empty-tuning` a tuning without data in one scan.

## Caveats

- WFA: valid for weak fields / broad lines (Δλ_B ≪ Doppler width) and a
  field constant over the formation height of the window used. In umbrae
  the 8542 core can leave the weak-field regime; `Blos` and `Blos_wing`
  probe different heights.
- `Bhor` is biased upwards by noise where Q, U are weak (on the quiet-Sun
  test cube ~300 G is pure noise); the regularisation smooths but does not
  remove the bias. Use it where `Lmax` is well above the noise.
- With `--tchunk`, B_los matches the single-window solve closely (test
  cube: 0.3 G rms), but noise-dominated `Bhor` depends on the window
  (~5 G rms): prefer one window, or long windows with `--toverlap ≥ 3`.
- Temporal regularisation assumes co-aligned scans (SSTRED aligns the
  series); residual jitter or fast evolution is smoothed.
  `--alpha-t 0` switches it off.
- Azimuth and axes are in the cube's image frame (not necessarily solar
  north); no 180° disambiguation.
- Seeing-induced I→V crosstalk can mimic B_los in strong intensity
  gradients; compare with the Fe I 6302 ME maps (sst-milne).

## Files

| file | |
|---|---|
| `wfa_invert.py` | regularised WFA of an SSTRED Ca II 8542 cube, one FITS per scan |
| `wfa_quicklook.py` | overview plots and movies of the results |
| `sstred.py` | SSTRED cube reader (copy of sst-milne's) |
| `wfa_build/setup_macos_arm64.py` | builds fullReg_wfa on Apple silicon |
| `wfa_build/build_linux.sh` | checks dependencies and builds fullReg_wfa on Linux |
| `tools/make_test_cube.py` | SSTRED-layout test cube from fullReg_wfa's example data |
| `tests/test_against_fullreg.py` | wfa_invert.py vs fullReg's getBlos / getBhorAzi |
| `slurm/wfa_invert_array.sbatch` | job array, one cube per node |
| `slurm/build_fullreg.sbatch` | builds fullReg_wfa on a compute node |
| `slurm/wfa_quicklook.sbatch` | missing/outdated quicklooks on a compute node |
| `tools/wfa_status.py` | which cubes are done and have quicklooks |
| `tools/pull_quicklooks.sh` | quicklooks of all cubes into one local folder, renamed by cube |
| `tools/check_cubes.py` | data validity check of 6302 / 8542 cubes (NaN/zero maps, skipped scans, ...) |
