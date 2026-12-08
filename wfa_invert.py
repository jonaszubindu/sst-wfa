#!/usr/bin/env python
"""Spatially and temporally regularised weak-field approximation (WFA) of an
SSTRED CRISP Ca II 8542 cube.

Built on fullReg_wfa (J. de la Cruz Rodriguez & J. Leenaarts, ISP-SU;
https://github.com/jaimedelacruz/fullReg_wfa; method: Morosin et al. 2020,
A&A 642, A210, extended to time): its C++ backend computes the dI/dlambda
derivatives (Steffen 1990) and solves the sparse regularised system
(BiCGSTAB, Eigen, OpenMP). Its python functions getBlos / getBhorAzi need
the whole series as one float64 (nt, ny, nx, 4, nw) array; here the same
per-pixel sums are built scan by scan from the memory-mapped cube, with
exactly the same expressions, constants and scaling of the regularisation
weights, and handed to the same solver. Run in the env where fullReg_wfa
is built (here: `Milne`).

  python wfa_invert.py nb_8542_..._im.fits --out wfa_AR13010 \
      [--scans 0-99] [--crop x0 x1 y0 y1] [--bin 2] [--alpha-s 50 --alpha-t 50]
  python wfa_invert.py /data/2022-05-16/CRISP/ --out wfa_all
      # every nb_8542*_im.fits in the folders (recursive), one sub-folder per cube

Per scan:
  1. read (memory-mapped), crop, bin; leave out tunings without data in most
     of the field, mark padding pixels (NaN/zero) invalid;
  2. normalise to the quiet-Sun intensity at the far-wing tuning; noise in
     Q, U, V from the quiet Sun there (robust);
  3. line centre from the quiet-Sun mean profile (parabola at its minimum;
     --line-centre nominal: 8542.091 A);
  4. per-pixel WFA sums (fullReg's getBlos / getBhorAzi) for
       Blos       V,  core window |dl| <= --core          (chromosphere)
       Blos_wing  V,  --wing <= |dl| <= --wing-max        (photosphere)
                  (defaults 0.35 / 0.55-1.8 A: edges between the CRISP
                  2025 samples at +-0, 100, ..., 400, 600, 800, 1200 mA,
                  so a fitted line centre does not move points in and out)
       Bhor, azi  Q, U, |dl| <= --qu-range without |dl| < --vdop
                  (Q ~ 3/4 C^2 G Bhor^2 cos 2phi (1/dl) dI/dlambda);
     padding pixels carry no data weight (the regulariser fills them; NaN
     in the output).
Then for all scans together (or --tchunk windows of scans, overlapping by
--toverlap): the regularised solve of Blos, Blos_wing, Bhor^2 cos 2phi and
Bhor^2 sin 2phi. The CRISP transmission profile needs no special treatment:
it is a linear convolution, so V_obs = -C g_eff B dI_obs/dlambda still holds
for a field constant along the line of sight.

Regularisation weights as in fullReg_wfa (its example: 50, 50, 0.01 with
Bnorm 300 G): alpha_t / ((nt - 1) Bnorm^p), alpha_s / (k Bnorm^p),
beta / (k Bnorm^p) with p = 2, k = 2 (Blos) and p = 4, k = 4 (Bhor), where
nt is the number of scans of the whole run (also with --tchunk, so the
windows solve the same problem). alpha_t = 0: scans independent.

Writes <out>/wfa_scanNNNN.fits: (15, ny, nx) float32 planes (names in
PAR00...): Blos, Blos_wing, Bhor [G], azi_deg, inc_deg [deg], BQ2, BU2
[G^2] (Bhor^2 cos/sin 2phi), the unregularised per-pixel Blos_raw,
Blos_wing_raw, Bhor_raw, chi2_V (core fit of V, per point), I_core,
I_wing (normalised), Vmax, Lmax (max |V|, sqrt(Q^2 + U^2) within --core,
units of I_QS). Header: time, mu, pointing, plate scale, normalisation,
noise, windows, line centre, regularisation. A window whose scans all exist
is skipped (resume) unless --overwrite.
"""

import argparse
import os
import pathlib
import sys
import time

import numpy as np
from astropy.io import fits

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from sstred import SSTRedCube  # noqa: E402

FULLREG_DIR = os.environ.get("FULLREG_DIR",
                             str(pathlib.Path.home() / "Documents/GitHub/fullReg_wfa"))
LAM0 = 8542.091             # Ca II 8542 (air) [A], as fullReg_wfa's line(8542)
PLANES = ["Blos", "Blos_wing", "Bhor", "azi_deg", "inc_deg", "BQ2", "BU2",
          "Blos_raw", "Blos_wing_raw", "Bhor_raw", "chi2_V", "I_core", "I_wing",
          "Vmax", "Lmax"]


def parse_scans(spec, n):
    if spec in (None, "all"):
        return list(range(n))
    out = []
    for part in spec.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return [k for k in out if 0 <= k < n]


def tuning_good(d):
    """(ny, nx, ntune): data present at that pixel and tuning -- all four
    Stokes finite and I > 0. SSTRED pads the rotated/aligned field with NaN
    (or zeros) and fills a tuning that was not recorded the same way."""
    with np.errstate(invalid="ignore"):
        return np.isfinite(d).all(axis=2) & (np.nan_to_num(d[:, :, 0]) > 0)


def const_fill(d, valid, rtol=1e-6):
    """(ny, nx): valid pixels whose Q, U, V equal those of a horizontal or
    vertical neighbour at every tuning (to rtol x I). Some SSTRED exports
    fill parts of the padding with a constant or smooth profile instead of
    NaN/zero (2025-06-17 07:35 8542 cmapcorr: ~15 % of the field). Such
    pixels pass the I > 0 test but carry no data, and with their zero
    polarisation they would dominate the quiet-Sun noise estimate. Real
    data never matches a neighbour this closely (noise ~1e-3 I)."""
    ny, nx, _, nw = d.shape
    fx = valid[:, 1:] & valid[:, :-1]
    fy = valid[1:] & valid[:-1]
    for t in range(nw):
        tolx = rtol * np.abs(d[:, 1:, 0, t])
        toly = rtol * np.abs(d[1:, :, 0, t])
        for s in (1, 2, 3):
            S = d[:, :, s, t]
            fx &= np.abs(S[:, 1:] - S[:, :-1]) <= tolx
            fy &= np.abs(S[1:] - S[:-1]) <= toly
    fill = np.zeros((ny, nx), bool)
    fill[:, 1:] |= fx
    fill[:, :-1] |= fx
    fill[1:] |= fy
    fill[:-1] |= fy
    return fill


def quiet_sun(I, V, cont, valid):
    """Mask of quiet-Sun pixels: weak polarisation, near-median far-wing
    intensity (valid pixels only)."""
    ic = I[..., cont]
    pol = np.zeros(ic.shape)
    pol[valid] = np.abs(V[valid]).max(axis=-1) / I[valid].max(axis=-1)
    med = np.median(ic[valid])
    near = valid & (np.abs(ic / med - 1) < 0.1)
    qs = near & (pol < np.percentile(pol[valid], 30))
    return qs if qs.sum() > 200 else near


def line_centre(lam, prof, lam0, search=0.5):
    """Wavelength of the minimum of a mean profile (parabola through the
    lowest tuning and its neighbours); lam0 if there is no minimum within
    +-search."""
    near = np.flatnonzero(np.abs(lam - lam0) <= search)
    if near.size < 3:
        return lam0
    i = near[np.argmin(prof[near])]
    if i == 0 or i == lam.size - 1:
        return lam0
    x, y = lam[i - 1:i + 2], prof[i - 1:i + 2]
    a, b, _ = np.polyfit(x - x[1], y, 2)
    lc = x[1] - b / (2 * a) if a > 0 else x[1]
    return float(np.clip(lc, x[0], x[2]))


def fin(x):
    """FITS headers take no NaN: non-finite floats become the string 'NaN'."""
    return float(x) if np.isfinite(x) else "NaN"


def find_cubes(inputs, pattern):
    """Cube files from a mix of file and folder arguments (folders: pattern,
    recursively), sorted, without duplicates."""
    found = []
    for x in inputs:
        p = pathlib.Path(x)
        found += sorted(p.rglob(pattern)) if p.is_dir() else [p]
    seen, out = set(), []
    for p in found:
        if p.resolve() not in seen:
            seen.add(p.resolve())
            out.append(p)
    return out


def cube_tag(path):
    """Output folder name for a cube: 'nb_8542_2022-05-16T08:28:21_...'
    -> '8542_2022-05-16T08-28-21'. A cube whose scan range does not start
    at 0 ('...=135-267_...', the later part of an observation SSTRED split
    with the same start time) gets the range appended, '..._s135-267', so
    the parts do not share a folder (as in sst-milne)."""
    import re
    parts = path.name.split("_")
    tag = "_".join(parts[1:3]) if len(parts) > 2 else path.stem
    m = re.search(r"=(\d+)-(\d+)", path.name)
    if m and int(m.group(1)) != 0:
        tag += f"_s{m.group(1)}-{m.group(2)}"
    return tag.replace(":", "-")


def done_by(fout, cube_name):
    """A scan file counts as done only if this cube wrote it (CUBE header):
    files of another cube in the same folder are redone."""
    if not fout.exists():
        return False
    src = fits.getheader(fout).get("CUBE", "")
    return not src or src == cube_name


def windows(n, chunk, overlap):
    """Scan windows [(i0, i1, k0, k1)]: solve scans i0:i1 together, keep
    k0:k1 (the overlap scans at inner window edges are discarded)."""
    if chunk <= 0 or chunk >= n:
        return [(0, n, 0, n)]
    if chunk <= 2 * overlap:
        raise SystemExit("--tchunk must be larger than 2 x --toverlap")
    out, k0 = [], 0
    while k0 < n:
        i0 = max(0, k0 - overlap)
        i1 = min(n, i0 + chunk)
        k1 = n if i1 == n else i1 - overlap
        out.append((i0, i1, k0, k1))
        k0 = k1
    return out


# -- per-scan WFA sums ----------------------------------------------------------

def scan_terms(cube, k, args, lin, FR):
    """lhs/rhs of the four WFA problems for one scan, as fullReg_wfa's getBlos
    and getBhorAzi build them for one time step (float32 (ny, nx) arrays),
    plus diagnostics; (None, None) if the scan has (almost) no data."""
    d = cube.scan(k, crop=args.crop, binning=args.bin)     # (ny, nx, 4, nw)
    wav = cube.wavelengths_A(k)
    ny, nx = d.shape[:2]
    good = tuning_good(d)
    frac = good.mean(axis=(0, 1))
    use = frac >= 0.5 * frac.max() if frac.max() > 0 else np.zeros(len(frac), bool)
    if (~use).any() and use.any():
        print(f"scan {k}: tunings {', '.join(f'{w:.3f}' for w in wav[~use])} A have "
              "no data in most of the field -- left out", flush=True)
    valid = good[..., use].all(axis=-1) if use.any() else np.zeros((ny, nx), bool)
    nfill = 0
    if valid.any():
        fill = const_fill(d[..., use], valid)
        nfill = int(fill.sum())
        if nfill:
            print(f"scan {k}: {nfill} px ({nfill / valid.sum():.1%} of the field with "
                  "data) constant-filled padding (Q/U/V identical to a neighbour) "
                  "-- masked", flush=True)
            valid &= ~fill
    if valid.sum() < 1000 or use.sum() < 3:
        print(f"scan {k}: only {valid.sum()} valid pixels / {use.sum()} tunings, "
              "skipped; data fraction per tuning: "
              + " ".join(f"{w:.3f}:{f:.2f}" for w, f in zip(wav, frac)), flush=True)
        return None, None
    order = np.argsort(wav[use])
    d = d[..., np.flatnonzero(use)[order]]
    lam = wav[use][order]
    d[~valid] = 0.0
    cont = int(np.argmax(np.abs(lam - lin.cw)))              # far-wing point
    qs = quiet_sun(d[:, :, 0], d[:, :, 3], cont, valid)
    icq = float(np.median(d[:, :, 0, cont][qs]))
    d /= icq
    noise = [max(1.4826 * float(np.median(np.abs(d[:, :, s, cont][qs]
                                                 - np.median(d[:, :, s, cont][qs])))),
                 1e-5) for s in (1, 2, 3)]
    if min(noise) <= 1e-5:
        print(f"scan {k}: WARNING noise estimate at its 1e-5 floor (Q/U/V constant "
              "in the quiet Sun?): data weights far too high, regularisation "
              "ineffective -- check the cube (tools/check_cubes.py)", flush=True)
    sig ={1: noise[0], 2: noise[1], 3: noise[2]}
    lc = (lin.cw if args.line_centre == "nominal"
          else line_centre(lam, d[:, :, 0][qs].mean(axis=0), lin.cw))
    dl = lam - lc
    adl, tol = np.abs(dl), 1e-4                 # tunings are rounded in the cube
    core = np.flatnonzero(adl <= args.core + tol)
    wing = np.flatnonzero((adl >= args.wing - tol) & (adl <= args.wing_max + tol))
    qu_all = np.flatnonzero(adl <= args.qu_range + tol)
    qu = qu_all[adl[qu_all] >= args.vdop]
    if core.size < 2:
        print(f"scan {k}: fewer than 2 tunings within +-{args.core} A of the line "
              f"centre {lc:.3f} A, skipped", flush=True)
        return None, None

    # fullReg's derivative (Steffen 1990) of Stokes I along the tunings
    der = FR.getDerivativeMany(np.ascontiguousarray(dl, dtype=np.float64),
                               np.ascontiguousarray(d[:, :, 0], dtype=np.float64),
                               nthreads=args.nthreads)
    t = {}
    # getBlos: c = -larm cw^2 geff; per point / (inw sigma_V^2)
    c = -lin.larm * lin.cw ** 2 * lin.geff
    for name, mask in (("v", core), ("w", wing)):
        if name == "w" and mask.size < 2:
            continue
        lhs = np.zeros((ny, nx))
        rhs = np.zeros((ny, nx))
        svv = np.zeros((ny, nx))
        for ii in mask:
            isig2 = mask.size * sig[3] ** 2
            lhs += c * c * der[:, :, ii] ** 2 / isig2
            rhs += c * der[:, :, ii] * d[:, :, 3, ii] / isig2
            svv += d[:, :, 3, ii] ** 2 / isig2
        t[f"lhs_{name}"], t[f"rhs_{name}"] = lhs, rhs
        if name == "v":
            t["svv"] = svv
    # getBhorAzi: c = 0.75 (larm cw^2)^2 G, dI/dlambda / dl, |dl| >= vdop;
    # normalised by the number of points in the window INCLUDING those
    # inside +-vdop (getBhorAzi's inw = len(mask)), as upstream
    if qu.size:
        c = 0.75 * (lin.larm * lin.cw ** 2) ** 2 * lin.Gg
        for s, name in ((1, "q"), (2, "u")):
            lhs = np.zeros((ny, nx))
            rhs = np.zeros((ny, nx))
            for ii in qu:
                dd = der[:, :, ii] / dl[ii]
                isig2 = qu_all.size * sig[s] ** 2
                lhs += c * c * dd ** 2 / isig2
                rhs += c * d[:, :, s, ii] * dd / isig2
            t[f"lhs_{name}"], t[f"rhs_{name}"] = lhs, rhs
    t["I_core"] = d[:, :, 0, int(np.argmin(np.abs(dl)))]
    t["I_wing"] = d[:, :, 0, cont]
    t["Vmax"] = np.abs(d[:, :, 3, core]).max(-1)
    t["Lmax"] = np.hypot(d[:, :, 1, core], d[:, :, 2, core]).max(-1)
    for key in t:
        t[key] = np.where(valid, t[key], 0.0).astype(np.float32)
    info = dict(valid=valid, icq=icq, noise=noise, lc=lc, wingwav=float(lam[cont]),
                ntune=int(use.sum()), ncore=int(core.size), nwing=int(wing.size),
                nqu=int(qu.size), nfill=nfill, mu=cube.mu(k), time=cube.time(k))
    return t, info


def solve(FR, lhs, rhs, p, k, args, nt_ref):
    """fullReg_wfa's regularised solve, weights scaled as in getBlos (p = 2,
    k = 2) and getBhorAzi (p = 4, k = 4)."""
    nt, ny, nx = lhs.shape
    bn = args.bnorm ** p
    at = args.alpha_t / (max(1, nt_ref - 1) * bn)
    sol = FR.spatial_constraints_spat_time(
        ny, nx, nt, at, args.alpha_s / (k * bn), args.beta / (k * bn),
        np.ascontiguousarray(lhs, dtype=np.float64).ravel(),
        np.ascontiguousarray(rhs, dtype=np.float64).ravel(),
        int(args.nthreads), verbose=0)
    return np.asarray(sol, dtype=np.float32)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+", help="SSTRED cube(s) and/or folders holding them")
    ap.add_argument("--pattern", default="nb_8542*_im.fits",
                    help="cube file pattern inside folders")
    ap.add_argument("--out", required=True,
                    help="output folder (one sub-folder per cube for folders / several cubes)")
    ap.add_argument("--per-cube-dirs", action="store_true",
                    help="one sub-folder per cube in --out even for a single cube "
                         "(Slurm array tasks)")
    ap.add_argument("--quicklook", action="store_true",
                    help="after each cube: overview of the middle scan and the movie "
                         "(wfa_quicklook.py)")
    ap.add_argument("--scans", default="all", help="e.g. 0-99 or 0,5,10-20")
    ap.add_argument("--crop", type=int, nargs=4, metavar=("X0", "X1", "Y0", "Y1"))
    ap.add_argument("--bin", type=int, default=1)
    ap.add_argument("--nthreads", type=int, default=os.cpu_count())
    ap.add_argument("--alpha-s", type=float, default=50.0,
                    help="spatial regularisation (fullReg_wfa's alpha_spat)")
    ap.add_argument("--alpha-t", type=float, default=50.0,
                    help="temporal regularisation (alpha_time); 0: scans independent")
    ap.add_argument("--beta", type=float, default=0.01,
                    help="low-norm regularisation (beta)")
    ap.add_argument("--bnorm", type=float, default=300.0,
                    help="typical field strength scaling the regularisation [G]")
    ap.add_argument("--core", type=float, default=0.35,
                    help="core window +-[A] around the line centre for Blos")
    ap.add_argument("--wing", type=float, default=0.55,
                    help="wing window for Blos_wing starts at |dl| >= this [A]")
    ap.add_argument("--wing-max", type=float, default=1.8, help="wing window end [A]")
    ap.add_argument("--qu-range", type=float, default=0.35,
                    help="window +-[A] for Bhor/azimuth from Q, U")
    ap.add_argument("--vdop", type=float, default=0.06,
                    help="Q, U: tunings with |dl| < vdop left out (fullReg's vdop) [A]")
    ap.add_argument("--line-centre", choices=("qs", "nominal"), default="qs",
                    help="window origin: quiet-Sun profile minimum per scan, or 8542.091 A")
    ap.add_argument("--tchunk", type=int, default=0,
                    help="solve windows of this many scans (memory); 0: all at once")
    ap.add_argument("--toverlap", type=int, default=3,
                    help="scans shared by consecutive --tchunk windows (dropped at the edges)")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    sys.path[:0] = [FULLREG_DIR]
    try:
        import WFA_fullReg as FR
        import wfa_fullReg as wfa
    except ImportError as e:
        raise SystemExit(f"{e}: set FULLREG_DIR to the built fullReg_wfa checkout "
                         f"(now {FULLREG_DIR}; build: wfa_build/)") from e

    cubes = find_cubes(args.inputs, args.pattern)
    if not cubes:
        raise SystemExit(f"no cubes matching {args.pattern} in {args.inputs}")
    many = (args.per_cube_dirs or len(cubes) > 1
            or any(pathlib.Path(x).is_dir() for x in args.inputs))
    print(f"{len(cubes)} cube(s); results in {args.out}" + ("/<cube>/" if many else ""),
          flush=True)
    failed = []
    for n, path in enumerate(cubes, 1):
        out = pathlib.Path(args.out) / cube_tag(path) if many else pathlib.Path(args.out)
        print(f"\n=== [{n}/{len(cubes)}] {path.name} -> {out}", flush=True)
        try:
            invert_cube(path, out, args, FR, wfa)
        except Exception as e:                    # keep going with the others
            import traceback
            traceback.print_exc()
            failed.append((path.name, f"{type(e).__name__}: {e}"))
    if failed:
        print("\nFAILED:")
        for name, msg in failed:
            print(f"  {name}: {msg}")
        sys.exit(1)


def invert_cube(path, out, args, FR, wfa):
    lin = wfa.line(8542)
    cube = SSTRedCube(path)
    out = pathlib.Path(out)
    out.mkdir(parents=True, exist_ok=True)
    scans = parse_scans(args.scans, cube.nscan)
    wav = cube.wavelengths_A(scans[0])
    if np.abs(wav - lin.cw).min() > 1.0:
        raise SystemExit(f"no tuning near {lin.cw} A ({wav.min():.2f}-{wav.max():.2f} A): "
                         "not a Ca II 8542 cube?")
    x_c, y_c, scale = cube.pointing(scans[0])
    ny = (args.crop[3] - args.crop[2] if args.crop else cube.ny) // args.bin
    nx = (args.crop[1] - args.crop[0] if args.crop else cube.nx) // args.bin
    wins = (windows(len(scans), 1, 0) if args.alpha_t == 0          # scans independent
            else windows(len(scans), args.tchunk, args.toverlap))
    nmax = max(i1 - i0 for i0, i1, _, _ in wins)
    print(f"{cube.path}\n  {cube.nscan} scans, {cube.ntune} tunings "
          f"({wav.min():.3f}-{wav.max():.3f} A), FOV {cube.nx}x{cube.ny} px at "
          f"{scale:.4f}\"/px; g_eff {lin.geff:.3f}, G {lin.Gg:.3f}; core +-{args.core} A, "
          f"wing {args.wing}-{args.wing_max} A, Q/U {args.vdop}-{args.qu_range} A; "
          f"alpha_s {args.alpha_s}, alpha_t {args.alpha_t}, beta {args.beta}, "
          f"Bnorm {args.bnorm} G; {len(wins)} solve window(s) of <= {nmax} scans "
          f"(~{nmax * ny * nx * 280 / 1e9:.0f} GB peak)", flush=True)

    for i0, i1, k0, k1 in wins:
        keep = scans[k0:k1]
        fouts = {k: out / f"wfa_scan{k:04d}.fits" for k in keep}
        if not args.overwrite and all(done_by(f, os.path.basename(cube.path))
                                      for f in fouts.values()):
            print(f"scans {keep[0]}-{keep[-1]}: exist, skipped", flush=True)
            continue
        t0 = time.time()
        terms, infos, ks = [], [], []
        for k in scans[i0:i1]:
            t, info = scan_terms(cube, k, args, lin, FR)
            if t is None:
                continue
            terms.append(t)
            infos.append(info)
            ks.append(k)
            print(f"scan {k} ({info['time']:%H:%M:%S}): line centre {info['lc']:.3f} A, "
                  f"tunings {info['ncore']} core / {info['nwing']} wing / {info['nqu']} Q,U; "
                  f"noise QUV {info['noise'][0]:.1e} {info['noise'][1]:.1e} "
                  f"{info['noise'][2]:.1e}", flush=True)
        if not ks:
            continue
        if len({t["lhs_v"].shape for t in terms}) > 1:
            raise SystemExit("scans differ in size")
        st = {key: np.stack([t[key] for t in terms]) for key in terms[0]
              if all(key in t for t in terms)}
        del terms
        valid = np.stack([i["valid"] for i in infos])
        nan = np.full(valid.shape, np.nan, np.float32)

        sol, t1 = {}, time.time()
        sol["Blos"] = solve(FR, st["lhs_v"], st["rhs_v"], 2, 2, args, len(scans))
        if "lhs_w" in st:
            sol["Blos_wing"] = solve(FR, st["lhs_w"], st["rhs_w"], 2, 2, args, len(scans))
        if "lhs_q" in st:
            sol["BQ2"] = solve(FR, st["lhs_q"], st["rhs_q"], 4, 4, args, len(scans))
            sol["BU2"] = solve(FR, st["lhs_u"], st["rhs_u"], 4, 4, args, len(scans))
        print(f"  {len(sol)} regularised solves of {len(ks)}x{valid.shape[1]}x"
              f"{valid.shape[2]} in {time.time() - t1:.0f} s", flush=True)

        def raw(name):
            lhs, rhs = st[f"lhs_{name}"], st[f"rhs_{name}"]
            with np.errstate(invalid="ignore", divide="ignore"):
                return np.where(lhs > 0, rhs / lhs, np.nan).astype(np.float32)

        p = dict(Blos=sol["Blos"], Blos_raw=raw("v"),
                 Blos_wing=sol.get("Blos_wing", nan),
                 Blos_wing_raw=raw("w") if "lhs_w" in st else nan,
                 I_core=st["I_core"], I_wing=st["I_wing"], Vmax=st["Vmax"],
                 Lmax=st["Lmax"])
        p["chi2_V"] = st["svv"] - 2 * p["Blos"] * st["rhs_v"] + p["Blos"] ** 2 * st["lhs_v"]
        if "BQ2" in sol:
            p["BQ2"], p["BU2"] = sol["BQ2"], sol["BU2"]
            p["Bhor"] = np.sqrt(np.sqrt(p["BQ2"] ** 2 + p["BU2"] ** 2))
            p["azi_deg"] = np.degrees(0.5 * np.arctan2(p["BU2"], p["BQ2"])) % 180.0
            p["inc_deg"] = np.degrees(np.arctan2(p["Bhor"], p["Blos"]))
            p["Bhor_raw"] = np.sqrt(np.sqrt(raw("q") ** 2 + raw("u") ** 2))
        else:
            for key in ("BQ2", "BU2", "Bhor", "azi_deg", "inc_deg", "Bhor_raw"):
                p[key] = nan

        for j, k in enumerate(ks):
            if k not in fouts:
                continue                          # overlap scan of another window
            info = infos[j]
            img = np.stack([p[n][j] for n in PLANES]).astype(np.float32)
            img[:, ~valid[j]] = np.nan
            h = fits.Header()
            for i, nm in enumerate(PLANES):
                h[f"PAR{i:02d}"] = nm
            h["UNITS"] = "B* G; BQ2, BU2 G^2; *_deg deg; I, Vmax, Lmax I_QS"
            h["METHOD"] = "WFA regularised in space+time (fullReg_wfa)"
            h["CUBE"] = os.path.basename(cube.path)
            h["SCAN"] = k
            h["DATE-OBS"] = info["time"].isoformat()
            h["MU"] = (fin(info["mu"]), "at the field centre")
            h["XCEN"], h["YCEN"] = fin(x_c), fin(y_c)
            h["PIXSCALE"] = (scale * args.bin, "arcsec/px after binning")
            h["BIN"] = args.bin
            if args.crop:
                h["CROP"] = " ".join(map(str, args.crop))
            h["ICQS"] = (fin(info["icq"]), "quiet-Sun far-wing I [cube units]")
            h["NVALID"] = (int(valid[j].sum()), "pixels with data; rest NaN")
            h["NFILL"] = (info["nfill"], "constant-filled padding px, masked")
            h["WINGWAV"] = (info["wingwav"], "far-wing wavelength [A] (normalisation)")
            h["NTUNE"] = (info["ntune"], "tunings used (rest: no data, left out)")
            h["LAMC"] = (round(info["lc"], 4), f"line centre [A] ({args.line_centre})")
            h["GEFF"], h["GBAR"] = round(lin.geff, 4), round(lin.Gg, 4)
            h["CORE"] = (args.core, "Blos window +- [A]")
            h["WING"] = (f"{args.wing} {args.wing_max}", "Blos_wing window |dl| [A]")
            h["QURANGE"] = (f"{args.vdop} {args.qu_range}", "Q, U window |dl| [A]")
            h["NCORE"], h["NWING"], h["NQU"] = info["ncore"], info["nwing"], info["nqu"]
            h["SIGQ"], h["SIGU"], h["SIGV"] = map(fin, info["noise"])
            h["ALPHAS"], h["ALPHAT"] = args.alpha_s, args.alpha_t
            h["BETA"], h["BNORM"] = args.beta, args.bnorm
            h["NTREF"] = (len(scans), "nt in the alpha_t scaling")
            h["TSCANS"] = (f"{ks[0]}-{ks[-1]}", "scans solved together")
            fits.PrimaryHDU(img, h).writeto(fouts[k], overwrite=True)
            v = valid[j]
            print(f"scan {k} ({info['time']:%H:%M:%S}, mu {info['mu']:.2f}): "
                  f"|Blos| med {np.median(np.abs(p['Blos'][j][v])):.0f} G "
                  f"(raw {np.nanmedian(np.abs(p['Blos_raw'][j][v])):.0f}), "
                  f"Bhor med {np.nanmedian(p['Bhor'][j][v]):.0f} G "
                  f"(raw {np.nanmedian(p['Bhor_raw'][j][v]):.0f}), "
                  f"<chi2_V> {np.median(p['chi2_V'][j][v]):.2f} -> {fouts[k].name}",
                  flush=True)
        print(f"scans {ks[0]}-{ks[-1]} in {time.time() - t0:.0f} s", flush=True)
    cube.close()
    if args.quicklook:
        import argparse as _ap
        import wfa_quicklook
        try:
            wfa_quicklook.run_dir(str(out), _ap.Namespace(
                scan=None, all_overviews=False, movie=True, fps=6))
        except Exception as e:                    # e.g. no ffmpeg on the node
            print(f"quicklook failed ({type(e).__name__}: {e}); run wfa_quicklook.py "
                  "later", flush=True)


if __name__ == "__main__":
    main()
