#!/usr/bin/env python
"""Overview plots and movies of the WFA results written by wfa_invert.py.

  python wfa_quicklook.py wfa_AR13010 [--scan 40] [--movie] [--fps 6]
  python wfa_quicklook.py wfa_out wfa_out_2 --movie --skip-existing   # batch folders

Writes into <dir>/quicklook/:
  overview_scanNNNN.png   9 panels: far-wing and core intensity, B_los (core,
                          chromosphere), B_los (wing, photosphere), B_hor,
                          azimuth, inclination, unregularised B_los,
                          chi2 of the V fit
  movie_wfa.mp4           per scan: core intensity, B_los core, B_los wing
                          saturated at +-150 G (weak flux: MMFs, network),
                          B_hor
Azimuth and axes are in the image frame of the cube (SST images are not
necessarily rotated to solar north). B_hor is biased upwards by noise where
Q, U are weak (quiet Sun: a few hundred G of pure noise).
"""

import argparse
import glob
import os
import pathlib
import shutil
import subprocess

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from astropy.io import fits


def load(path):
    with fits.open(path) as h:
        d, hd = np.asarray(h[0].data, dtype=np.float32), h[0].header
    names = [hd[f"PAR{i:02d}"] for i in range(d.shape[0])]
    return {n: d[i] for i, n in enumerate(names)}, hd


def find_ffmpeg():
    """First ffmpeg that actually runs (an x86 build can be installed but
    unusable on Apple silicon)."""
    cands = [os.environ.get("FFMPEG"), shutil.which("ffmpeg"),
             *glob.glob(str(pathlib.Path.home() / "anaconda3/envs/*/bin/ffmpeg")),
             "/opt/homebrew/bin/ffmpeg"]
    for c in cands:
        if c and os.path.exists(c):
            try:
                subprocess.run([c, "-version"], capture_output=True, check=True)
                return c
            except (OSError, subprocess.CalledProcessError):
                continue
    return None


def pct(a, lo=1, hi=99):
    g = np.isfinite(a)
    return np.percentile(a[g], [lo, hi]) if g.any() else (0, 1)


def blim(a, floor=50):
    """Symmetric B_los range: 99.5th percentile of |B|, at least floor."""
    g = np.isfinite(a)
    return max(floor, float(np.percentile(np.abs(a[g]), 99.5))) if g.any() else floor


def overview(m, hd, png):
    ny, nx = m["Blos"].shape
    s = hd.get("PIXSCALE", 1.0)
    ext = [0, nx * s, 0, ny * s]
    bl, bw = blim(m["Blos"]), blim(m["Blos_wing"])
    panels = [
        ("I_wing", "far-wing intensity / I$_{QS}$", "gray", pct(m["I_wing"])),
        ("I_core", "core intensity / I$_{QS}$", "gray", pct(m["I_core"])),
        ("chi2_V", "log$_{10}$ $\\chi^2_V$ (core)", "inferno", None),
        ("Blos", f"B$_{{los}}$ core [G] (+-{hd.get('CORE')} A)", "RdBu_r", (-bl, bl)),
        ("Blos_raw", "B$_{los}$ core, unregularised [G]", "RdBu_r", (-bl, bl)),
        ("Blos_wing", "B$_{los}$ wing (photosphere) [G]", "RdBu_r", (-bw, bw)),
        ("Bhor", "B$_{hor}$ [G]", "viridis", (0, pct(m["Bhor"], 0, 99.5)[1])),
        ("azi_deg", "azimuth [deg] (image frame)", "twilight", (0, 180)),
        ("inc_deg", "inclination [deg]", "RdBu_r", (0, 180)),
    ]
    fig, axs = plt.subplots(3, 3, figsize=(15, 13.5 * ny / nx + 1.5),
                            sharex=True, sharey=True)
    for ax, (key, lab, cmap, lim) in zip(axs.flat, panels):
        img = (np.log10(np.maximum(m[key], 1e-3)) if key == "chi2_V" else m[key])
        if not np.isfinite(img).any():
            ax.set_title(f"{lab}: no data", fontsize=9)
            continue
        lim = pct(img) if lim is None else lim
        im = ax.imshow(img, origin="lower", cmap=cmap, vmin=lim[0], vmax=lim[1],
                       extent=ext, interpolation="nearest")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02, label=lab)
    for ax in axs[-1]:
        ax.set_xlabel("x [arcsec]")
    for ax in axs[:, 0]:
        ax.set_ylabel("y [arcsec]")
    fig.suptitle(f"{hd.get('CUBE', '')}  scan {hd.get('SCAN')}  "
                 f"{hd.get('DATE-OBS', '')[:19]}  mu = {hd.get('MU', np.nan):.2f}  "
                 f"alpha_s {hd.get('ALPHAS')}  alpha_t {hd.get('ALPHAT')}", y=0.995)
    fig.tight_layout()
    fig.savefig(png, dpi=110)
    plt.close(fig)


def movie(files, mp4, fps, ffmpeg):
    from matplotlib.animation import FFMpegWriter
    plt.rcParams["animation.ffmpeg_path"] = ffmpeg
    m0, hd0 = load(files[0])
    ny, nx = m0["Blos"].shape
    s = hd0.get("PIXSCALE", 1.0)
    ext = [0, nx * s, 0, ny * s]
    bl = blim(m0["Blos"])
    spec = [("I_core", "core intensity: chromosphere", "gray", pct(m0["I_core"])),
            ("Blos", "B$_{los}$ core [G]", "RdBu_r", (-bl, bl)),
            ("Blos_wing", "B$_{los}$ wing saturated +-150 G: MMFs, network", "RdBu_r",
             (-150, 150)),
            ("Bhor", "B$_{hor}$ [G]", "viridis", (0, pct(m0["Bhor"], 0, 99.5)[1]))]
    fig, axs = plt.subplots(2, 2, figsize=(12, 12 * ny / nx + 1.0),
                            sharex=True, sharey=True)
    ims = []
    for ax, (key, lab, cmap, lim) in zip(axs.flat, spec):
        im = ax.imshow(m0[key], origin="lower", cmap=cmap, vmin=lim[0], vmax=lim[1],
                       extent=ext, interpolation="nearest")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
        ax.set_title(lab, fontsize=10)
        ims.append((im, key))
    title = fig.suptitle("", y=0.995)
    fig.tight_layout()
    writer = FFMpegWriter(fps=fps, bitrate=6000)
    with writer.saving(fig, str(mp4), dpi=100):
        for f in files:
            m, hd = load(f)
            for im, key in ims:
                im.set_data(m[key])
            title.set_text(f"scan {hd.get('SCAN')}  {hd.get('DATE-OBS', '')[:19]}  "
                           f"mu = {hd.get('MU', np.nan):.2f}")
            writer.grab_frame()
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dirs", nargs="+", help="output directory of wfa_invert.py, or "
                    "batch folders with one sub-folder per cube")
    ap.add_argument("--scan", type=int, default=None,
                    help="scan for the overview (default: middle of the series)")
    ap.add_argument("--all-overviews", action="store_true",
                    help="an overview PNG for every scan")
    ap.add_argument("--movie", action="store_true")
    ap.add_argument("--fps", type=int, default=6)
    ap.add_argument("--skip-existing", action="store_true",
                    help="skip cubes whose quicklook is newer than their newest scan")
    args = ap.parse_args()

    # batch output folders (one sub-folder per cube) -> every cube in them
    targets = []
    for d in args.dirs:
        if glob.glob(os.path.join(d, "wfa_scan*.fits")):
            targets.append(pathlib.Path(d))
        else:
            subs = sorted({pathlib.Path(p).parent for p in
                           glob.glob(os.path.join(d, "*", "wfa_scan*.fits"))})
            if not subs:
                print(f"no wfa_scan*.fits in {d} or its sub-folders")
            targets += subs
    failed = []
    for sd in targets:
        print(f"=== {sd}", flush=True)
        try:
            run_dir(str(sd), args)
        except Exception as e:                # keep going with the others
            print(f"   FAILED: {type(e).__name__}: {e}", flush=True)
            failed.append(sd)
    print(f"\n{len(targets) - len(failed)}/{len(targets)} cube folders done"
          + (": FAILED " + ", ".join(map(str, failed)) if failed else ""))


def up_to_date(ql, files, movie):
    """Quicklook exists and is newer than the newest scan file."""
    newest = max(os.path.getmtime(f) for f in files)
    want = [ql / "movie_wfa.mp4"] if movie else sorted(ql.glob("overview_scan*.png"))
    return bool(want) and all(p.exists() and p.stat().st_mtime > newest for p in want)


def run_dir(dirname, args):
    files = sorted(glob.glob(os.path.join(dirname, "wfa_scan*.fits")))
    if not files:
        print(f"no wfa_scan*.fits in {dirname} -- nothing to plot")
        return
    ql = pathlib.Path(dirname) / "quicklook"
    ql.mkdir(exist_ok=True)
    if getattr(args, "skip_existing", False) and up_to_date(ql, files, args.movie):
        print("   quicklook up to date, skipped")
        return
    scans = {int(pathlib.Path(f).stem[8:]): f for f in files}
    pick = (list(scans) if args.all_overviews else
            [args.scan if args.scan is not None else sorted(scans)[len(scans) // 2]])
    for k in pick:
        m, hd = load(scans[k])
        png = ql / f"overview_scan{k:04d}.png"
        overview(m, hd, png)
        print(f"-> {png}")
    if args.movie:
        ff = find_ffmpeg()
        if ff is None:
            raise SystemExit("no working ffmpeg found (set FFMPEG=/path/to/ffmpeg)")
        mp4 = ql / "movie_wfa.mp4"
        movie(files, mp4, args.fps, ff)
        print(f"-> {mp4}  ({len(files)} scans, ffmpeg {ff})")


if __name__ == "__main__":
    main()
