#!/usr/bin/env python3
"""Compare fitted per-pass external fields with ACE IMF propagated to the Moon.

ACE Level 2 MAG/SWEPAM 64-s merged data are fetched from the ACE Science
Center (izw1.caltech.edu) for each nightside visit and cached. Each ACE sample
is propagated ballistically along X: dt = (x_ACE - x_Moon) / (-Vx), the same
convention as LAVA ace_data_parser.add_propagation_times. GSE axes stand in for
SSE (the Earth-Sun and Moon-Sun directions differ by <0.15 deg). The ACE field
arriving at the Moon during each LP pass (+-pad) is averaged and compared with
the pass's uniform external field, rotated from SEL (IAU_MOON) to GSE.
"""
import argparse
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from gravmagpy import lp9hz  # noqa: E402

ACE_URL = "https://izw1.caltech.edu/cgi-bin/dib/rundibviewmagswel2/ACE/ASC/DATA/level2/magswe"
FIRST_ROTATION, FIRST_START = 2246, pd.Timestamp("1998-01-23", tz="UTC")  # Bartels rotation 2246 = 1998 DOY 23
RE_KM = 6371.0


def rotation_for(day):
    return FIRST_ROTATION + int((day - FIRST_START).days // 27)


def download_ace(start, stop, cache):
    """Fetch [start, stop] (UTC days, inclusive) of 64-s MAG/SWEPAM text, split by rotation file."""
    cache.mkdir(parents=True, exist_ok=True)
    paths = []
    day = start.floor("D")
    while day <= stop:
        rotation = rotation_for(day)
        rotation_end = FIRST_START + pd.Timedelta(days=27 * (rotation - FIRST_ROTATION + 1) - 1)
        last = min(stop.floor("D"), rotation_end)
        path = cache / f"ace_magswe_64s_{day:%Y%j}_{last:%Y%j}.txt"
        if not path.exists() or path.stat().st_size < 1000:
            fields = {"avg_time": "8", "VH_YFIELD": "0", "NFIELDS": "44", "VDATA_NAME": "MAGSWE_data_64sec",
                      "VH_START": f"{day:%y}/{day.dayofyear}", "VH_END": f"{last:%y}/{last.dayofyear}",
                      "retrieve type": "2", "hdfref": ";tag=1962,ref=3,s=0",
                      "f_name": f"magswe_data_64sec_{rotation}.hdf", "display_mode": "3", "multiplot": "2"}
            command = ["curl", "-sS", "-m", "300", ACE_URL, "-o", str(path)]
            for key, value in fields.items():
                command += ["--data-urlencode", f"{key}={value}"]
            subprocess.run(command, check=True)
            if not path.read_text(errors="replace").startswith("BEGIN METADATA"):
                path.unlink()
                raise RuntimeError(f"ACE Science Center returned no data for {day:%Y-%j}..{last:%Y-%j}")
        paths.append(path)
        day = last + pd.Timedelta(days=1)
    return paths


def read_ace(path):
    """Parse ACE MAG/SWEPAM merged text (as LAVA read_ace_mag_swepam_txt); fill -> NaN."""
    lines = Path(path).read_text(errors="replace").splitlines()
    header = next(i for i, line in enumerate(lines) if line.startswith("year") and "ACEepoch" in line)
    start = next(i for i, line in enumerate(lines) if line.strip() == "BEGIN DATA") + 1
    names = lines[header].replace(",", " ").split()
    rows = [line.split() for line in lines[start:] if line.strip() and not line.startswith("END")]
    table = pd.DataFrame(rows, columns=names).apply(pd.to_numeric, errors="coerce")
    table = table.mask(table <= -9999.0)
    table["utc"] = (pd.to_datetime(table["year"].astype(int).astype(str), format="%Y", utc=True)
                    + pd.to_timedelta(table["day"] - 1, unit="D") + pd.to_timedelta(table["hr"], unit="h")
                    + pd.to_timedelta(table["min"], unit="m") + pd.to_timedelta(table["sec"] + 32, unit="s"))
    return table  # utc is the centre of the 64-s average


def gse_basis(et):
    """Rows: GSE x (Earth->Sun), y, z (ecliptic north) in ECLIPJ2000."""
    import spiceypy as spice
    sun = np.asarray(spice.spkpos("SUN", np.atleast_1d(et), "ECLIPJ2000", "NONE", "EARTH")[0]).reshape(-1, 3)
    x = sun / np.linalg.norm(sun, axis=1)[:, None]
    y = np.cross([0.0, 0.0, 1.0], x)
    y /= np.linalg.norm(y, axis=1)[:, None]
    return np.stack((x, y, np.cross(x, y)), axis=1)


def moon_gse(et):
    import spiceypy as spice
    moon = np.asarray(spice.spkpos("MOON", np.atleast_1d(et), "ECLIPJ2000", "NONE", "EARTH")[0]).reshape(-1, 3)
    return np.einsum("nij,nj->ni", gse_basis(et), moon)


def utc_to_et(times):
    import spiceypy as spice
    return np.array([spice.str2et(t.strftime("%Y-%m-%dT%H:%M:%S.%f")) for t in times])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", help="inversion output directories with external_fields.csv")
    parser.add_argument("--cache", default=str(Path(__file__).resolve().parent / "output/ace_magswe_64s"))
    parser.add_argument("--pad-s", type=float, default=60.0, help="ACE averaging pad around each pass")
    parser.add_argument("--kernels", nargs="*", default=None)
    args = parser.parse_args()
    from run import default_kernels  # same kernel set as the inversion CLI
    lp9hz._load_kernels(args.kernels or default_kernels())
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    first = pd.read_csv(Path(args.runs[0]) / "external_fields.csv")
    starts = pd.to_datetime(first["start_utc"], utc=True)
    visits = sorted(set(starts.dt.floor("D")))
    # propagation is about an hour; fetch the visit day and its neighbours
    groups, current = [], [visits[0] - pd.Timedelta(days=1), visits[0] + pd.Timedelta(days=1)]
    for day in visits[1:]:
        if day - pd.Timedelta(days=1) <= current[1] + pd.Timedelta(days=1):
            current[1] = day + pd.Timedelta(days=1)
        else:
            groups.append(current)
            current = [day - pd.Timedelta(days=1), day + pd.Timedelta(days=1)]
    groups.append(current)
    cache = Path(args.cache)
    paths = [p for start, stop in groups for p in download_ace(start, stop, cache)]
    ace = pd.concat([read_ace(p) for p in paths], ignore_index=True).drop_duplicates("ACEepoch").sort_values("utc")
    ace = ace.dropna(subset=["B_gse_x", "B_gse_y", "B_gse_z", "pos_gse_x"]).reset_index(drop=True)
    et = utc_to_et(ace["utc"])
    # ballistic delay along X; fill missing SWEPAM speed by interpolation in time
    vx = ace["V_gse_x"].interpolate(limit=30, limit_direction="both").to_numpy()
    ace["dt_to_moon_s"] = (ace["pos_gse_x"].to_numpy() - moon_gse(et)[:, 0]) / -vx
    ace["utc_moon"] = ace["utc"] + pd.to_timedelta(ace["dt_to_moon_s"], unit="s")
    ace = ace.dropna(subset=["dt_to_moon_s"]).sort_values("utc_moon").reset_index(drop=True)

    for run in map(Path, args.runs):
        fields = pd.read_csv(run / "external_fields.csv")
        start = pd.to_datetime(fields["start_utc"], utc=True)
        stop = start + pd.to_timedelta(fields["duration_s"], unit="s")
        middle = start + (stop - start) / 2
        et_mid = utc_to_et(middle)
        import spiceypy as spice
        sel_to_ecl = np.stack([spice.pxform("IAU_MOON", "ECLIPJ2000", value) for value in et_mid])
        lp = np.einsum("nij,njk,nk->ni", gse_basis(et_mid), sel_to_ecl, fields[["bx_ext_nt", "by_ext_nt", "bz_ext_nt"]].to_numpy())
        moon = moon_gse(et_mid)
        rows = []
        for i in range(len(fields)):
            window = (ace["utc_moon"] >= start[i] - pd.Timedelta(seconds=args.pad_s)) & \
                     (ace["utc_moon"] <= stop[i] + pd.Timedelta(seconds=args.pad_s))
            sample = ace.loc[window, ["B_gse_x", "B_gse_y", "B_gse_z"]].to_numpy()
            mean = sample.mean(axis=0) if len(sample) else np.full(3, np.nan)
            spread = sample.std(axis=0) if len(sample) > 1 else np.full(3, np.nan)
            rows.append(dict(pass_id=fields["pass_id"][i], start_utc=start[i], median_altitude_km=fields["median_altitude_km"][i],
                             lp_bx_gse=lp[i, 0], lp_by_gse=lp[i, 1], lp_bz_gse=lp[i, 2],
                             ace_bx_gse=mean[0], ace_by_gse=mean[1], ace_bz_gse=mean[2],
                             ace_std_bx=spread[0], ace_std_by=spread[1], ace_std_bz=spread[2], ace_n=len(sample),
                             ace_delay_min=float(ace.loc[window, "dt_to_moon_s"].mean() / 60) if len(sample) else np.nan,
                             moon_x_re=moon[i, 0] / RE_KM, moon_rho_re=np.hypot(moon[i, 1], moon[i, 2]) / RE_KM))
        table = pd.DataFrame(rows)
        table["lp_b"] = np.linalg.norm(table[["lp_bx_gse", "lp_by_gse", "lp_bz_gse"]], axis=1)
        table["ace_b"] = np.linalg.norm(table[["ace_bx_gse", "ace_by_gse", "ace_bz_gse"]], axis=1)
        dot = np.sum(table[["lp_bx_gse", "lp_by_gse", "lp_bz_gse"]].to_numpy() * table[["ace_bx_gse", "ace_by_gse", "ace_bz_gse"]].to_numpy(), axis=1)
        table["angle_deg"] = np.rad2deg(np.arccos(np.clip(dot / (table["lp_b"] * table["ace_b"]), -1, 1)))
        # the Moon is downstream of Earth within ~30 RE of the Sun-Earth line: tail/sheath, not IMF
        table["moon_in_solar_wind"] = ~((table["moon_x_re"] < 0) & (table["moon_rho_re"] < 30))
        table.to_csv(run / "external_vs_ace.csv", index=False)
        good = table.dropna(subset=["ace_bx_gse"]).query("moon_in_solar_wind")
        stats = []
        for c in ("bx", "by", "bz"):
            x, y = good[f"ace_{c}_gse"].to_numpy(), good[f"lp_{c}_gse"].to_numpy()
            slope, intercept = np.polyfit(x, y, 1)
            stats.append(dict(component=c.upper() + "_GSE", n=len(x), correlation=np.corrcoef(x, y)[0, 1],
                              slope_lp_per_ace=slope, intercept_nt=intercept, rms_difference_nt=np.sqrt(np.mean((y - x) ** 2)),
                              ace_rms_nt=np.sqrt(np.mean(x ** 2))))
        x, y = good["ace_b"].to_numpy(), good["lp_b"].to_numpy()
        stats.append(dict(component="|B|", n=len(x), correlation=np.corrcoef(x, y)[0, 1],
                          slope_lp_per_ace=np.polyfit(x, y, 1)[0], intercept_nt=np.polyfit(x, y, 1)[1],
                          rms_difference_nt=np.sqrt(np.mean((y - x) ** 2)), ace_rms_nt=np.sqrt(np.mean(x ** 2)),
                          median_ratio_lp_over_ace=float(np.median(y / x)),
                          median_angle_deg=float(np.median(good["angle_deg"]))))
        stats = pd.DataFrame(stats)
        stats.to_csv(run / "external_vs_ace_stats.csv", index=False)
        print(f"\n== {run.name}: {len(table)} passes, {table['ace_n'].gt(0).sum()} with ACE, "
              f"{(~table['moon_in_solar_wind']).sum()} with the Moon in tail/sheath geometry")
        print(f"   propagation delay {table['ace_delay_min'].median():.0f} min median "
              f"({table['ace_delay_min'].min():.0f}-{table['ace_delay_min'].max():.0f})")
        print(stats.round(3).to_string(index=False))

        fig, axes = plt.subplots(1, 4, figsize=(17, 4.3), constrained_layout=True)
        for k, (ax, key, label) in enumerate(zip(axes, ("bx", "by", "bz", None), ("Bx GSE", "By GSE", "Bz GSE", "|B|"))):
            xs = good[f"ace_{key}_gse"] if key else good["ace_b"]
            ys = good[f"lp_{key}_gse"] if key else good["lp_b"]
            err = good[f"ace_std_{key}"] if key else None
            ax.errorbar(xs, ys, xerr=err, fmt="none", alpha=0.4, elinewidth=0.5, ecolor="0.5")
            sc = ax.scatter(xs, ys, c=good["median_altitude_km"], s=12, cmap="viridis", zorder=3)
            lim = np.nanmax(np.abs(np.r_[xs, ys])) * 1.1
            ax.plot([-lim, lim], [-lim, lim], "k--", lw=0.8)
            ax.set_xlim(-lim if key else 0, lim)
            ax.set_ylim(-lim if key else 0, lim)
            row = stats.iloc[k]
            ax.set_title(f"{label}: r={row['correlation']:.2f}, slope={row['slope_lp_per_ace']:.2f}")
            ax.set_xlabel("ACE propagated to Moon (nT)")
            ax.set_aspect("equal")
        axes[0].set_ylabel("LP fitted external field (nT)")
        fig.colorbar(sc, ax=axes, label="pass altitude (km)", shrink=0.8)
        fig.suptitle(f"{run.name}: per-pass uniform external field vs ACE (solar-wind geometry only)")
        fig.savefig(run / "external_vs_ace.png", dpi=140)
        plt.close(fig)

        fig, axes = plt.subplots(3, 1, figsize=(14, 7), sharex=True, constrained_layout=True)
        index = np.arange(len(table))
        for ax, key in zip(axes, ("bx", "by", "bz")):
            ax.plot(index, table[f"ace_{key}_gse"], "o-", ms=3, label="ACE at Moon")
            ax.plot(index, table[f"lp_{key}_gse"], "s-", ms=3, label="LP external field")
            ax.set_ylabel(f"{key.upper()} GSE (nT)")
            for boundary in np.flatnonzero(np.diff(table["start_utc"].dt.floor("D").astype("int64")) > 86400e9 * 2):
                ax.axvline(boundary + 0.5, color="0.8", lw=0.8)
        axes[0].legend()
        axes[-1].set_xlabel("pass (chronological; grey lines separate visits)")
        fig.savefig(run / "external_vs_ace_passes.png", dpi=140)
        plt.close(fig)


if __name__ == "__main__":
    main()
