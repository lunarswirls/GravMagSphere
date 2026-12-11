"""Native-rate Lunar Prospector MAG ingestion from the pseudocalibrated archive.

The ``lp_pcal_mag-9hz`` products carry the field in the sun-referenced despun
spacecraft frame (SCD: z spin axis, x sunward in the spin plane) and no
positions. This module reads them without a CDF library (the PDS4 labels give
every array's byte offset), removes spin-synchronous residuals with a
one-spin centred boxcar, rotates SCD to selenographic (IAU_MOON, matching the
archive SEL convention) with the orbit-average spin axis and SPICE, and
selects nightside/wake samples inside a padded region.

Pseudocalibration is empirical and validated only against 5-s averages; the
archived spin axis is orbit-averaged with roughly one degree uncertainty.
See docs/lp9hz_gradient.md for the full set of assumptions.
"""

from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd

LP_NAIF_ID = "-25"
MOON_RADIUS_KM = 1737.4
# Bit 18 (sun pulse estimated) affects ~40% of samples and only the spin-phase
# source; bit 23 marks the leap second, which TT2000 represents exactly.
ALLOWED_QUALITY_BITS = (18, 23)
PDS_TYPES = {"SignedMSB8": ">i8", "SignedMSB4": ">i4", "SignedMSB2": ">i2", "UnsignedMSB4": ">u4",
             "UnsignedMSB2": ">u2", "UnsignedByte": "u1", "IEEE754MSBSingle": ">f4",
             "IEEE754MSBDouble": ">f8"}
FILL_THRESHOLD = -1e30


def reject_mask(allowed_bits=ALLOWED_QUALITY_BITS):
    """quality_flags bitmask of conditions that reject a sample."""
    mask = 0xFFFFFFFF
    for bit in allowed_bits:
        mask &= ~(1 << int(bit))
    return np.uint32(mask)


def read_pds4_arrays(cdf_path, names=None):
    """Memory-map the arrays described by the product's PDS4 label.

    Return {name: numpy.memmap}; nothing is read until a slice is accessed.
    """
    cdf_path = Path(cdf_path)
    label = cdf_path.with_suffix(".xml")
    root = ET.parse(label).getroot()
    namespace = root.tag.split("}")[0] + "}"
    arrays = {}
    for node in root.iter():
        if not node.tag.endswith(("Array_1D", "Array_2D", "Array_3D")):
            continue
        name = node.find(namespace + "name").text.strip()
        if names is not None and name not in names:
            continue
        data_type = node.find(f".//{namespace}data_type").text.strip()
        if data_type not in PDS_TYPES:
            raise ValueError(f"{label.name}: unsupported PDS4 type {data_type} for {name}")
        shape = tuple(int(axis.find(namespace + "elements").text) for axis in node.findall(namespace + "Axis_Array"))
        offset = int(node.find(namespace + "offset").text)
        arrays[name] = np.memmap(cdf_path, dtype=PDS_TYPES[data_type], mode="r", offset=offset, shape=shape)
    if names is not None and set(names) - set(arrays):
        raise ValueError(f"{label.name}: missing arrays {sorted(set(names) - set(arrays))}")
    return arrays


def read_lp_attitude(paths):
    """Read PDS3 LP orbit-average attitude tables (UTC, rpm, longitude, latitude).

    Monthly tables are cumulative; duplicate epochs keep the latest file's value.
    The returned angles are in the frame named by ``attrs['attitude_frame']`` only
    after validation chooses it; see ``spin_axis_unit_vectors``.
    """
    if isinstance(paths, (str, Path)):
        paths = [paths]
    frames = []
    for path in paths:
        table = pd.read_csv(path, header=None, names=["utc", "spin_rate_rpm", "longitude_deg", "latitude_deg"],
                            skipinitialspace=True)
        frames.append(table)
    table = pd.concat(frames, ignore_index=True)
    table["utc"] = pd.to_datetime(table["utc"], utc=True, errors="raise").astype("datetime64[ns, UTC]")
    table = table.drop_duplicates("utc", keep="last").sort_values("utc").reset_index(drop=True)
    values = table[["spin_rate_rpm", "longitude_deg", "latitude_deg"]].to_numpy(float)
    if not np.isfinite(values).all() or np.any(np.abs(values[:, 2]) > 90):
        raise ValueError("attitude requires finite angles and |latitude| <= 90")
    return table


def default_attitude_paths(directory):
    """All monthly ATTITUDE.TAB files below an LP attitude volume's DATA directory."""
    paths = sorted(Path(directory).expanduser().glob("**/ATTITUDE.TAB"))
    if not paths:
        raise FileNotFoundError(f"no ATTITUDE.TAB below {directory}")
    return paths


def _load_kernels(kernels):
    import spiceypy as spice
    loaded = {str(Path(spice.kdata(i, "ALL")[0]).resolve()) for i in range(spice.ktotal("ALL"))}
    for path in kernels:
        path = str(Path(path).expanduser().resolve())
        if path not in loaded:
            spice.furnsh(path)


def tt2000_to_et(epoch_ns):
    """TT2000 nanoseconds to SPICE ephemeris time (TDB seconds past J2000).

    TT2000 counts TT from J2000, so only the periodic TDB-TT term (<2 ms) differs.
    """
    import spiceypy as spice
    tt = np.asarray(epoch_ns, dtype=np.float64) / 1e9
    if not len(tt):
        return tt
    anchor = float(np.median(tt))
    return tt + (spice.unitim(anchor, "TT", "TDB") - anchor)


def lp_positions_sel(et):
    """Lunar Prospector positions in IAU_MOON (archive SEL convention), km."""
    import spiceypy as spice
    et = np.atleast_1d(np.asarray(et, float))
    return np.asarray(spice.spkpos(LP_NAIF_ID, et, "IAU_MOON", "NONE", "MOON")[0]).reshape(-1, 3)


def sun_ecliptic_unit(et):
    import spiceypy as spice
    et = np.atleast_1d(np.asarray(et, float))
    sun = np.asarray(spice.spkpos("SUN", et, "ECLIPJ2000", "NONE", "MOON")[0]).reshape(-1, 3)
    return sun / np.linalg.norm(sun, axis=1)[:, None]


def _pxform_many(source, target, et):
    import spiceypy as spice
    return np.stack([spice.pxform(source, target, value) for value in np.atleast_1d(et)])


def spin_axis_unit_vectors(longitude_deg, latitude_deg, et, *, attitude_frame="ECLIPJ2000"):
    """Spin axis unit vectors in ECLIPJ2000 from archived longitude/latitude."""
    lon, lat = np.deg2rad(longitude_deg), np.deg2rad(latitude_deg)
    axis = np.column_stack((np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)))
    if attitude_frame == "ECLIPJ2000":
        return axis
    if attitude_frame == "J2000":
        # inertial-to-inertial rotation is time independent
        return axis @ _pxform_many("J2000", "ECLIPJ2000", np.atleast_1d(et)[:1])[0].T
    raise ValueError("attitude_frame must be ECLIPJ2000 or J2000")


def scd_to_sel_rotation(et, spin_axis_ecl):
    """(n,3,3) matrices mapping SCD vectors to IAU_MOON (SEL) vectors."""
    sun = sun_ecliptic_unit(et)
    z = np.asarray(spin_axis_ecl, float)
    x = sun - np.sum(sun * z, axis=1)[:, None] * z
    norm = np.linalg.norm(x, axis=1)
    x /= np.where(norm > 1e-8, norm, np.nan)[:, None]
    y = np.cross(z, x)
    scd_to_ecl = np.stack((x, y, z), axis=2)
    ecl_to_sel = _pxform_many("ECLIPJ2000", "IAU_MOON", et)
    return ecl_to_sel @ scd_to_ecl


def sse_basis(et):
    """Rows: SSE x (sunward), y (ecliptic north x sun), z, in ECLIPJ2000."""
    x = sun_ecliptic_unit(et)
    y = np.cross(np.array([0.0, 0.0, 1.0]), x)
    y /= np.linalg.norm(y, axis=1)[:, None]
    return np.stack((x, y, np.cross(x, y)), axis=1)


def sel_positions_to_sse(et, position_sel):
    sel_to_ecl = _pxform_many("IAU_MOON", "ECLIPJ2000", et)
    ecl = np.einsum("nij,nj->ni", sel_to_ecl, position_sel)
    return np.einsum("nij,nj->ni", sse_basis(et), ecl)


def wake_cone(position_sse, *, terminator_margin_deg=15.0, aberration_deg=4.0, aberration_sign=-1):
    """Nightside cone selection matching moonbroom ``select_wake_from_nightside``.

    Solar zenith angle >= 90 + margin from the Moon centre and a positive
    downstream coordinate along the aberrated anti-sunward axis.
    """
    position = np.asarray(position_sse, float)
    distance = np.linalg.norm(position, axis=1)
    angle = np.deg2rad(aberration_sign * aberration_deg)
    axis = np.array([-np.cos(angle), -np.sin(angle), 0.0])
    downstream = position @ axis
    cosine = position[:, 0] / distance
    return (downstream > 0) & (cosine <= np.cos(np.deg2rad(90 + terminator_margin_deg)))


def _lat_lon_alt(position, radius_km):
    radius = np.linalg.norm(position, axis=1)
    lat = np.rad2deg(np.arcsin(position[:, 2] / radius))
    lon = np.rad2deg(np.arctan2(position[:, 1], position[:, 0])) % 360
    return lat, lon, radius - radius_km


def _in_bounds(lat, lon, bounds):
    west, south, east, north = map(float, bounds)
    span = (east - west) % 360 or 360
    return (lat >= south) & (lat <= north) & (((lon - west) % 360) <= span)


def spin_boxcar(epoch_ns, field, valid, spin_period_s, grid_ns, *, min_coverage=0.9, cadence_hz=9.0,
                return_detrended=False):
    """Centred one-spin boxcar of valid samples evaluated at ``grid_ns``.

    Returns mean field (n,3), sample count, coverage fraction and the RMS of
    within-window departures (a Brms analogue, nT); with return_detrended, also
    the within-window vector RMS about a straight line in time. The window is
    one local spin period so spin-synchronous offsets and harmonics cancel.
    """
    epoch_ns = np.asarray(epoch_ns, np.int64)
    good = valid & np.isfinite(field).all(axis=1) & (field > FILL_THRESHOLD).all(axis=1)
    times = epoch_ns[good]
    values = np.asarray(field, float)[good]
    period = np.asarray(spin_period_s, float)[good]
    count = np.zeros(len(grid_ns), int)
    if not len(times):
        empty = np.full((len(grid_ns), 3), np.nan)
        result = (empty, count, np.zeros(len(grid_ns)), np.full(len(grid_ns), np.nan))
        return result + (np.full(len(grid_ns), np.nan),) if return_detrended else result
    cumulative = np.vstack((np.zeros(3), np.cumsum(values, axis=0)))
    squares = np.concatenate(([0.0], np.cumsum(np.sum(values**2, axis=1))))
    nearest = np.clip(np.searchsorted(times, grid_ns), 0, len(times) - 1)
    window = np.where(np.isfinite(period[nearest]) & (period[nearest] > 0), period[nearest], 5.0)
    half = (window * 5e8).astype(np.int64)
    start = np.searchsorted(times, grid_ns - half, side="left")
    stop = np.searchsorted(times, grid_ns + half, side="left")
    count = stop - start
    safe = np.maximum(count, 1)
    mean = (cumulative[stop] - cumulative[start]) / safe[:, None]
    variance = (squares[stop] - squares[start]) / safe - np.sum(mean**2, axis=1)
    coverage = count / (window * cadence_hz)
    ok = coverage >= min_coverage
    mean[~ok] = np.nan
    rms = np.sqrt(np.maximum(variance, 0))
    rms[~ok] = np.nan
    if not return_detrended:
        return mean, count, coverage, rms
    # Within-window RMS about a straight line in time. Over one spin (~8 km along
    # track) the crustal field is close to linear, so this isolates external
    # fluctuations and noise from the crustal gradient that inflates the plain RMS.
    t = (times - times[0]) / 1e9
    sums = {name: np.concatenate((np.zeros((1,) + v.shape[1:]), np.cumsum(v, axis=0)))
            for name, v in (("t", t), ("tt", t * t), ("tx", t[:, None] * values))}
    n = count.astype(float)
    s_t, s_tt = sums["t"][stop] - sums["t"][start], sums["tt"][stop] - sums["tt"][start]
    s_x = cumulative[stop] - cumulative[start]
    s_tx = sums["tx"][stop] - sums["tx"][start]
    s_xx = squares[stop] - squares[start]
    determinant = n * s_tt - s_t**2
    safe_det = np.where(np.abs(determinant) > 1e-12, determinant, np.nan)
    explained = (s_tt[:, None] * s_x**2 - 2 * s_t[:, None] * s_x * s_tx + n[:, None] * s_tx**2) / safe_det[:, None]
    residual = s_xx - np.sum(explained, axis=1)
    detrended = np.sqrt(np.maximum(residual, 0) / np.maximum(n, 1))
    detrended[~ok] = np.nan
    return mean, count, coverage, rms, detrended


def _contiguous_slices(mask):
    edges = np.flatnonzero(np.diff(np.r_[0, mask.astype(np.int8), 0]))
    return list(zip(edges[::2], edges[1::2]))


_WORKER = {}


def _init_worker(kernels, attitude):
    _load_kernels(kernels)
    _WORKER["attitude"] = attitude


def preprocess_day(path, *, bounds, attitude=None, kernels=None, padding_deg=1.0, altitude_range_km=(0.0, 200.0),
                   cadence_s=1.0, coarse_step_s=20.0, attitude_frame="ECLIPJ2000", max_attitude_age_s=172800.0,
                   allowed_quality_bits=ALLOWED_QUALITY_BITS, min_coverage=0.9, wake=True,
                   terminator_margin_deg=15.0, radius_km=MOON_RADIUS_KM):
    """Return selected spin-averaged SEL samples for one daily 9 Hz product.

    A coarse SPICE pass finds intervals inside the padded region, altitude
    range and nightside cone before any field arrays are read.
    """
    if kernels is not None:
        _load_kernels(kernels)
    attitude = _WORKER.get("attitude") if attitude is None else attitude
    if attitude is None:
        raise ValueError("attitude table is required")
    path = Path(path)
    arrays = read_pds4_arrays(path, ["Epoch", "B_SCD", "spin_period", "calibration_valid", "quality_flags"])
    epoch = np.asarray(arrays["Epoch"], np.int64)
    if not len(epoch):
        return pd.DataFrame()
    if np.any(np.diff(epoch) <= 0):
        order = np.argsort(epoch, kind="stable")
        if np.any(np.diff(epoch[order]) == 0):
            raise ValueError(f"{path.name}: duplicate Epoch values")
    else:
        order = None
    step_ns = int(coarse_step_s * 1e9)
    coarse = np.arange(epoch.min() // step_ns * step_ns, epoch.max() + step_ns, step_ns)
    coarse_et = tt2000_to_et(coarse)
    try:
        coarse_pos = lp_positions_sel(coarse_et)
    except Exception:  # outside ephemeris coverage
        return pd.DataFrame()
    lat, lon, alt = _lat_lon_alt(coarse_pos, radius_km)
    west, south, east, north = map(float, bounds)
    padded = (west - padding_deg, max(-90, south - padding_deg), east + padding_deg, min(90, north + padding_deg))
    keep = _in_bounds(lat, lon, padded) & (alt >= altitude_range_km[0] - 5) & (alt <= altitude_range_km[1] + 5)
    if wake:
        # coarse cone with a relaxed margin; the exact cut is applied per sample
        keep &= wake_cone(sel_positions_to_sse(coarse_et, coarse_pos), terminator_margin_deg=max(0.0, terminator_margin_deg - 5))
    if not keep.any():
        return pd.DataFrame()
    keep = np.convolve(keep, np.ones(3), mode="same") > 0  # one coarse step either side
    cadence_ns = int(round(cadence_s * 1e9))
    reject = reject_mask(allowed_quality_bits)
    rows = []
    for a, b in _contiguous_slices(keep):
        t0, t1 = coarse[a] - step_ns, coarse[b - 1] + step_ns
        if order is None:
            lo, hi = np.searchsorted(epoch, [t0 - 6_000_000_000, t1 + 6_000_000_000])
            index = slice(lo, hi)
        else:
            index = order[(epoch[order] >= t0 - 6e9) & (epoch[order] <= t1 + 6e9)]
        times = epoch[index]
        if len(times) < 10:
            continue
        field = np.asarray(arrays["B_SCD"][index], float)
        quality = np.asarray(arrays["quality_flags"][index])
        valid = (np.asarray(arrays["calibration_valid"][index]) == 1) & ((quality & reject) == 0)
        grid = np.arange(-(-t0 // cadence_ns) * cadence_ns, t1 + 1, cadence_ns)
        mean, count, coverage, rms, detrended = spin_boxcar(
            times, field, valid, np.asarray(arrays["spin_period"][index], float), grid, min_coverage=min_coverage,
            return_detrended=True)
        ok = np.isfinite(mean).all(axis=1)
        if not ok.any():
            continue
        grid, mean, count, rms, detrended = grid[ok], mean[ok], count[ok], rms[ok], detrended[ok]
        et = tt2000_to_et(grid)
        position = lp_positions_sel(et)
        lat, lon, alt = _lat_lon_alt(position, radius_km)
        select = _in_bounds(lat, lon, padded) & (alt >= altitude_range_km[0]) & (alt <= altitude_range_km[1])
        position_sse = sel_positions_to_sse(et, position)
        in_wake = wake_cone(position_sse, terminator_margin_deg=terminator_margin_deg)
        # solar zenith angle of the spacecraft position seen from the Moon's centre (90 = terminator)
        sza = np.rad2deg(np.arccos(np.clip(position_sse[:, 0] / np.linalg.norm(position_sse, axis=1), -1, 1)))
        if wake:
            select &= in_wake
        if not select.any():
            continue
        grid, mean, count, rms, detrended, et, position, in_wake, sza = (
            v[select] for v in (grid, mean, count, rms, detrended, et, position, in_wake, sza))
        # approximate UTC (within one leap second) is sufficient to match hours-long attitude rows;
        # exact UTC strings are produced later with SPICE
        utc = pd.Series(pd.Timestamp("2000-01-01T11:58:55.816", tz="UTC") + pd.to_timedelta(grid, unit="ns"))
        matched = pd.merge_asof(pd.DataFrame({"utc": utc}),
                                attitude.rename(columns={"utc": "attitude_utc"}),
                                left_on="utc", right_on="attitude_utc", direction="backward",
                                tolerance=pd.Timedelta(seconds=max_attitude_age_s))
        axis_ok = matched["longitude_deg"].notna().to_numpy()
        if not axis_ok.any():
            continue
        axis = spin_axis_unit_vectors(matched["longitude_deg"].to_numpy(float), matched["latitude_deg"].to_numpy(float),
                                      et, attitude_frame=attitude_frame)
        rotation = scd_to_sel_rotation(et, axis)
        field_sel = np.einsum("nij,nj->ni", rotation, mean)
        ok = axis_ok & np.isfinite(field_sel).all(axis=1)
        lat, lon, alt = _lat_lon_alt(position, radius_km)
        rows.append(pd.DataFrame({
            "tt2000_ns": grid[ok], "et": et[ok], "source_file": path.name,
            "x_km": position[ok, 0], "y_km": position[ok, 1], "z_km": position[ok, 2],
            "lat_deg": lat[ok], "lon_deg": lon[ok], "altitude_km": alt[ok],
            "bx_nt": field_sel[ok, 0], "by_nt": field_sel[ok, 1], "bz_nt": field_sel[ok, 2],
            "brms_nt": rms[ok], "brms_detrended_nt": detrended[ok], "n_samples": count[ok],
            "in_wake": in_wake[ok], "sza_deg": sza[ok],
            "spin_axis_age_s": (matched["utc"] - matched["attitude_utc"]).dt.total_seconds().to_numpy()[ok],
            "spin_rate_rpm": matched["spin_rate_rpm"].to_numpy(float)[ok],
        }))
    if not rows:
        return pd.DataFrame()
    return pd.concat(rows, ignore_index=True).drop_duplicates("tt2000_ns").sort_values("tt2000_ns", ignore_index=True)


def _utc_from_tt2000(values):
    """TT2000 to UTC strings via SPICE (handles the 1998 leap second)."""
    import spiceypy as spice
    return [spice.et2utc(float(et), "ISOC", 3) for et in tt2000_to_et(values)]


def assign_passes(table, *, max_gap_s=60.0):
    """Label contiguous orbit segments; a gap > max_gap_s starts a new pass."""
    seconds = table["tt2000_ns"].to_numpy(np.int64) / 1e9
    new = np.r_[True, np.diff(seconds) > max_gap_s]
    return np.cumsum(new) - 1


def find_9hz_products(directory, *, start=None, stop=None):
    import re
    pattern = re.compile(r"^lp_pcal_mag-9hz_(\d{8})_v\d+\.cdf$")
    # skip AppleDouble '._' sidecars that macOS writes on non-HFS volumes
    files = sorted(p for p in Path(directory).expanduser().glob("**/lp_pcal_mag-9hz_*_v*.cdf") if pattern.match(p.name))
    selected = []
    for path in files:
        day = pd.Timestamp(pattern.match(path.name).group(1), tz="UTC")
        if (start is None or day >= pd.Timestamp(start, tz="UTC").floor("D")) and (stop is None or day < pd.Timestamp(stop, tz="UTC")):
            selected.append(path)
    if not selected:
        raise FileNotFoundError(f"no lp_pcal_mag-9hz products in {directory}")
    return selected


def build_regional_9hz_dataset(directory, output, *, bounds, attitude_dir, kernels, start=None, stop=None,
                               workers=8, sigma_nt=1.0, **options):
    """Scan the whole archive (or a date range) and save one regional dataset.

    Writes ``output`` (CSV) and ``output.with_suffix('.json')`` with the
    selection, kernel and input hashes. Returns the observation dictionary.
    """
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    files = find_9hz_products(directory, start=start, stop=stop)
    attitude = read_lp_attitude(default_attitude_paths(attitude_dir))
    kernels = [str(Path(k).expanduser().resolve()) for k in kernels]
    worker_options = dict(bounds=tuple(bounds), **options)
    tables = []
    if workers > 1:
        with ProcessPoolExecutor(workers, initializer=_init_worker, initargs=(kernels, attitude)) as pool:
            for table in pool.map(_day_task, [(str(f), worker_options) for f in files], chunksize=1):
                tables.append(table)
    else:
        _init_worker(kernels, attitude)
        tables = [_day_task((str(f), worker_options)) for f in files]
    tables = [t for t in tables if len(t)]
    if not tables:
        raise ValueError("no samples selected; check bounds, altitude range and wake selection")
    table = pd.concat(tables, ignore_index=True).sort_values("tt2000_ns", ignore_index=True)
    _load_kernels(kernels)
    table["utc"] = _utc_from_tt2000(table["tt2000_ns"].to_numpy())
    table["pass_id"] = assign_passes(table)
    table["source_row"] = np.arange(len(table))
    table.to_csv(output, index=False)
    metadata = dict(
        product="lp_pcal_mag-9hz (pseudocalibrated, empirical; native fluctuations unvalidated)",
        directory=str(Path(directory).resolve()), n_files=len(files), n_files_with_samples=len(tables),
        n_samples=int(len(table)), n_passes=int(table["pass_id"].nunique()), bounds=list(bounds),
        attitude_dir=str(Path(attitude_dir).resolve()), kernels=kernels, start=start, stop=stop,
        frame="IAU_MOON (archive SEL convention)", spin_filter="centred one-spin boxcar of valid samples",
        sigma_nt=sigma_nt, sigma_is_assumed=True,
        options={k: (list(v) if isinstance(v, tuple) else v) for k, v in options.items()},
        code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    output.with_suffix(".json").write_text(json.dumps(metadata, indent=2, default=str) + "\n")
    return load_regional_9hz_dataset(output, sigma_nt=sigma_nt)


def _day_task(arguments):
    path, options = arguments
    return preprocess_day(path, **options)


def load_regional_9hz_dataset(path, *, sigma_nt=1.0, radius_km=MOON_RADIUS_KM):
    """Load a saved regional dataset as an orbital observation dictionary."""
    table = pd.read_csv(path)
    if table.empty:
        raise ValueError(f"{path}: no samples")
    return {"xyz_km": table[["x_km", "y_km", "z_km"]].to_numpy(float),
            "field_nt": table[["bx_nt", "by_nt", "bz_nt"]].to_numpy(float),
            "sigma_nt": np.full((len(table), 3), float(sigma_nt)),
            "radius_km": float(radius_km), "frame": "SEL", "table": table,
            "track_ids": table["pass_id"].to_numpy()}
