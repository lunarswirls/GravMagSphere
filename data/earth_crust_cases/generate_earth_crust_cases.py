from pathlib import Path
import math
import csv


output_dir = Path(__file__).resolve().parent
earth_radius_km = 6371.2
mayhew_thickness_km = 40.0
# The .in format disallows negative depths. Shift the solver datum so the
# midpoint of each 40 km cell is at Earth's surface.
mayhew_radius_km = earth_radius_km + mayhew_thickness_km / 2


def local_geophysical_to_global_angles(lat_deg, lon_deg, inc_local_deg, dec_local_deg):
    lat = math.radians(lat_deg)
    lon = math.radians(lon_deg)
    inc = math.radians(inc_local_deg)
    dec = math.radians(dec_local_deg)

    north = math.cos(inc) * math.cos(dec)
    east = math.cos(inc) * math.sin(dec)
    down = math.sin(inc)

    east_axis = (-math.sin(lon), math.cos(lon), 0.0)
    north_axis = (
        -math.sin(lat) * math.cos(lon),
        -math.sin(lat) * math.sin(lon),
        math.cos(lat),
    )
    up_axis = (
        math.cos(lat) * math.cos(lon),
        math.cos(lat) * math.sin(lon),
        math.sin(lat),
    )

    mx = north * north_axis[0] + east * east_axis[0] - down * up_axis[0]
    my = north * north_axis[1] + east * east_axis[1] - down * up_axis[1]
    mz = north * north_axis[2] + east * east_axis[2] - down * up_axis[2]

    inc_global_deg = math.degrees(math.atan2(mz, math.hypot(mx, my)))
    dec_global_deg = math.degrees(math.atan2(my, mx))
    return inc_global_deg, dec_global_deg


def great_circle_distance_km(lat1_deg, lon1_deg, lat2_deg, lon2_deg):
    lat1 = math.radians(lat1_deg)
    lat2 = math.radians(lat2_deg)
    dlat = lat2 - lat1
    dlon = math.radians(lon2_deg - lon1_deg)
    hav = math.sin(0.5 * dlat) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(0.5 * dlon) ** 2
    return 2.0 * earth_radius_km * math.asin(min(1.0, math.sqrt(hav)))


def write_case(path, bodies, grid):
    precision = grid.get("precision", 6)
    amplitude_precision = grid.get("amplitude_precision", 9)
    with path.open("w") as handle:
        for index, body in enumerate(bodies, start=1):
            handle.write(f"{body['title']} source {index}\n")
            handle.write(
                f"{grid['lat0']:.6f} {grid['lon0']:.6f} "
                f"{grid['dlat']:.6f} {grid['dlon']:.6f} {grid['elevation_km']:.6f} "
                f"{grid['nlat']} {grid['nlon']}\n"
            )
            handle.write("1 1 1 1\n")
            handle.write("0.1 1.50 -2.0 2.0 0.080\n")
            handle.write(
                f"2 1 {body['magnetization_apm']:.{amplitude_precision}e} "
                f"{body['inc_global_deg']:.{precision}f} {body['dec_global_deg']:.{precision}f}\n"
            )
            handle.write("0 1 1 0.0 0.0\n")
            handle.write(
                f"{body['lat_max']:.{precision}f} {body['lat_min']:.{precision}f} "
                f"{body['lon_max']:.{precision}f} {body['lon_min']:.{precision}f} "
                f"{body['depth_top_km']:.6f} {body['depth_bottom_km']:.6f}\n\n"
            )


def build_bangui_case():
    config = {
        "center_lat_deg": 4.37,
        "center_lon_deg": 18.56,
        "radius_km": 400.0,
        "spacing_deg": 0.5,
        "depth_top_km": 3.0,
        "depth_bottom_km": 7.5,
        "magnetization_apm": 10.0,
        "inc_local_deg": 25.0,
        "dec_local_deg": -18.0,
    }
    grid = {
        "lat0": -5.0,
        "lon0": 8.0,
        "dlat": 0.25,
        "dlon": 0.25,
        "elevation_km": 4.0,
        "nlat": 81,
        "nlon": 89,
    }
    bodies = []
    half = 0.5 * config["spacing_deg"]
    for ilat in range(41):
        lat = -5.0 + ilat * config["spacing_deg"]
        for ilon in range(45):
            lon = 8.0 + ilon * config["spacing_deg"]
            distance_km = great_circle_distance_km(
                lat,
                lon,
                config["center_lat_deg"],
                config["center_lon_deg"],
            )
            if distance_km > config["radius_km"]:
                continue
            inc_global_deg, dec_global_deg = local_geophysical_to_global_angles(
                lat,
                lon,
                config["inc_local_deg"],
                config["dec_local_deg"],
            )
            bodies.append(
                {
                    "title": "bangui published disc proxy",
                    "lat_max": lat + half,
                    "lat_min": lat - half,
                    "lon_max": lon + half,
                    "lon_min": lon - half,
                    "depth_top_km": config["depth_top_km"],
                    "depth_bottom_km": config["depth_bottom_km"],
                    "magnetization_apm": config["magnetization_apm"],
                    "inc_global_deg": inc_global_deg,
                    "dec_global_deg": dec_global_deg,
                }
            )
    return bodies, grid


def build_meyer_case():
    """Encode the regional CRST-D-07-11 block moments for one dipole per cell."""
    grid = {
        "lat0": 10.0,
        "lon0": -140.0,
        "dlat": 1.0,
        "dlon": 1.0,
        "elevation_km": 400.0,
        "nlat": 41,
        "nlon": 81,
        "precision": 12,
        "amplitude_precision": 15,
    }
    bodies = []
    with (output_dir / "meyer" / "block_moments.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            lat, lon = float(row["lat_deg"]), float(row["lon_deg"])
            top, base = float(row["top_km"]), float(row["base_km"])
            mx, my, mz = (float(row[key]) for key in ("mx_am2", "my_am2", "mz_am2"))
            # The paper uses spherical sector volumes. Divide its exact moment
            # by the solver's midpoint volume to preserve that moment on readback.
            radius_m = (earth_radius_km - (top + base) / 2) * 1000
            volume = (radius_m**2 * math.cos(math.radians(lat))
                      * math.radians(2)**2 * (base - top) * 1000)
            bodies.append({
                "title": f"Meyer CRST-D-07-11 class {row['crust_type']} M{row['M_index']}",
                "lat_max": lat + 1,
                "lat_min": lat - 1,
                "lon_max": lon + 1,
                "lon_min": lon - 1,
                "depth_top_km": top,
                "depth_bottom_km": base,
                "magnetization_apm": math.hypot(mx, my, mz) / volume,
                "inc_global_deg": math.degrees(math.atan2(mz, math.hypot(mx, my))),
                "dec_global_deg": math.degrees(math.atan2(my, mx)),
            })
    if len(bodies) != 956:
        raise ValueError(f"Expected 956 magnetized Meyer blocks, got {len(bodies)}")
    return bodies, grid


def build_north_america_case():
    """Encode the Table 1 contrasts as one surface dipole per defined site."""
    grid = {
        "lat0": 10.0,
        "lon0": -175.0,
        "dlat": 2.0,
        "dlon": 2.0,
        "elevation_km": 400.0 - mayhew_thickness_km / 2,
        "nlat": 36,
        "nlon": 66,
        "precision": 12,
    }
    bodies = []
    half_lat = math.degrees(50.0 / earth_radius_km)
    with (output_dir / "mayhew" / "table1.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            contrast = float(row["delta_m_tenths_apm"])
            if contrast == 999:
                continue
            lat, lon = float(row["lat_deg"]), float(row["lon_deg"])
            # Preserve the 100 x 100 km area under the solver's midpoint rule.
            half_lon = half_lat / math.cos(math.radians(lat))
            inc, dec = local_geophysical_to_global_angles(
                lat, lon, float(row["igrf3_inc_deg"]), float(row["igrf3_dec_deg"])
            )
            bodies.append({
                "title": f"Mayhew Table 1 i={row['i']} j={row['j']} {row['review']} R={mayhew_radius_km} km",
                "lat_max": lat + half_lat,
                "lat_min": lat - half_lat,
                "lon_max": lon + half_lon,
                "lon_min": lon - half_lon,
                "depth_top_km": 0.0,
                "depth_bottom_km": mayhew_thickness_km,
                "magnetization_apm": contrast / 10,
                "inc_global_deg": inc,
                "dec_global_deg": dec,
            })
    if len(bodies) != 1460:
        raise ValueError(f"Expected 1460 defined Mayhew sites, got {len(bodies)}")
    return bodies, grid


def main():
    cases = {
        "bangui/bangui_equivalent_dipoles.in": build_bangui_case,
        "meyer/meyer_north_central_america_reconstruction.in": build_meyer_case,
        "mayhew/mayhew_north_america_equivalent_layer.in": build_north_america_case,
    }
    for filename, build in cases.items():
        path = output_dir / filename
        (path.parent / "output").mkdir(parents=True, exist_ok=True)
        bodies, grid = build()
        write_case(path, bodies, grid)
        print(f"wrote {filename}: {len(bodies)} sources")


if __name__ == "__main__":
    main()
