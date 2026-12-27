"""Check normalized solvers at degree 600 or audit the finite-source Schmidt sweep."""
import argparse
import csv
import subprocess
import tempfile
import os
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root))
sys.path.insert(0, str(root/"src"))
sys.path.insert(0, str(root/"tests"))
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import numpy as np
from gravmagpy.sphere import _solver_arguments
from gravmagpy.utils.fortran import fortran_source_dir, _GRID_SOURCES


def check_normalizations():
    import hashlib,json
    from time import perf_counter
    from gravmagpy import block,sphere_model,run_sphere_model,spherical_to_cartesian,build_fortran
    from native_support import native_library
    library=native_library()
    records=[]
    degree=600
    rng=np.random.default_rng(19102026+degree)
    coefficients=rng.uniform(-1,1,size=degree*(degree+2))
    for normalization in (2,3):
        recovered=np.empty_like(coefficients);statistics=np.zeros(3)
        start=perf_counter()
        library.normalized_roundtrip_probe(degree,degree+1,2048,1.,normalization,coefficients,recovered,statistics)
        assert statistics[1]<2e-9 and statistics[2]<2e-10,statistics
        records.append({'normalization':normalization,'check':'full_bandwidth_vector_projection','degree':degree,'relative_l2':float(statistics[2]),'scaled_max':float(statistics[1]),'elapsed_s':perf_counter()-start})
        for kind,material in [('magnetic',{'magnetization_a_m':[1,-2,3]}),('gravity',{'density_kg_m3':400})]:
            source=block([6,8],[-60,-58],[2,8],**material)
            altitude=60*1737.4/degree
            model=sphere_model([source],latitude_deg=7+.3*np.arange(-2,3),longitude_deg=-59+.3*np.arange(-2,3),altitude_km=altitude)
            options={'normalization':normalization,'lmax':degree,'ntheta_fit':degree+1,'nphi_fit':2*degree+1,'refine_factor':1,'source_nlat':1,'source_nlon':1,'source_nr':1,'auto_mode':0,'edge_correction':0,'hybrid_mode':0,'reg_lambda':0}
            start=perf_counter();result=run_sphere_model(model,solver='spectral',solver_options=options)
            lat,lon=np.meshgrid(result['latitude_deg'],result['longitude_deg'],indexing='ij')
            observation=spherical_to_cartesian(lat,lon,1737.4+altitude)*1000
            center=spherical_to_cartesian(7,-59,1732.4)*1000
            volume=(1732.4*1000)**2*np.cos(np.deg2rad(7))*np.deg2rad(2)**2*6000
            delta=observation-center;distance=np.linalg.norm(delta,axis=-1)
            if kind=='magnetic':
                moment=volume*np.array([1,-2,3]);reference=100*(3*(delta@moment)[...,None]*delta/distance[...,None]**5-moment/distance[...,None]**3)
            else:
                reference=-6.67430e-6*400*volume*delta/distance[...,None]**3
            relative=np.linalg.norm(result['field']-reference)/np.linalg.norm(reference)
            assert relative<2e-9,relative
            records.append({'normalization':normalization,'check':kind+'_source','degree':degree,'relative_l2':float(relative),'elapsed_s':perf_counter()-start})
    report={'threads':int(os.environ['OMP_NUM_THREADS']),'degree':degree,'binary_sha256':hashlib.sha256(build_fortran('spectral').read_bytes()).hexdigest(),'checks':records}
    output = Path(__file__).resolve().parent / 'output'
    output.mkdir(exist_ok=True)
    (output / 'normalization_validation.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


destination = Path(__file__).resolve().parent / "output/underflow"


def instrument(source):
    """Compare two exponent ranges on the same recurrence states on each OpenMP worker."""
    start = source.index("  subroutine analyze_fourier(")
    end = source.index("  end subroutine analyze_fourier", start)
    body = source[start:end]

    def insert(anchor, extra):
        nonlocal body
        if body.count(anchor) != 1:
            raise ValueError(f"Check instrumentation point {anchor}")
        body = body.replace(anchor, anchor + extra)

    insert("    integer, optional, intent(in) :: normalization", """
    logical :: raised
    integer :: hits(4), changed, i
    real(real64) :: worst
    complex(real64) :: original""")
    insert("    coefficients = 0.0_real64", """
    hits = 0
    worst = 0
    changed = 0""")
    insert("private(l,m,index,projection,previous,current,values,powers)",
           " private(raised,i,original) reduction(+:hits,changed) reduction(max:worst)")

    def record(index):
        return f"""
        call ieee_get_flag(ieee_underflow,raised)
        if (raised) then
          hits({index}) = hits({index}) + 1
          call ieee_set_flag(ieee_underflow,.false.)
        end if"""

    first = body.index("        call schmidt_values(")
    last = body.index("        index = coefficient_index", first)
    project_at = body.index("        values = values*normalization_scale", first)
    project = body[project_at:last]
    # The original path never converts powers below -2. Include one more bin
    # here, shift before conversion, then undo the shift only after summation.
    body = (body[:first] + record(1) + "\n" +
            body[first:project_at] + record(2) + "\n" + project + record(3) + """
        original = projection
        do i=1,ntheta
          if (powers(i) == 0) then
            values(i,:) = current(i,:) * (2.0_real64**960)
          else if (powers(i) < -3) then
            values(i,:) = 0.0_real64
          else
            values(i,:) = scale(current(i,:),960+512*powers(i))
          end if
        end do
""" + project + """
        projection = projection * (2.0_real64**(-960))
""" + record(4) + """
        if (.not. ieee_is_finite(abs(projection)) .or. .not. ieee_is_finite(abs(original))) &
          error stop 'Nonfinite projection'
        if (original /= projection) changed = changed+1
        worst = max(worst,abs(projection-original))
""" + body[last:])
    insert("    !$omp end parallel", """
    print *, 'AUDIT ',hits,changed,worst""")
    return (source[:start] + body + source[end:]).replace(
        "  implicit none", "  use ieee_arithmetic\n  implicit none", 1)


def compile_audit(tmp):
    folder = fortran_source_dir()
    sources = []
    for name in ["gravmag_paths.f90", *_GRID_SOURCES["spectral"]]:
        source = folder / name
        if name == "gravmag_sphere_transform.f90":
            (tmp / name).write_text(instrument(source.read_text()))
            source = tmp / name
        sources.append(source)
    exe = tmp / "audit"
    subprocess.run([os.environ.get("FC", "gfortran"), "-std=f2008", "-O3",
                    "-ffree-line-length-none", "-fopenmp", *sources, "-o", exe], cwd=tmp, check=True)
    return exe


def audit_underflow():
    from diagnostics.solver_convergence import gauss_legendre_compare as study
    fields = Path(os.environ.get("GRAVMAG_FIELDS", study.HERE / "output/resolution"))
    if not fields.is_dir():
        raise SystemExit(f"Missing fields in {fields}. Run gauss_legendre_compare.py --resolution first.")
    destination.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory() as work, (destination / "audit.csv").open("w") as stream:
        tmp = Path(work)
        exe = compile_audit(tmp)
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["case", "height_km", "degree", "mesh", "sampling", "before_conversion",
                         "conversion", "projection", "shifted", "changed_lm", "max_coefficient_delta",
                         "changed_components", "max_field_delta", "relative_error_delta"])
        for height in study.heights:
            for name, kind, geometry in study.resolution_cases():
                model = study.make_model(kind, geometry, height)
                card, result = tmp / "model.in", tmp / "field.txt"
                study.write_model_input(model, card)
                with np.load(fields / f"{name}_{height}.npz") as saved:
                    expected = {f"L{L}_mesh{mesh}_sampling1" for L in study.degrees for mesh in (8, 16)}
                    if height == 30:
                        expected.update(f"L{L}_mesh8_sampling2" for L in (180, 360, 720))
                    if set(saved.files) != expected | {"reference"}:
                        raise ValueError(f"Incomplete or unexpected resolution sweep for {name} at {height} km")
                    reference = saved["reference"]
                    for key in saved.files:
                        if key == "reference":
                            continue
                        L, mesh, sampling = map(int, key[1:].replace("_mesh", " ").replace("_sampling", " ").split())
                        options = study.spectral_options(L, mesh, sampling)
                        result.unlink(missing_ok=True)
                        run = subprocess.run([exe, str(model["radius_km"]), card, result, *map(str, _solver_arguments("spectral", options))],
                                             text=True, capture_output=True, check=True)
                        if run.stderr.strip():
                            raise RuntimeError(run.stderr)
                        [report] = [line.split()[1:] for line in run.stdout.splitlines() if line.strip().startswith("AUDIT ")]
                        counts = list(map(int, report[:5]))
                        actual = np.loadtxt(result)[:, 3:6].reshape(reference.shape)
                        original = saved[key]
                        delta = np.abs(actual-original)
                        writer.writerow([name, height, L, mesh, sampling, *counts, float(report[5]),
                                         np.count_nonzero(delta), delta.max(),
                                         abs(study.rel(actual, reference)-study.rel(original, reference))])
                        stream.flush()
                        if counts[0] or counts[3] or counts[4] or delta.any():
                            raise RuntimeError(f"Inspect {key} in {destination / 'audit.csv'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--underflow", action="store_true", help="Audit saved Schmidt resolution fields with extended projection range")
    if parser.parse_args().underflow:
        audit_underflow()
    else:
        check_normalizations()
