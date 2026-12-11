"""PDS4 array reading, spin filtering and frame geometry for native-rate LP MAG."""
import glob
from pathlib import Path
import tempfile
import unittest

import numpy as np

from gravmagpy import lp9hz

KERNEL_DIR = Path(__file__).resolve().parents[2] / "moonbroom" / "spice_kernels"
REPO = Path(__file__).resolve().parents[1]


def write_product(directory, arrays):
    """Minimal big-endian product and PDS4-style label with Array offsets."""
    path = Path(directory) / "lp_pcal_mag-9hz_19990301_v01.cdf"
    names = {">i8": "SignedMSB8", ">f4": "IEEE754MSBSingle", "u1": "UnsignedByte", ">u4": "UnsignedMSB4"}
    blocks, label, offset = [b"HEADER--"], [], 8
    for name, values in arrays.items():
        data = np.ascontiguousarray(values)
        dtype = data.dtype.newbyteorder(">").str if data.dtype.itemsize > 1 else "u1"
        raw = data.astype(dtype).tobytes()
        axes = "".join(f"<Axis_Array><elements>{n}</elements></Axis_Array>" for n in data.shape)
        kind = f"Array_{data.ndim}D"
        label.append(f"<{kind}><name>{name}</name><offset unit='byte'>{offset}</offset>"
                     f"<Element_Array><data_type>{names[dtype]}</data_type></Element_Array>{axes}</{kind}>")
        blocks.append(raw)
        offset += len(raw)
    path.write_bytes(b"".join(blocks))
    path.with_suffix(".xml").write_text("<Product xmlns='http://pds.nasa.gov/pds4/pds/v1'>" + "".join(label) + "</Product>")
    return path


class Lp9HzTests(unittest.TestCase):
    def test_pds4_label_offsets_and_spin_boxcar(self):
        n = 9 * 60
        epoch = (np.arange(n) * 1e9 / 9).astype(np.int64) + 10**15
        t = (epoch - epoch[0]) / 1e9
        # constant field plus a spin-synchronous residual that the boxcar must cancel
        field = np.column_stack((3 + 2 * np.cos(2 * np.pi * t / 5), -1 + 2 * np.sin(2 * np.pi * t / 5),
                                 np.full(n, 4.0))).astype(np.float32)
        quality = np.zeros(n, np.uint32)
        quality[100] = 1 << 16  # telemetry_invalid: rejected
        quality[101] = 1 << 18  # sun pulse estimated: allowed
        with tempfile.TemporaryDirectory() as directory:
            path = write_product(directory, {"Epoch": epoch, "B_SCD": field, "spin_period": np.full(n, 5.0, np.float32),
                                             "calibration_valid": np.ones(n, np.uint8), "quality_flags": quality})
            arrays = lp9hz.read_pds4_arrays(path)
            np.testing.assert_array_equal(arrays["Epoch"], epoch)
            np.testing.assert_allclose(arrays["B_SCD"], field)
            self.assertEqual(lp9hz.find_9hz_products(directory)[0].name, path.name)
            Path(directory, "._" + path.name).write_bytes(b"x")  # AppleDouble sidecar is ignored
            self.assertEqual(len(lp9hz.find_9hz_products(directory)), 1)
            valid = (np.asarray(arrays["calibration_valid"]) == 1) & ((quality & lp9hz.reject_mask()) == 0)
            self.assertFalse(valid[100])
            self.assertTrue(valid[101])
            grid = epoch[0] + np.arange(5, 55) * 10**9
            mean, count, coverage, rms = lp9hz.spin_boxcar(epoch, np.asarray(arrays["B_SCD"], float), valid,
                                                           arrays["spin_period"], grid)
            np.testing.assert_allclose(mean, np.tile([3, -1, 4], (len(grid), 1)), atol=0.06)
            self.assertTrue(np.all(coverage > 0.95))
            np.testing.assert_allclose(rms, 2.0, rtol=0.05)  # vector RMS departure
            # a gap reduces coverage and suppresses the estimate
            valid[200:240] = False
            mean, *_ = lp9hz.spin_boxcar(epoch, np.asarray(arrays["B_SCD"], float), valid, arrays["spin_period"],
                                         np.array([epoch[220]]))
            self.assertTrue(np.isnan(mean).all())

    def test_wake_cone(self):
        positions = np.array([[-1800., 0., 0.], [1800., 0., 0.], [-200., 1790., 0.], [-1000., 1500., 0.]])
        np.testing.assert_array_equal(lp9hz.wake_cone(positions), [True, False, False, True])

    @unittest.skipUnless(KERNEL_DIR.is_dir() and list(KERNEL_DIR.glob("lp_ask_*.bsp")), "LP SPICE kernels unavailable")
    def test_scd_to_sel_rotation_is_proper_and_sunward(self):
        kernels = [KERNEL_DIR / "naif0012.tls", KERNEL_DIR / "de440s.bsp", *sorted(KERNEL_DIR.glob("lp_ask_*.bsp")),
                   REPO / "data" / "spice_kernels" / "pck00010.tpc"]
        lp9hz._load_kernels(kernels)
        import spiceypy as spice
        et = np.array([spice.str2et("1999-03-01T00:00:00"), spice.str2et("1998-06-01T12:00:00")])
        axis = lp9hz.spin_axis_unit_vectors(np.array([95.0, 270.0]), np.array([-88.0, 87.0]), et)
        rotation = lp9hz.scd_to_sel_rotation(et, axis)
        np.testing.assert_allclose(np.einsum("nij,nkj->nik", rotation, rotation), np.broadcast_to(np.eye(3), (2, 3, 3)),
                                   atol=1e-12)
        np.testing.assert_allclose(np.linalg.det(rotation), 1, atol=1e-12)
        # SCD x is the spin-plane projection of the Sun direction
        sun_sel = np.einsum("nij,nj->ni", lp9hz._pxform_many("ECLIPJ2000", "IAU_MOON", et), lp9hz.sun_ecliptic_unit(et))
        x_sel = rotation[:, :, 0]
        self.assertTrue(np.all(np.sum(x_sel * sun_sel, axis=1) > 0.99))
        position = lp9hz.lp_positions_sel(et)
        self.assertTrue(np.all((np.linalg.norm(position, axis=1) > 1737) & (np.linalg.norm(position, axis=1) < 1900)))


if __name__ == "__main__":
    unittest.main()
