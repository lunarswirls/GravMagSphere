"""Plot a seafloor case using the gravmagpy plotting utilities."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from gravmagpy.plotting import plot_fields

TITLES = {
    "st_paul_reference_body": "Sichler & Hékinian (2002) reference block",
    "st_paul_symmetric_stripes": "St. Paul symmetric magnetic stripes",
    "st_paul_segmented_transform_alteration": "St. Paul segmented ridge and transform",
}


def plot_case(input_path, output_path, image_path=None):
    return plot_fields(input_path, output_path, image_path, title=TITLES.get(input_path.stem))


if __name__ == "__main__":
    if len(sys.argv) not in (3, 4):
        raise SystemExit("usage: plot_bxyz.py input.in output.txt [plot.png]")
    paths = [Path(arg).expanduser().resolve() for arg in sys.argv[1:]]
    print(f"wrote {plot_case(*paths)}")
