"""Download the original UCI ZIP (dataset 551, CC BY 4.0) into data/raw."""
import io
import sys
import urllib.request
import zipfile
from pathlib import Path

URL = "https://archive.ics.uci.edu/static/public/551/gas+turbine+co+and+nox+emission+data+set.zip"
OUT = Path("data/raw")


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(URL, timeout=60) as r:  # noqa: S310
        data = r.read()
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        for name in z.namelist():
            if name.lower().endswith(".csv"):
                (OUT / Path(name).name).write_bytes(z.read(name))
                print("saved", name)
    return 0


if __name__ == "__main__":
    sys.exit(main())
