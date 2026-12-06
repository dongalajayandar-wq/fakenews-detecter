"""Download and unpack the public ISOT article dataset from its lab page."""

from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile


URL = "https://onlineacademiccommunity.uvic.ca/isot/wp-content/uploads/sites/7295/2023/03/News-_dataset.zip"
DATA_DIR = Path(__file__).resolve().parent
ARCHIVE = DATA_DIR / "isot_dataset.zip"


def download() -> tuple[Path, Path]:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if not (DATA_DIR / "True.csv").is_file() or not (DATA_DIR / "Fake.csv").is_file():
        print("Downloading the ISOT dataset from the University of Victoria…")
        with urlopen(URL, timeout=60) as response, ARCHIVE.open("wb") as output:
            total = int(response.headers.get("Content-Length", 0))
            written = 0
            while chunk := response.read(1024 * 1024):
                output.write(chunk)
                written += len(chunk)
                if total:
                    print(f"\rDownloaded {written / total:.0%}", end="", flush=True)
        print("\nUnpacking CSV files…")
        with ZipFile(ARCHIVE) as archive:
            root = DATA_DIR.resolve()
            for member in archive.infolist():
                target = (DATA_DIR / member.filename).resolve()
                if target != root and root not in target.parents:
                    raise ValueError("Dataset archive contains an unsafe file path.")
            archive.extractall(DATA_DIR)
    real_file, fake_file = DATA_DIR / "True.csv", DATA_DIR / "Fake.csv"
    if not real_file.is_file() or not fake_file.is_file():
        raise FileNotFoundError("The dataset archive did not contain True.csv and Fake.csv at its root.")
    print(f"Ready: {real_file.name} and {fake_file.name}")
    return real_file, fake_file


if __name__ == "__main__":
    download()

