import zipfile
from pathlib import Path, PurePosixPath

import httpx
from tqdm import tqdm

# huggingface.co/datasets/pmchard/3D-ADAM_anomalib
URL = (
    "https://huggingface.co/datasets/pmchard/3D-ADAM_anomalib"
    "/resolve/main/adam3d_cropped.zip"
)
DEST = Path(__file__).parent.parent / "dataset_3dadam_raw"
ARCHIVE = DEST / "adam3d_cropped.zip"


def download(client):
    with client.stream("GET", URL) as r:
        r.raise_for_status()
        size = int(r.headers["Content-Length"])
        if ARCHIVE.exists() and ARCHIVE.stat().st_size == size:
            return
        with (
            ARCHIVE.open("wb") as f,
            tqdm(total=size, unit="B", unit_scale=True) as bar,
        ):
            for chunk in r.iter_bytes():
                f.write(chunk)
                bar.update(len(chunk))


def is_rgb(name):
    path = PurePosixPath(name)
    return path.parent.name == "rgb" and path.suffix == ".png"


def check_name(name):
    path = PurePosixPath(name)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"unsafe name in the archive: {name}")


def extract():
    with zipfile.ZipFile(ARCHIVE) as archive:
        names = archive.namelist()
        for name in names:
            check_name(name)
        for name in tqdm([n for n in names if is_rgb(n)], desc="extract"):
            if not (DEST / name).exists():
                archive.extract(name, DEST)


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    with httpx.Client(
        follow_redirects=True,
        timeout=60,
        headers={"Accept-Encoding": "identity"},
    ) as client:
        download(client)
    extract()


if __name__ == "__main__":
    main()
