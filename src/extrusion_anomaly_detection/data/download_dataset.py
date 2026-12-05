from pathlib import Path

from huggingface_hub import snapshot_download

DEST = Path(__file__).parent.parent / "dataset"


def main():
    # only the RGB images, laid out as <part>/<split>/<good|defect>/rgb/<n>.png
    snapshot_download(
        repo_id="pmchard/3D-ADAM_anomalib",
        repo_type="dataset",
        allow_patterns="*/rgb/*.png",
        local_dir=DEST,
    )


if __name__ == "__main__":
    main()
