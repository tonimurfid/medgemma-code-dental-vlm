"""Pinned download sources for the panoramic datasets (checked 2026-12-06).

Sizes and SHA-256 values come from the Mendeley Data public API file listing. Zenodo
publishes an MD5 per file; it is fetched from the Zenodo API at download time.
"""

MENDELEY = "https://data.mendeley.com/public-files/datasets/{dataset}/files/{file}/file_downloaded"

SOURCES = {
    "panoradent": {
        "title": "PanoraDent v1",
        "doi": "10.17632/2w8ppb94s4.1",
        "license": "CC BY 4.0",
        "url": MENDELEY.format(dataset="2w8ppb94s4", file="5101eae6-e1e7-4871-9547-72743c36e70a"),
        "filename": "PanoraDent_DiB_v1.zip",
        "size": 596658792,
        "sha256": "2ffed8b586732505a369ab244092e16564ccbe01bde9cf2c0959301103d45236",
        "role": "train",
    },
    "mopg7": {
        "title": "Multi-clinic Bangladesh panoramic dataset (MOPG-7) v1",
        "doi": "10.17632/24wytrvtcz.1",
        "license": "CC0 1.0",
        "url": MENDELEY.format(dataset="24wytrvtcz", file="76f4d130-4d38-4e46-b250-40d7cadff7e6"),
        "filename": "MOPG-7.zip",
        "size": 1595370013,
        "sha256": "014a803cc256ae00efd0314c4eb6691d9d4fa58f42d85cf42d140420e7d36daa",
        "role": "external",
    },
    "dentalopg": {
        "title": "DentalOPG-1550 v3 (14-class YOLOv8 export)",
        "doi": "10.17632/rtt726b26d.3",
        "license": "CC BY 4.0",
        "url": MENDELEY.format(dataset="rtt726b26d", file="4b33a007-dc93-4b95-b4a1-0c608459093a"),
        "filename": "14 class DENTAL.v4i.yolov8.zip",
        "size": 56591890,
        "sha256": "5a72279c4ff45cb9ef1922097c53e2159a1843dd44358bf453b4c1d1a80369cf",
        "role": "external",
    },
    "dentex": {
        "title": "DENTEX challenge training data (Zenodo release)",
        "doi": "10.5281/zenodo.7812323",
        "license": "CC BY 4.0",
        "url": "https://zenodo.org/records/7812323/files/training_data.zip?download=1",
        "zenodo_api": "https://zenodo.org/api/records/7812323",
        "filename": "training_data.zip",
        "size": None,
        "sha256": None,
        "role": "external",
    },
}

DATASETS = tuple(SOURCES)
