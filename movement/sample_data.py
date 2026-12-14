"""Fetch and load sample datasets.

This module provides functions for fetching and loading sample data used in
tests, examples, and tutorials. The data are stored in a remote repository
on GIN and are downloaded to the user's local machine the first time they
are used.
"""

import logging
import shutil
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pooch
import xarray
import yaml
from requests.exceptions import RequestException

from movement.io import load_dataset
from movement.utils.logging import logger
from movement.validators.datasets import DS_TYPE_VALIDATORS

# URL to the remote data repository on GIN
# noinspection PyInterpreter
DATA_URL = "https://gin.swc.ucl.ac.uk/neuroinformatics/movement-sample-data/raw/master"
# Plain HTTP fallback, for networks where GIN is reachable only over HTTP
# (e.g. the SWC internal network).
HTTP_DATA_URL = DATA_URL.replace("https://", "http://", 1)

# Save data in ~/.movement/data
DATA_DIR = Path("~", ".movement", "data").expanduser()
# Create the folder if it doesn't exist
DATA_DIR.mkdir(parents=True, exist_ok=True)

# File name for the .yaml file in DATA_URL containing dataset metadata
METADATA_FILE = "metadata.yaml"


@contextmanager
def _hide_pooch_hash_logs():
    """Hide SHA256 hash printouts from ``pooch.retrieve``.

    This context manager temporarily suppresses SHA256 hash messages
    when downloading files with Pooch.
    """
    logger = pooch.get_logger()

    class HashFilter(logging.Filter):
        def filter(self, record):
            msg = record.getMessage()
            # Suppress only hash display lines
            return not (
                "SHA256 hash of downloaded file" in msg
                or "Use this value as the 'known_hash'" in msg
            )

    flt = HashFilter()
    logger.addFilter(flt)
    try:
        yield
    finally:
        logger.removeFilter(flt)


def _download_metadata_file(file_name: str, data_dir: Path = DATA_DIR) -> Path:
    """Download the metadata yaml file.

    This function downloads the yaml file containing sample metadata from
    the ``movement`` data repository and saves it in the specified directory
    with a temporary filename - temp_{file_name} - to avoid overwriting any
    existing files.

    Parameters
    ----------
    file_name
        Name of the metadata file to fetch.
    data_dir
        Directory to store the metadata file in. Defaults to the constant
        ``DATA_DIR``. Can be overridden for testing purposes.

    Returns
    -------
    path : pathlib.Path
        Path to the downloaded file.

    """
    for base_url in (DATA_URL, HTTP_DATA_URL):
        try:
            with _hide_pooch_hash_logs():
                local_file_path = pooch.retrieve(
                    url=f"{base_url}/{file_name}",
                    known_hash=None,
                    path=data_dir,
                    fname=f"temp_{file_name}",
                    progressbar=False,
                )
            break
        except RequestException:
            if base_url == HTTP_DATA_URL:
                raise
            logger.debug(
                f"Failed to download {file_name} from {base_url}. "
                "Retrying over HTTP."
            )

    logger.debug(
        f"Successfully downloaded sample metadata file {file_name} "
        f"from {base_url} to {data_dir}"
    )
    return Path(local_file_path)


def _fetch_metadata(
    file_name: str, data_dir: Path = DATA_DIR
) -> dict[str, dict]:
    """Download the metadata yaml file and load it as a dictionary.

    Parameters
    ----------
    file_name
        Name of the metadata file to fetch.
    data_dir
        Directory to store the metadata file in. Defaults to
        the constant ``DATA_DIR``. Can be overridden for testing purposes.

    Returns
    -------
    dict
        A dictionary containing metadata for each sample dataset, with the
        dataset file name as the key.

    """
    local_file_path = Path(data_dir / file_name)
    failed_msg = "Failed to download the newest sample metadata file."

    # try downloading the newest metadata file
    try:
        downloaded_file_path = _download_metadata_file(file_name, data_dir)
        # if download succeeds, replace any existing local metadata file
        downloaded_file_path.replace(local_file_path)
    # if download fails, try loading an existing local metadata file,
    # otherwise raise an error
    except RequestException as exc_info:
        if local_file_path.is_file():
            logger.warning(
                f"{failed_msg} Will use the existing local version instead."
            )
        else:
            raise logger.exception(RequestException(failed_msg)) from exc_info

    with open(local_file_path) as metadata_file:
        metadata = yaml.safe_load(metadata_file)
    return metadata


def _generate_file_registry(metadata: dict[str, dict]) -> dict[str, str]:
    """Generate a file registry based on the contents of the metadata.

    This includes files containing poses, frames, videos, or bounding boxes
    data.

    Parameters
    ----------
    metadata
        List of dictionaries containing metadata for each sample dataset.

    Returns
    -------
    dict
        Dictionary mapping file paths to their SHA-256 checksums.

    """
    file_registry = {}
    for ds, val in metadata.items():
        file_registry[f"{val['type']}/{ds}"] = val["sha256sum"]
        for key in ["video", "frame"]:
            file_name = val[key]["file_name"]
            if file_name:
                file_registry[f"{key}s/{file_name}"] = val[key]["sha256sum"]
    return file_registry


# Create a download manager for the sample data
metadata = _fetch_metadata(METADATA_FILE, DATA_DIR)
file_registry = _generate_file_registry(metadata)
SAMPLE_DATA = pooch.create(
    path=DATA_DIR,
    base_url=f"{DATA_URL}/",
    # Retry transient failures (with backoff) before giving up on a URL
    retry_if_failed=2,
    registry=file_registry,
)


def _fetch_with_http_fallback(file_path: str, **kwargs) -> Any:
    """Fetch a file from the registry, falling back to HTTP if HTTPS fails.

    ``SAMPLE_DATA`` itself retries failed downloads (request errors and hash
    mismatches) a few times, with a short backoff, before raising. If the
    download over HTTPS still raises a ``RequestException``, the base URL of
    ``SAMPLE_DATA`` is switched to plain HTTP for the rest of the session and
    the download is retried. Hash mismatches raise a ``ValueError`` and are
    not retried over HTTP.

    Parameters
    ----------
    file_path
        Path of the file in the registry, e.g. "poses/file_name.h5".
    **kwargs
        Additional keyword arguments passed to ``SAMPLE_DATA.fetch``.

    Returns
    -------
    str or list of str
        Path(s) to the downloaded (and possibly processed) file(s).

    """
    try:
        return SAMPLE_DATA.fetch(file_path, **kwargs)
    except RequestException:
        if SAMPLE_DATA.base_url == f"{HTTP_DATA_URL}/":
            raise
        logger.warning(
            f"Failed to download {file_path} over HTTPS. Retrying over HTTP."
        )
        SAMPLE_DATA.base_url = f"{HTTP_DATA_URL}/"
        return SAMPLE_DATA.fetch(file_path, **kwargs)


def list_datasets() -> list[str]:
    """List available sample datasets.

    Returns
    -------
    filenames : list of str
        List of filenames for available sample datasets.

    """
    return list(metadata.keys())


def fetch_dataset_paths(filename: str, with_video: bool = False) -> dict:
    """Get paths to sample dataset and any associated frames or videos.

    The data are downloaded from the ``movement`` data repository to the user's
    local machine upon first use and are stored in a local cache directory.
    The function stores the paths to the downloaded files in a dictionary.

    Parameters
    ----------
    filename
        Name of the sample data file to fetch.
    with_video
        Whether to download the associated video file (if available). If set
        to False, the "video" entry in the returned dictionary will be None.
        Defaults to False.

    Returns
    -------
    paths : dict
        Dictionary mapping file types to their respective paths. The possible
        file types are: "poses" or "bboxes" (depending on tracking type),
        "frame", "video". A None value for "frame" or "video" indicates that
        the file is either not available or not requested
        (if ``with_video=False``).

    See Also
    --------
    fetch_dataset

    Examples
    --------
    Fetch a sample dataset and get the paths to the file containing the
    predicted poses, as well as the associated frame and video files:

    >>> from movement.sample_data import fetch_dataset_paths
    >>> paths = fetch_dataset_paths(
    ...     "DLC_single-mouse_EPM.predictions.h5", with_video=True
    ... )
    >>> poses_path = paths["poses"]
    >>> frame_path = paths["frame"]
    >>> video_path = paths["video"]

    If the sample dataset contains bounding boxes instead of
    poses, use ``paths["bboxes"]`` instead of ``paths["poses"]``:

    >>> paths = fetch_dataset_paths("VIA_multiple-crabs_5-frames_labels.csv")
    >>> bboxes_path = paths["bboxes"]

    """
    available_data_files = list_datasets()
    if filename not in available_data_files:
        raise logger.error(
            ValueError(
                f"File '{filename}' is not in the registry. "
                f"Valid filenames are: {available_data_files}"
            )
        )

    frame_file_name = metadata[filename]["frame"]["file_name"]
    video_file_name = metadata[filename]["video"]["file_name"]
    paths_dict = {
        "frame": None
        if not frame_file_name
        else Path(
            _fetch_with_http_fallback(
                f"frames/{frame_file_name}", progressbar=True
            )
        ),
        "video": None
        if (not video_file_name) or not (with_video)
        else Path(
            _fetch_with_http_fallback(
                f"videos/{video_file_name}", progressbar=True
            )
        ),
    }

    # Assume "poses" if not of type "bboxes"
    data_type = "bboxes" if metadata[filename]["type"] == "bboxes" else "poses"

    if filename.endswith(".zip"):
        # Store the path to the unzipped folder containing multiple files
        paths_dict[data_type] = _fetch_and_unzip(data_type, filename)
    else:
        # Store the path to a single downloaded file
        paths_dict[data_type] = Path(
            _fetch_with_http_fallback(
                f"{data_type}/{filename}", progressbar=True
            )
        )
    return paths_dict


def fetch_dataset(
    filename: str,
    with_video: bool = False,
) -> xarray.Dataset:
    """Load a sample dataset.

    The data are downloaded from the ``movement`` data repository to the user's
    local machine upon first use and are stored in a local cache directory.
    This function returns the data as an xarray Dataset.
    If there are any associated frames or videos, these files are also
    downloaded and the paths are stored as dataset attributes.

    Parameters
    ----------
    filename
        Name of the file to fetch.
    with_video
        Whether to download the associated video file (if available). If set
        to False, the ``video_path`` attribute will not be set on the
        returned dataset. Defaults to False.

    Returns
    -------
    ds : xarray.Dataset
        Data contained in the fetched sample file.

    See Also
    --------
    fetch_dataset_paths

    Examples
    --------
    Fetch a sample dataset and get the paths to the associated frame and video
    files:

    >>> from movement.sample_data import fetch_dataset
    >>> ds = fetch_dataset(
    ...     "DLC_single-mouse_EPM.predictions.h5", with_video=True
    ... )
    >>> frame_path = ds.frame_path
    >>> video_path = ds.video_path

    """
    # If the filename start with "TRex", raise an NotImplementedError
    if filename.startswith("TRex"):
        raise logger.error(
            NotImplementedError(
                "The loading of TRex datasets is not implemented yet."
            )
        )

    file_paths = fetch_dataset_paths(filename, with_video=with_video)

    for key in DS_TYPE_VALIDATORS:
        if file_paths.get(key):
            ds = load_dataset(
                file_paths[key],
                source_software=metadata[filename]["source_software"],
                fps=metadata[filename]["fps"],
            )

    if file_paths["frame"]:
        ds.attrs["frame_path"] = file_paths["frame"].as_posix()

    if file_paths["video"]:
        ds.attrs["video_path"] = file_paths["video"].as_posix()

    return ds


def _fetch_and_unzip(data_type: str, file_name: str | Path) -> Path:
    """Download and extract a zipped archive and return the folder path.

    Parameters
    ----------
    data_type
        Type of data to fetch, e.g. "poses", "bboxes".
    file_name
        Name of the .zip file to fetch, e.g. "TRex_five-locusts.zip"

    Returns
    -------
    Path
        Path to the folder containing the unarchived file(s),
        e.g. "/path/to/TRex_five-locusts/"

    """
    file_path = Path(data_type) / file_name
    raw_paths = _fetch_with_http_fallback(
        file_path.as_posix(),
        processor=pooch.Unzip(),
        progressbar=True,
    )
    paths = [Path(p) for p in raw_paths]  # convert to Path objects

    # Filter data files
    UNWANTED_FILES = {".DS_Store", "Thumbs.db", "desktop.ini"}
    UNWANTED_DIRS = {"__MACOSX"}
    valid_paths = [
        path
        for path in paths
        if path.name not in UNWANTED_FILES
        and not any(part in UNWANTED_DIRS for part in path.parts)
    ]

    # Copy files to a new destination directory
    extract_dir_name = file_path.with_suffix("").name
    extract_dir = SAMPLE_DATA.path / data_type / f"{file_name}.unzip"
    dest_dir = SAMPLE_DATA.path / data_type / extract_dir_name
    dest_dir.mkdir(parents=True, exist_ok=True)

    try:
        for path in valid_paths:
            rel_path = path.relative_to(extract_dir / extract_dir_name)
            dest_path = dest_dir / rel_path
            dest_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path.as_posix(), dest_path.as_posix())
    except Exception as e:
        logger.warning(
            f"Failed to copy files from {extract_dir} to {dest_dir}. "
            f"Using the original path instead: {e}"
        )
        shutil.rmtree(dest_dir)  # remove the dest_dir
        return valid_paths[0].parent  # return the original path

    # Clean up the .unzip folder
    try:
        shutil.rmtree(extract_dir)
    except Exception as e:
        logger.warning(f"Failed to remove unzip dir {extract_dir}: {e}")
    return dest_dir
