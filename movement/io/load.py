"""Load data from various frameworks into ``movement``."""

import warnings
from collections.abc import Callable
from functools import wraps
from pathlib import Path
from typing import (
    Concatenate,
    Final,
    Literal,
    ParamSpec,
    Protocol,
    TypeVar,
    cast,
)

import pynwb
import xarray as xr
from attrs import field, fields, frozen, validators

from movement.utils.logging import logger
from movement.validators.files import ValidFile, ValidMovementNetCDF

TInputFile = TypeVar("TInputFile", Path, str, pynwb.file.NWBFile)
P = ParamSpec("P")
type SourceSoftware = Literal[
    "DeepLabCut",
    "SLEAP",
    "LightningPose",
    "Anipose",
    "NWB",
    "VIA-tracks",
    "COCO",
    "movement",
]
AMBIGUOUS_DLC_LP_SOURCE_SOFTWARE: Final = "DeepLabCut/LightningPose"
# Source software whose frame rate is read or estimated from the file
# itself, so a user-provided ``fps`` is ignored
FPS_FROM_FILE_SOURCE_SOFTWARE: Final[frozenset[SourceSoftware]] = frozenset(
    {"NWB", "movement"}
)

type InferredSourceSoftware = (
    SourceSoftware | Literal["DeepLabCut/LightningPose"]
)
type SourceSoftwareOrAuto = (
    SourceSoftware | Literal["auto", "DeepLabCut/LightningPose"]
)


class LoaderProtocol(Protocol):
    """Protocol for loader functions to be registered via ``register_loader``.

    All loader functions registered via :func:`register_loader` must conform
    to this protocol. Loaders must accept a file path or a
    :class:`pynwb.file.NWBFile` object as their first argument and return an
    :class:`xarray.Dataset` containing pose tracks or bounding box tracks.
    Additional positional and keyword arguments are allowed.

    See Also
    --------
    register_loader : Decorator for registering loader functions.

    """

    def __call__(
        self, file: Path | str | pynwb.file.NWBFile, *args, **kwargs
    ) -> xr.Dataset:
        """Load data from a file.

        Parameters
        ----------
        file
            Path to the file or a :class:`pynwb.file.NWBFile` object.
        *args
            Additional positional arguments for the loader.
        **kwargs
            Additional keyword arguments for the loader.

        Returns
        -------
        xarray.Dataset
            The loaded dataset.

        """
        ...


@frozen
class _LoaderEntry:
    """Loader function and suffix-to-validator map for a source software."""

    loader: LoaderProtocol = field(validator=validators.is_callable())
    """Loader function for the source software."""

    validated_loader: Callable[..., xr.Dataset] = field(
        kw_only=True, validator=validators.is_callable()
    )
    """Loader accepting a file that has already passed validation."""

    suffix_validator_map: dict[str, type[ValidFile]] = field(
        factory=dict, kw_only=True
    )
    """Mapping of file suffixes to validator classes for the software."""


_LOADER_REGISTRY: dict[SourceSoftware, _LoaderEntry] = {}


def get_supported_source_software() -> dict[SourceSoftware, set[str]]:
    """Return the supported source software and file suffixes for loading data.

    Returns a mapping of each registered source software name (i.e. a
    format ``movement`` can load data *from*) to the set of file suffixes
    it supports for that format. This is useful for downstream packages
    that depend on ``movement`` for I/O and want to programmatically
    discover supported loading formats.

    Returns
    -------
    dict[SourceSoftware, set[str]]
        Mapping of source software names to sets of supported file
        suffixes (e.g. ``{".h5", ".csv"}``). Loaders registered
        without file validators will map to an empty set.

    See Also
    --------
    movement.io.save.get_supported_target_software : Return the target
        software names and file suffixes supported for *saving* data.

    """
    return {
        sw: set(entry.suffix_validator_map)
        for sw, entry in _LOADER_REGISTRY.items()
    }


def infer_source_software(
    file: Path | str | pynwb.file.NWBFile,
    **loader_kwargs,
) -> InferredSourceSoftware:
    """Infer the ``source_software`` from a given input file.

    Tries the file validators registered for each built-in loader and
    returns the name of the matching source software. If multiple candidates
    match (i.e. the file format is shared across software packages, as with
    DeepLabCut-style CSV files), a combined label is returned (e.g.
    ``"DeepLabCut/LightningPose"``).

    Parameters
    ----------
    file
        Input file path or an :class:`pynwb.file.NWBFile` object.
    **loader_kwargs
        Optional keyword arguments forwarded to file validators (when they
        accept additional parameters, e.g. VIA-tracks `frame_regexp`).

    Returns
    -------
    InferredSourceSoftware
        The inferred source software name.

    Raises
    ------
    ValueError
        If no registered validator matches the file or if multiple
        ``source_software`` candidates (beyond the expected
        DeepLabCut/LightningPose case) match the file. When no validator
        matches, the message includes the individual validation errors.

    """
    return _infer_source_software_and_validate(file, **loader_kwargs)[0]


def _infer_source_software_and_validate(
    file: Path | str | pynwb.file.NWBFile,
    **loader_kwargs,
) -> tuple[InferredSourceSoftware, ValidFile | None]:
    """Infer the source software and retain the validated input for loading."""
    # If it's an NWBFile object, we can immediately return "NWB"
    if isinstance(file, pynwb.file.NWBFile):
        return "NWB", None
    file_path = Path(file)

    # Try all registered validators and keep track of matching candidates
    candidates: dict[SourceSoftware, ValidFile] = {}
    validation_results: dict[type[ValidFile], ValidFile | Exception] = {}
    validation_errors: list[str] = []
    # Temporarily disable the logger to avoid flooding the console
    # with expected validation errors during candidate testing
    logger.disable("movement")
    try:
        for source_sw, entry in _LOADER_REGISTRY.items():
            suffix_map = entry.suffix_validator_map
            validator_cls = suffix_map.get(file_path.suffix)
            if validator_cls is None:
                continue
            if validator_cls not in validation_results:
                try:
                    validation_results[validator_cls] = _validate_file(
                        file_path,
                        suffix_map,
                        source_sw,
                        loader_kwargs=loader_kwargs,
                    )
                except (OSError, TypeError, ValueError) as error:
                    validation_results[validator_cls] = error
            result = validation_results[validator_cls]
            if isinstance(result, Exception):
                validation_errors.append(
                    f"{source_sw}: {type(result).__name__}: {result}"
                )
                continue
            candidates[source_sw] = result
    finally:
        logger.enable("movement")  # re-store logging

    # If exactly one candidate matches, return it.
    if len(candidates) == 1:
        return next(iter(candidates.items()))

    # DeepLabCut and LightningPose currently share the same CSV validator.
    # If both match, we return a combined label to indicate the ambiguity.
    if set(candidates) == {"DeepLabCut", "LightningPose"}:
        return AMBIGUOUS_DLC_LP_SOURCE_SOFTWARE, candidates["DeepLabCut"]

    # In every other case (no candidates or multiple unexpected candidates),
    # we cannot infer a valid source software.
    message = (
        f"Could not infer source_software from file '{file_path}'. "
        "Verify that the file format is supported by movement or "
        "try passing an explicit source_software value to load_dataset."
    )
    if not candidates and validation_errors:
        message += "\nValidation errors:\n" + "\n".join(validation_errors)
    raise logger.error(ValueError(message))


def _get_validator_kwargs(
    validator_cls: type[ValidFile],
    *,
    loader_kwargs: dict,
) -> dict:
    """Extract the relevant kwargs for a given validator class.

    Loader kwargs matching the validator's ``__init__`` fields are
    forwarded to those fields. If the validator also has an
    ``extra_kwargs`` field, all remaining loader kwargs are collected
    into it as a dict. This allows loaders to pass ``**kwargs`` through
    to validators that need them to call an underlying function (e.g.
    :func:`xarray.open_dataset`).
    """
    validator_fields = {
        field.name for field in fields(validator_cls) if field.init
    }
    named_fields = validator_fields - {"extra_kwargs"}
    validator_kwargs = {
        name: value
        for name, value in loader_kwargs.items()
        if name in named_fields
    }
    if "extra_kwargs" in validator_fields:
        validator_kwargs["extra_kwargs"] = {
            name: value
            for name, value in loader_kwargs.items()
            if name not in named_fields
        }
    return validator_kwargs


def _build_suffix_map(
    validators_list: list[type[ValidFile]],
) -> dict[str, type[ValidFile]]:
    """Build a mapping of file suffixes to validator classes."""
    suffix_map: dict[str, type[ValidFile]] = {}
    for validator_cls in validators_list:
        for suffix in getattr(validator_cls, "suffixes", set()):
            suffix_map[suffix] = validator_cls
    return suffix_map


def _validate_file[T: (Path, str, pynwb.file.NWBFile)](
    file: T,
    suffix_map: dict[str, type[ValidFile]],
    source_software: SourceSoftware,
    loader_kwargs: dict | None = None,
) -> ValidFile:
    """Validate the input file using the appropriate validator.

    Parameters
    ----------
    file
        The file path or NWBFile object to validate.
    suffix_map
        Mapping of file suffixes to validator classes.
    source_software
        The source software name (for error messages).
    loader_kwargs
        Additional arguments from the loader function to pass to
        the validator.

    Returns
    -------
    ValidFile
        A validated file instance.

    Raises
    ------
    ValueError
        If the file format is not supported.

    """
    if isinstance(file, pynwb.file.NWBFile):
        file_suffix = ".nwb"
    else:
        file_suffix = Path(file).suffix
    validator_cls = suffix_map.get(file_suffix)
    if validator_cls is None:
        raise logger.error(
            ValueError(
                f"Unsupported format for '{source_software}': {file_suffix}."
            )
        )

    validator_kwargs = _get_validator_kwargs(
        validator_cls, loader_kwargs=loader_kwargs or {}
    )
    return validator_cls(
        file=file,
        **validator_kwargs,  # type: ignore[call-arg]
    )


def register_loader(
    source_software: SourceSoftware,
    *,
    file_validators: type[ValidFile] | list[type[ValidFile]] | None = None,
) -> Callable[
    [Callable[Concatenate[TInputFile, P], xr.Dataset]],
    Callable[Concatenate[TInputFile, P], xr.Dataset],
]:
    """Register a loader function for a given source software.

    The decorator also handles file validation using any provided
    file validator(s).

    Parameters
    ----------
    source_software
        The name of the source software.
    file_validators
        File validator(s) to validate the input file path and content.

    Returns
    -------
    collections.abc.Callable
        A decorator that registers the loader function.

    Notes
    -----
    If file validators are provided, the ``file`` argument passed to the
    decorated loader function will be an instance of the appropriate
    :class:`movement.validators.files.ValidFile` subclass, instead of the
    original file path or :class:`pynwb.file.NWBFile` object.

    Examples
    --------
    >>> from movement.io.load import register_loader
    >>> from movement.validators.files import (
    ...     ValidDeepLabCutH5,
    ...     ValidDeepLabCutCSV,
    ... )
    >>> @register_loader(
    ...     "DeepLabCut",
    ...     file_validators=[ValidDeepLabCutH5, ValidDeepLabCutCSV],
    ... )
    ... def from_dlc_file(file: str | Path, fps=None, **kwargs):
    ...     pass

    """
    validators_list: list[type[ValidFile]] = (
        [file_validators]
        if file_validators is not None
        and not isinstance(file_validators, list)
        else file_validators or []
    )
    # Map suffixes to validator classes
    suffix_map = _build_suffix_map(validators_list)

    def decorator(
        loader_fn: Callable[Concatenate[TInputFile, P], xr.Dataset],
    ) -> Callable[Concatenate[TInputFile, P], xr.Dataset]:
        @wraps(loader_fn)
        def wrapper(file: TInputFile, *args, **kwargs) -> xr.Dataset:
            if not suffix_map:
                return loader_fn(file, *args, **kwargs)

            valid_file = _validate_file(
                file, suffix_map, source_software, kwargs
            )
            return loader_fn(valid_file, *args, **kwargs)  # type: ignore[arg-type]

        # Register the loader in the global registry
        _LOADER_REGISTRY[source_software] = _LoaderEntry(
            cast("LoaderProtocol", wrapper),
            validated_loader=loader_fn,
            suffix_validator_map=suffix_map,
        )
        return wrapper

    return decorator


def load_dataset(
    file: Path | str | pynwb.file.NWBFile,
    source_software: SourceSoftwareOrAuto = "auto",
    fps: float | None = None,
    **kwargs,
) -> xr.Dataset:
    """Create a ``movement`` dataset from any supported file format.

    Parameters
    ----------
    file
        Path to a file containing pose or bounding box tracks, in one of the
        :ref:`supported formats <target-supported-formats>`.
        If ``source_software`` is "NWB", this can also be a
        :class:`pynwb.file.NWBFile` object.
    source_software
        The source software of the file. If set to ``"auto"`` (default),
        it is inferred from the file format via :func:`infer_source_software`.
        Use :func:`get_supported_source_software` to list all registered
        source software names and their supported file suffixes.
    fps
        The number of frames per second in the video. If None (default),
        the ``time`` coordinates will be in frame numbers.
        This argument is ignored when ``source_software`` is "NWB" or
        "movement", as the frame rate will be directly read or estimated
        from metadata in the file.
    **kwargs
        Additional keyword arguments passed to the format-specific loader
        in :mod:`movement.io.load_poses` or :mod:`movement.io.load_bboxes`,
        or to :func:`xarray.load_dataset` for ``movement`` netCDF files.

    Returns
    -------
    xarray.Dataset
        ``movement`` dataset containing the pose or bounding box tracks,
        confidence scores, and associated metadata.

    See Also
    --------
    load_multiview_dataset : Load and merge data from multiple views.
    movement.io.save.save_dataset : Save a ``movement`` dataset to a file.

    Examples
    --------
    >>> from movement.io import load_dataset
    >>> ds = load_dataset(
    ...     "path/to/file.h5", source_software="DeepLabCut", fps=30
    ... )

    """
    valid_file = None
    if source_software == "auto":
        source_software, valid_file = _infer_source_software_and_validate(
            file, **kwargs
        )

    loader_software = (
        "DeepLabCut"
        if source_software == AMBIGUOUS_DLC_LP_SOURCE_SOFTWARE
        else source_software
    )

    if loader_software not in _LOADER_REGISTRY:
        supported = ", ".join(_LOADER_REGISTRY)
        raise logger.error(
            ValueError(
                f"Unsupported source_software: '{source_software}'. "
                f"Supported values are: {supported}."
            )
        )

    entry = _LOADER_REGISTRY[loader_software]
    loader: Callable[..., xr.Dataset] = (
        entry.loader if valid_file is None else entry.validated_loader
    )
    file_to_load = file if valid_file is None else valid_file

    if source_software in FPS_FROM_FILE_SOURCE_SOFTWARE:
        if fps is not None:
            warnings.warn(
                "The fps argument is ignored when loading from an NWB or "
                "movement netCDF file. The frame rate will be directly read "
                "or estimated from metadata in the file.",
                UserWarning,
                stacklevel=2,
            )
        return loader(file_to_load, **kwargs)

    ds = loader(file_to_load, fps, **kwargs)
    if source_software == AMBIGUOUS_DLC_LP_SOURCE_SOFTWARE:
        ds.attrs["source_software"] = AMBIGUOUS_DLC_LP_SOURCE_SOFTWARE
    return ds


def load_multiview_dataset(
    file_dict: dict[str, Path | str],
    source_software: SourceSoftwareOrAuto = "auto",
    fps: float | None = None,
    **kwargs,
) -> xr.Dataset:
    """Load and merge data from multiple files representing different views.

    Parameters
    ----------
    file_dict
        A dict whose keys are the view names and values are the paths to load.
    source_software
        The source software of the files. If set to ``"auto"`` (default),
        it is inferred from the file format via :func:`infer_source_software`.
        Use :func:`get_supported_source_software` to list all registered
        source software names and their supported file suffixes.
    fps
        The number of frames per second in the video. If None (default),
        the ``time`` coordinates will be in frame numbers.
        This argument is ignored when ``source_software`` is "NWB" or
        "movement", as the frame rate will be directly read or estimated from
        metadata in the file.
    **kwargs
        Additional keyword arguments passed to the format-specific loader
        in :mod:`movement.io.load_poses` or :mod:`movement.io.load_bboxes`,
        or to :func:`xarray.load_dataset` for ``movement`` netCDF files.

    Returns
    -------
    xarray.Dataset
        ``movement`` dataset containing data concatenated along a new
        ``view`` dimension.

    See Also
    --------
    load_dataset : Load data from a single file.

    Notes
    -----
    The attributes of the resulting dataset will be taken from the first
    dataset specified in ``file_dict``. This is the default
    behaviour of :func:`xarray.concat` used under the hood.

    All input views must share identical ``time`` coordinates. If they
    do not, :func:`xarray.concat` raises a :class:`ValueError` naming
    the offending dimension. This is enforced via ``join="exact"``.

    """
    views_list = list(file_dict.keys())
    new_coord_views = xr.DataArray(views_list, dims="view")
    dataset_list = [
        load_dataset(f, source_software=source_software, fps=fps, **kwargs)
        for f in file_dict.values()
    ]
    return xr.concat(dataset_list, dim=new_coord_views, join="exact")


def rename_legacy_dimensions(ds: xr.Dataset) -> xr.Dataset:
    """Rename deprecated plural dimension names to singular form.

    Datasets created with ``movement`` versions prior to 0.17.0 used plural
    dimension names (``"keypoints"``, ``"individuals"``). This function
    renames them to the current singular convention (``"keypoint"``,
    ``"individual"``).

    If no legacy dimensions are found, the dataset is returned unchanged.

    .. deprecated:: 0.17.0
        This function is deprecated and will be removed in a future
        release. It is a temporary migration helper for datasets created
        with ``movement`` versions prior to 0.17.0.

    Parameters
    ----------
    ds
        A dataset containing legacy plural dimension names.

    Returns
    -------
    xarray.Dataset
        Dataset with dimension names updated to singular form.

    Examples
    --------
    Load a dataset created with ``movement`` < 0.17.0 and
    rename its dimensions to the current convention:

    >>> import xarray as xr
    >>> from movement.io.load import rename_legacy_dimensions
    >>> ds = xr.load_dataset("old_dataset.nc")
    >>> ds = rename_legacy_dimensions(ds)
    >>> ds.to_netcdf("new_dataset.nc")

    """
    warnings.warn(
        "`rename_legacy_dimensions` is deprecated and will be removed in "
        "a future release. It is a temporary migration helper for "
        "datasets created with `movement` versions prior to 0.17.0.",
        DeprecationWarning,
        stacklevel=2,
    )
    legacy_dim_rename = {
        "keypoints": "keypoint",
        "individuals": "individual",
    }
    rename_map = {
        old: new for old, new in legacy_dim_rename.items() if old in ds.dims
    }
    if rename_map:
        logger.info(
            "Renamed deprecated plural dimension names "
            f"{list(rename_map.keys())} to singular form: "
            f"{list(rename_map.values())}"
        )
        ds = ds.rename(rename_map)
    return ds


@register_loader("movement", file_validators=[ValidMovementNetCDF])
def _from_netcdf_file(file: str | Path, **kwargs) -> xr.Dataset:
    """Load a ``movement`` dataset from a movement netCDF (.nc) file.

    Parameters
    ----------
    file
        Path to the netCDF file containing the ``movement`` dataset.
    **kwargs
        Additional keyword arguments passed to :func:`xarray.load_dataset`.

    Returns
    -------
    xarray.Dataset
        ``movement`` dataset containing pose tracks or bounding box tracks,
        confidence scores, and associated metadata.
    """
    valid_file = cast("ValidMovementNetCDF", file)
    file_path = valid_file.file
    ds = xr.load_dataset(file_path, **kwargs)
    logger.info(f"Loaded dataset from {file_path}:\n{ds}")
    return ds
