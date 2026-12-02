from collections import Counter
from contextlib import nullcontext as does_not_raise
from typing import ClassVar

import numpy as np
import pytest
import xarray as xr
from attrs import define, field, validators
from pynwb import NWBFile
from requests_cache import Path

from movement.io import load

AUTO_SOURCE_SOFTWARE_CASES = [
    ("dlc_csv_file", "DeepLabCut/LightningPose"),
    ("lp_csv_file", "DeepLabCut/LightningPose"),
    ("dlc_h5_file", "DeepLabCut"),
    ("sleap_slp_file", "SLEAP"),
    ("sleap_analysis_file", "SLEAP"),
    ("anipose_csv_file", "Anipose"),
    ("via_tracks_csv", "VIA-tracks"),
    ("nwbfile_object", "NWB"),
    ("nwb_file", "NWB"),
    ("coco_keypoint_results_file_valid", "COCO"),
    ("valid_netcdf_file", "movement"),
]


@define
class StubValidFile:
    """A stub file validator for testing purposes."""

    suffixes: ClassVar[set[str]] = {".stub"}
    file: Path = field(converter=Path)
    loader_arg_to_validate: int = field(default=0, validator=validators.ge(0))


@define
class StubValidFileWithExtraKwargs(StubValidFile):
    """A stub file validator that also collects extra loader kwargs."""

    extra_kwargs: dict = field(factory=dict, kw_only=True)


@pytest.mark.parametrize(
    "file_validators, expected_file_type",
    [(None, str), (StubValidFile, StubValidFile)],
)
def test_register_loader_decorator(
    file_validators, expected_file_type, mocker
):
    """Test register_loader with and without file validators."""
    # Restore the registry after the test so StubSoftware doesn't leak
    mocker.patch.dict(load._LOADER_REGISTRY)

    @load.register_loader("StubSoftware", file_validators=file_validators)
    def stub_loader_fn(
        file: str, loader_arg_to_validate: int = 0
    ) -> xr.Dataset:
        """Stub loader function for testing."""
        ds = xr.Dataset({"loader_arg": (["x"], [loader_arg_to_validate])})
        ds.attrs["file"] = file
        return ds

    ds = stub_loader_fn("file.stub")
    assert "StubSoftware" in load._LOADER_REGISTRY
    assert load._LOADER_REGISTRY["StubSoftware"].loader is stub_loader_fn
    assert isinstance(ds.attrs["file"], expected_file_type)


@pytest.mark.parametrize(
    "source_software, loader_fn",
    [
        ("DeepLabCut", "movement.io.load_poses.from_dlc_file"),
        ("SLEAP", "movement.io.load_poses.from_sleap_file"),
        ("LightningPose", "movement.io.load_poses.from_lp_file"),
        ("Anipose", "movement.io.load_poses.from_anipose_file"),
        ("NWB", "movement.io.load_poses.from_nwb_file"),
        ("VIA-tracks", "movement.io.load_bboxes.from_via_tracks_file"),
        ("movement", "movement.io.load._from_netcdf_file"),
        ("Unknown", None),
    ],
)
@pytest.mark.parametrize("fps", [None, 30, 60.0])
def test_load_dataset_delegates_correctly(
    source_software, loader_fn, fps, mocker
):
    """Test load_dataset delegates to the correct loader function
    according to the source_software, forwarding any additional kwargs.
    """
    if source_software == "Unknown":
        with pytest.raises(ValueError, match="Unsupported source") as e:
            load.load_dataset("some_file", source_software)
        assert all(sw in str(e.value) for sw in load._LOADER_REGISTRY)
    else:
        mock_loader = mocker.patch(loader_fn)
        mocker.patch.dict(
            load._LOADER_REGISTRY,
            {
                source_software: load._LoaderEntry(
                    mock_loader, validated_loader=mock_loader
                )
            },
        )
        kwargs = {"extra_kwarg": "value"}
        if (
            source_software in load.FPS_FROM_FILE_SOURCE_SOFTWARE
            and fps is not None
        ):
            with pytest.warns(UserWarning, match="fps argument is ignored"):
                load.load_dataset("some_file", source_software, fps, **kwargs)
        else:
            load.load_dataset("some_file", source_software, fps, **kwargs)
        expected_call_args = (
            ("some_file", fps)
            if source_software not in load.FPS_FROM_FILE_SOURCE_SOFTWARE
            else ("some_file",)
        )
        mock_loader.assert_called_with(*expected_call_args, **kwargs)


@pytest.mark.parametrize(
    "file_fixture, source_software, params, expected_context",
    [
        ("via_tracks_csv", "VIA-tracks", {"fps": 30}, does_not_raise()),
        ("sleap_slp_file", "SLEAP", {"fps": 30}, does_not_raise()),
        ("dlc_h5_file", "DeepLabCut", {"fps": 30}, does_not_raise()),
        ("lp_csv_file", "LightningPose", {"fps": 30}, does_not_raise()),
        (
            "anipose_csv_file",
            "Anipose",
            {"fps": 30, "individual_name": "mouse"},
            does_not_raise(),
        ),
        (
            "coco_keypoint_results_file_valid",
            "COCO",
            {
                "fps": 30,
                "category_as_track": True,
                "use_frame_numbers_from_file": True,
            },
            does_not_raise(),
        ),
        ("valid_netcdf_file", "movement", None, does_not_raise()),
        (
            "valid_netcdf_file",
            "movement",
            {"drop_variables": ["confidence"]},
            pytest.raises(ValueError, match="Missing required data variables"),
        ),
        (
            "grouped_netcdf_file",
            "movement",
            {"group": "poses"},
            does_not_raise(),
        ),
        ("nwbfile_object", "NWB", None, does_not_raise()),
        (
            "dlc_csv_file",
            "SLEAP",
            None,
            pytest.raises(ValueError, match="Unsupported format"),
        ),
    ],
)
def test_load_dataset(
    file_fixture, source_software, params, expected_context, request
):
    """Test load_dataset with real files (from various source software)
    and parameters.

    The result are expected to be identical to calling the format-specific
    loader directly with the same parameters. This checks that the parameters
    are forwarded to it.
    """
    file_path = request.getfixturevalue(file_fixture)
    if file_fixture.startswith("nwb"):
        file_path = file_path()  # NWB fixture is a callable
    params = params or {}
    with expected_context:
        ds = load.load_dataset(file_path, source_software, **params)
        expected_ds = load._LOADER_REGISTRY[source_software].loader(
            file_path, **params
        )
        xr.testing.assert_identical(ds, expected_ds)


@pytest.mark.parametrize(
    "dataset_name, source_software",
    [
        ("DLC_single-wasp.predictions.h5", "DeepLabCut"),
        ("VIA_multiple-crabs_5-frames_labels.csv", "VIA-tracks"),
    ],
    ids=["Poses", "Bboxes"],
)
def test_load_multiview_dataset(dataset_name, source_software):
    """Test loading data from multiple files (representing
    different views).
    """
    view_names = ["view_0", "view_1"]
    file_path_dict = {
        view: pytest.DATA_PATHS.get(dataset_name) for view in view_names
    }
    multi_view_ds = load.load_multiview_dataset(
        file_path_dict, source_software=source_software
    )
    assert isinstance(multi_view_ds, xr.Dataset)
    assert "view" in multi_view_ds.dims
    assert multi_view_ds.view.values.tolist() == view_names


@pytest.mark.parametrize(
    "modify_second_view, should_raise",
    [
        (lambda ds: ds, False),
        (lambda ds: ds.isel(time=slice(0, -1)), True),
        (lambda ds: ds.assign_coords(time=ds["time"].values + 1.0), True),
    ],
    ids=["identical", "trimmed", "shifted"],
)
def test_load_multiview_dataset_strict_alignment(
    modify_second_view, should_raise, dlc_h5_file, mocker
):
    """Mismatched ``time`` coordinates across views must raise via
    xarray's ``join='exact'`` alignment.
    """
    real_ds = load.load_dataset(dlc_h5_file, source_software="DeepLabCut")
    mocker.patch(
        "movement.io.load.load_dataset",
        side_effect=[real_ds, modify_second_view(real_ds)],
    )
    file_dict = {"view_0": dlc_h5_file, "view_1": dlc_h5_file}
    expected = pytest.raises(ValueError) if should_raise else does_not_raise()
    with expected:
        load.load_multiview_dataset(file_dict, source_software="DeepLabCut")


@pytest.mark.parametrize(
    "validator_cls, expected_validator_kwargs",
    [
        (StubValidFile, {"loader_arg_to_validate": 10}),
        (
            StubValidFileWithExtraKwargs,
            {
                "loader_arg_to_validate": 10,
                "extra_kwargs": {"extra_arg": "value"},
            },
        ),
    ],
    ids=["named_fields_only", "with_extra_kwargs"],
)
def test_get_validator_kwargs(validator_cls, expected_validator_kwargs):
    """Test _get_validator_kwargs correctly extracts kwargs
    for file validators.

    Kwargs matching named validator fields (``loader_arg_to_validate``)
    are always forwarded. Remaining kwargs (``extra_arg``) are ignored
    by ``StubValidFile``, but collected into ``extra_kwargs`` by
    ``StubValidFileWithExtraKwargs``.
    """
    loader_kwargs = {"loader_arg_to_validate": 10, "extra_arg": "value"}
    validator_kwargs = load._get_validator_kwargs(
        validator_cls, loader_kwargs=loader_kwargs
    )
    assert validator_kwargs == expected_validator_kwargs


def test_build_suffix_map():
    """Test _build_suffix_map correctly builds a mapping from
    suffixes to validator classes.
    """
    suffix_map = load._build_suffix_map([StubValidFile])
    assert suffix_map == {".stub": StubValidFile}


def test_get_supported_source_software():
    """Test that get_supported_source_software returns a non-empty
    mapping whose keys match the loader registry and whose values
    are sets of file-suffix strings.
    """
    supported = load.get_supported_source_software()
    assert isinstance(supported, dict)
    assert set(supported) == set(load._LOADER_REGISTRY)
    for sw, suffixes in supported.items():
        assert suffixes == set(load._LOADER_REGISTRY[sw].suffix_validator_map)


@pytest.mark.parametrize(
    "file_fixture, expected_source_software", AUTO_SOURCE_SOFTWARE_CASES
)
def test_infer_source_software(
    file_fixture, expected_source_software, request, caplog
):
    """Test auto-detection of source_software works as expected
    and does not log validation errors when a match is found.
    """
    file_path = request.getfixturevalue(file_fixture)
    if file_fixture.startswith("nwb"):
        file_path = file_path()  # NWB fixture is a callable
    with caplog.at_level("ERROR"):
        inferred = load.infer_source_software(file_path)
    assert inferred == expected_source_software
    assert not caplog.records


def test_infer_source_software_raises_for_unsupported_format(
    wrong_extension_file,
):
    """Test inference fails for a file format not supported by load_dataset.

    Here we use a txt file, which is not one of our supported
    third-party formats, and hence doesn't have a corresponding file validator.
    """
    with pytest.raises(ValueError, match="Could not infer source_software"):
        load.infer_source_software(wrong_extension_file)


@pytest.mark.parametrize(
    "file_fixture, expected_source_software", AUTO_SOURCE_SOFTWARE_CASES
)
def test_load_dataset_auto_detects(
    file_fixture, expected_source_software, request
):
    """Test that load_dataset works with source_software='auto'.

    The resulting dataset should be identical to the one loaded with the
    explicitly specified expected_source_software.
    """
    file_path = request.getfixturevalue(file_fixture)
    if file_fixture.startswith("nwb"):
        file_path = file_path()  # NWB fixture is a callable

    auto_ds = load.load_dataset(file_path, source_software="auto")
    explicit_ds = load.load_dataset(
        file_path, source_software=expected_source_software
    )

    xr.testing.assert_identical(auto_ds, explicit_ds)


@pytest.mark.parametrize(
    "entrypoint", [load.infer_source_software, load.load_dataset]
)
@pytest.mark.parametrize(
    "file_fixture, diagnostic",
    [
        ("nonexistent_file", "does not exist"),
        ("fake_h5_file", "Could not open file as HDF5"),
    ],
)
def test_auto_detection_reports_validation_errors(
    entrypoint, file_fixture, diagnostic, request
):
    """Keep actionable errors from all matching-format validators."""
    file_path = request.getfixturevalue(file_fixture)
    with pytest.raises(
        ValueError, match="Could not infer source_software"
    ) as exc:
        entrypoint(file_path)
    message = str(exc.value)
    assert diagnostic in message
    assert "DeepLabCut:" in message
    assert "SLEAP:" in message


@pytest.mark.parametrize(
    "file_fixture", [case[0] for case in AUTO_SOURCE_SOFTWARE_CASES]
)
def test_load_dataset_validates_each_format_once(
    file_fixture, request, mocker
):
    """Reuse validation across inference, shared formats and loading."""
    file_path = request.getfixturevalue(file_fixture)
    if file_fixture.startswith("nwb"):
        file_path = file_path()
    validate = mocker.spy(load, "_validate_file")

    ds = load.load_dataset(file_path)

    assert isinstance(ds, xr.Dataset)
    suffix = ".nwb" if isinstance(file_path, NWBFile) else file_path.suffix
    validator_counts = Counter(
        call.args[1][suffix] for call in validate.call_args_list
    )
    assert validator_counts
    assert all(count == 1 for count in validator_counts.values())


def test_auto_detected_netcdf_preserves_loader_kwargs(grouped_netcdf_file):
    """Keep netCDF group selection and ignore fps after auto-detection."""
    with pytest.warns(UserWarning, match="fps argument is ignored"):
        auto_ds = load.load_dataset(grouped_netcdf_file, fps=30, group="poses")
    explicit_ds = load.load_dataset(
        grouped_netcdf_file, source_software="movement", group="poses"
    )

    xr.testing.assert_identical(auto_ds, explicit_ds)


def test_auto_detection_rejects_unrelated_matches(mocker):
    """Only the known DLC/LP ambiguity may select a loader."""
    mocker.patch.dict(load._LOADER_REGISTRY, clear=True)
    loader = mocker.Mock()
    for source_software in ("DeepLabCut", "SLEAP"):
        load.register_loader(source_software, file_validators=StubValidFile)(
            loader
        )

    with pytest.raises(ValueError, match="Could not infer source_software"):
        load.load_dataset("ambiguous.stub")
    loader.assert_not_called()


@pytest.mark.parametrize(
    "legacy_dims, new_dims, expect_log",
    [
        pytest.param(
            ("time", "space", "keypoints", "individuals"),
            ("time", "space", "keypoint", "individual"),
            True,
            id="both plural dims renamed",
        ),
        pytest.param(
            ("time", "space", "individuals"),
            ("time", "space", "individual"),
            True,
            id="only individuals renamed",
        ),
        pytest.param(
            ("time", "space", "keypoint", "individual"),
            ("time", "space", "keypoint", "individual"),
            False,
            id="already singular",
        ),
    ],
)
@pytest.mark.filterwarnings("ignore:.*is deprecated:DeprecationWarning")
def test_rename_legacy_dimensions(legacy_dims, new_dims, expect_log, caplog):
    """Test that rename_legacy_dimensions renames plural dims to singular."""
    ds = xr.Dataset(
        {
            "position": xr.DataArray(
                np.zeros([3] * len(legacy_dims)), dims=legacy_dims
            )
        },
    )
    result = load.rename_legacy_dimensions(ds)
    assert tuple(result.dims) == new_dims
    if expect_log:
        assert "Renamed deprecated plural dimension names" in caplog.text
    else:
        assert caplog.text == ""
