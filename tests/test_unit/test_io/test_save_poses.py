from contextlib import nullcontext as does_not_raise
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from movement.io import load_poses, save_poses

output_files = [
    {
        "file_fixture": "fake_h5_file",
        "to_dlc_file_expected_exception": pytest.raises(FileExistsError),
        "to_sleap_file_expected_exception": pytest.raises(FileExistsError),
        "to_lp_file_expected_exception": pytest.raises(FileExistsError),
        # invalid file path
    },
    {
        "file_fixture": "directory",
        "to_dlc_file_expected_exception": pytest.raises(IsADirectoryError),
        "to_sleap_file_expected_exception": pytest.raises(IsADirectoryError),
        "to_lp_file_expected_exception": pytest.raises(IsADirectoryError),
        # invalid file path
    },
    {
        "file_fixture": "wrong_extension_new_file",
        "to_dlc_file_expected_exception": pytest.raises(ValueError),
        "to_sleap_file_expected_exception": pytest.raises(ValueError),
        "to_lp_file_expected_exception": pytest.raises(ValueError),
        # invalid file path
    },
    {
        "file_fixture": "new_csv_file",
        "to_dlc_file_expected_exception": does_not_raise(),
        "to_sleap_file_expected_exception": pytest.raises(ValueError),
        "to_lp_file_expected_exception": does_not_raise(),
        # valid file path for dlc and lp, invalid for sleap
    },
    {
        "file_fixture": "new_h5_file",
        "to_dlc_file_expected_exception": does_not_raise(),
        "to_sleap_file_expected_exception": does_not_raise(),
        "to_lp_file_expected_exception": pytest.raises(ValueError),
        # valid file path for dlc and sleap, invalid for lp
    },
]

invalid_poses_datasets_and_exceptions = [
    ("not_a_dataset", TypeError),
    ("empty_dataset", ValueError),
    ("missing_var_poses_dataset", ValueError),
    ("missing_dim_poses_dataset", ValueError),
]


@pytest.fixture(params=output_files)
def output_file_params(request):
    """Return a dictionary containing parameters for testing saving
    valid pose datasets to DeepLabCut- or SLEAP-style files.
    """
    return request.param


@pytest.mark.parametrize(
    "ds, expected_exception",
    [
        (np.array([1, 2, 3]), pytest.raises(TypeError)),  # incorrect type
        (
            load_poses.from_dlc_file(
                pytest.DATA_PATHS.get("DLC_single-wasp.predictions.h5")
            ),
            does_not_raise(),
        ),  # valid dataset
        (
            load_poses.from_dlc_file(
                pytest.DATA_PATHS.get("DLC_two-mice.predictions.csv")
            ),
            does_not_raise(),
        ),  # valid dataset
        (
            load_poses.from_sleap_file(
                pytest.DATA_PATHS.get("SLEAP_single-mouse_EPM.analysis.h5")
            ),
            does_not_raise(),
        ),  # valid dataset
        (
            load_poses.from_sleap_file(
                pytest.DATA_PATHS.get(
                    "SLEAP_three-mice_Aeon_proofread.predictions.slp"
                )
            ),
            does_not_raise(),
        ),  # valid dataset
        (
            load_poses.from_lp_file(
                pytest.DATA_PATHS.get("LP_mouse-face_AIND.predictions.csv")
            ),
            does_not_raise(),
        ),  # valid dataset
    ],
)
def test_to_dlc_style_df(ds, expected_exception):
    """Test that converting a valid/invalid xarray dataset to
    a DeepLabCut-style pandas DataFrame returns the expected result.
    """
    with expected_exception as e:
        df = save_poses.to_dlc_style_df(ds, split_individuals=False)
        if e is None:  # valid input
            assert isinstance(df, pd.DataFrame)
            assert isinstance(df.columns, pd.MultiIndex)
            assert df.columns.names == [
                "scorer",
                "individuals",
                "bodyparts",
                "coords",
            ]


@pytest.mark.parametrize(
    "valid_poses_dataset",
    ["single_individual_array", "multi_individual_array"],
    indirect=True,
)
@pytest.mark.parametrize("split_individuals", [True, False])
def test_to_dlc_style_df_with_individual_confidence(
    valid_poses_dataset_with_individual_wise_confidence,
    split_individuals,
    caplog,
):
    """Test that datasets with individual-wise confidence scores can
    be converted to DLC-style DataFrame(s), for single- and
    multi-individual datasets, and both ``split_individuals`` settings.
    The individual-wise confidence values should be expanded (repeated)
    across all keypoints in the output DataFrame(s), and a warning
    should be logged.
    """
    ds = valid_poses_dataset_with_individual_wise_confidence
    df = save_poses.to_dlc_style_df(ds, split_individuals=split_individuals)
    assert "only supports keypoint-wise confidence scores" in caplog.text
    bodyparts = ds.coords["keypoint"].data.tolist()
    assert isinstance(df, dict if split_individuals else pd.DataFrame)
    for ind in ds.individual.values:
        expected = ds.confidence.sel(individual=ind).values
        sub_df = df[ind] if split_individuals else df
        for bp in bodyparts:
            col = (
                ("movement", bp, "likelihood")
                if split_individuals
                else ("movement", ind, bp, "likelihood")
            )
            actual = sub_df[col].to_numpy()
            np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize(
    "valid_poses_dataset",
    ["single_individual_array", "multi_individual_array"],
    indirect=True,
)
@pytest.mark.parametrize("split_individuals", [True, False])
def test_to_dlc_file_with_individual_confidence(
    valid_poses_dataset_with_individual_wise_confidence,
    split_individuals,
    tmp_path,
):
    """Test that datasets with individual-wise confidence scores can
    be exported to DLC format, for single- and multi-individual
    datasets, and both ``split_individuals`` settings.
    The exported DLC file should be created successfully.
    """
    ds = valid_poses_dataset_with_individual_wise_confidence
    save_poses.to_dlc_file(
        ds,
        tmp_path / "test.h5",
        split_individuals=split_individuals,
    )
    if split_individuals and ds.sizes["individual"] > 1:
        for ind in ds.individual.values:
            assert (tmp_path / f"test_{ind}.h5").is_file()
    else:
        assert (tmp_path / "test.h5").is_file()


def test_to_dlc_file_valid_dataset(
    output_file_params, valid_poses_dataset, request
):
    """Test that saving a valid pose dataset to a valid/invalid
    DeepLabCut-style file returns the appropriate errors.
    """
    with output_file_params.get("to_dlc_file_expected_exception"):
        file_fixture = output_file_params.get("file_fixture")
        val = request.getfixturevalue(file_fixture)
        file_path = val.get("file_path") if isinstance(val, dict) else val
        save_poses.to_dlc_file(valid_poses_dataset, file_path)


@pytest.mark.parametrize(
    "invalid_poses_dataset, expected_exception",
    invalid_poses_datasets_and_exceptions,
)
def test_to_dlc_file_invalid_dataset(
    invalid_poses_dataset, expected_exception, tmp_path, request
):
    """Test that saving an invalid pose dataset to a valid
    DeepLabCut-style file returns the appropriate errors.
    """
    ds = request.getfixturevalue(invalid_poses_dataset)
    with pytest.raises(expected_exception):
        save_poses.to_dlc_file(
            ds, tmp_path / "test.h5", split_individuals=False
        )


@pytest.mark.parametrize(
    "valid_poses_dataset",
    ["single_individual_array", "multi_individual_array"],
    indirect=True,
)
@pytest.mark.parametrize("split_individuals", [True, False])
def test_to_dlc_style_df_split_individuals(
    valid_poses_dataset, split_individuals
):
    """Test that the `split_individuals` argument affects the behaviour
    of the `to_dlc_style_df` function as expected.
    """
    df = save_poses.to_dlc_style_df(valid_poses_dataset, split_individuals)
    # Get the names of the individuals in the dataset
    ind_names = valid_poses_dataset.individual.values
    if not split_individuals:
        # this should produce a single df in multi-animal DLC format
        assert isinstance(df, pd.DataFrame)
        assert df.columns.names == [
            "scorer",
            "individuals",
            "bodyparts",
            "coords",
        ]
        assert all(
            [ind in df.columns.get_level_values("individuals")]
            for ind in ind_names
        )
    else:
        # this should produce a dict of dfs in single-animal DLC format
        assert isinstance(df, dict)
        for ind in ind_names:
            assert ind in df
            assert isinstance(df[ind], pd.DataFrame)
            assert df[ind].columns.names == [
                "scorer",
                "bodyparts",
                "coords",
            ]


@pytest.mark.parametrize(
    "valid_poses_dataset",
    ["single_individual_array", "multi_individual_array"],
    indirect=True,
)
@pytest.mark.parametrize(
    "split_individuals, expected_exception",
    [
        (True, does_not_raise()),
        (False, does_not_raise()),
        ("auto", does_not_raise()),
        ("1", pytest.raises(ValueError, match="boolean or 'auto'")),
    ],
)
def test_to_dlc_file_split_individuals(
    valid_poses_dataset,
    new_h5_file,
    split_individuals,
    expected_exception,
):
    """Test that the `split_individuals` argument affects the behaviour
    of the `to_dlc_file` function as expected.
    """
    with expected_exception:
        save_poses.to_dlc_file(
            valid_poses_dataset, new_h5_file, split_individuals
        )
        # Get the names of the individuals in the dataset
        ind_names = valid_poses_dataset.individual.values
        if split_individuals is True and len(ind_names) > 1:
            # this should save one file per individual, with the
            # individual's name appended to the file path
            assert not new_h5_file.is_file()
            for ind in ind_names:
                file_path_ind = Path(f"{new_h5_file.with_suffix('')}_{ind}.h5")
                assert file_path_ind.is_file()
                file_path_ind.unlink()
        else:
            # this should save a single file, at the given file path
            assert new_h5_file.is_file()
            for ind in ind_names:
                assert not Path(
                    f"{new_h5_file.with_suffix('')}_{ind}.h5"
                ).is_file()
            new_h5_file.unlink()


def test_to_lp_file_valid_dataset(
    output_file_params, valid_poses_dataset, request
):
    """Test that saving a valid pose dataset to a valid/invalid
    LightningPose-style file returns the appropriate errors.
    """
    with output_file_params.get("to_lp_file_expected_exception"):
        file_fixture = output_file_params.get("file_fixture")
        val = request.getfixturevalue(file_fixture)
        file_path = val.get("file_path") if isinstance(val, dict) else val
        save_poses.to_lp_file(valid_poses_dataset, file_path)


@pytest.mark.parametrize(
    "invalid_poses_dataset, expected_exception",
    invalid_poses_datasets_and_exceptions,
)
def test_to_lp_file_invalid_dataset(
    invalid_poses_dataset, expected_exception, tmp_path, request
):
    """Test that saving an invalid pose dataset to a valid
    LightningPose-style file returns the appropriate errors.
    """
    ds = request.getfixturevalue(invalid_poses_dataset)
    with pytest.raises(expected_exception):
        save_poses.to_lp_file(ds, tmp_path / "test.csv")


@pytest.mark.parametrize(
    "valid_poses_dataset",
    ["single_individual_array", "multi_individual_array"],
    indirect=True,
)
def test_to_lp_file_with_individual_confidence(
    valid_poses_dataset_with_individual_wise_confidence, tmp_path, caplog
):
    """Test that datasets with individual-wise confidence scores can
    be exported to LightningPose format, for single- and multi-individual
    datasets settings. The exported LightningPose file should be created
    successfully, and a warning should be logged.
    """
    ds = valid_poses_dataset_with_individual_wise_confidence
    save_poses.to_lp_file(ds, tmp_path / "test.csv")
    assert "only supports keypoint-wise confidence scores" in caplog.text
    if ds.sizes["individual"] > 1:
        for ind in ds.individual.values:
            assert (tmp_path / f"test_{ind}.csv").is_file()
    else:
        assert (tmp_path / "test.csv").is_file()


def test_to_sleap_analysis_file_valid_dataset(
    output_file_params, valid_poses_dataset, request
):
    """Test that saving a valid pose dataset to a valid/invalid
    SLEAP-style file returns the appropriate errors.
    """
    with output_file_params.get("to_sleap_file_expected_exception"):
        file_fixture = output_file_params.get("file_fixture")
        val = request.getfixturevalue(file_fixture)
        file_path = val.get("file_path") if isinstance(val, dict) else val
        save_poses.to_sleap_analysis_file(valid_poses_dataset, file_path)


@pytest.mark.parametrize(
    "dataset, expected_confidence_key",
    [
        ("valid_poses_dataset", "point_scores"),
        (
            "valid_poses_dataset_with_individual_wise_confidence",
            "instance_scores",
        ),
    ],
)
def test_to_sleap_analysis_file_confidence_scores(
    dataset, expected_confidence_key, new_h5_file, request
):
    """Test that saving to SLEAP analysis files a dataset with:
    - keypoint-wise confidence scores stores the scores in "point_scores"
    - individual-wise confidence scores stores the scores in "instance_scores"
    and that the other score array is filled with NaNs with the correct shape.
    """
    ds = request.getfixturevalue(dataset)
    save_poses.to_sleap_analysis_file(ds, new_h5_file)
    empty_shapes = {
        "point_scores": (
            ds.sizes["time"],
            ds.sizes["keypoint"],
            ds.sizes["individual"],
        ),
        "instance_scores": (ds.sizes["time"], ds.sizes["individual"]),
    }
    with h5py.File(new_h5_file, "r") as f:
        scores = {key: f[key][:].T for key in empty_shapes}
    empty_key = next(k for k in empty_shapes if k != expected_confidence_key)
    np.testing.assert_allclose(
        scores[expected_confidence_key], ds.confidence.values
    )
    np.testing.assert_array_equal(
        scores[empty_key], np.full(empty_shapes[empty_key], np.nan)
    )


@pytest.mark.parametrize(
    "dataset",
    [
        "valid_poses_dataset",
        "valid_poses_dataset_with_individual_wise_confidence",
    ],
)
@pytest.mark.parametrize("frame_indices", [[2, 3, 4], [2, 4, 7]])
@pytest.mark.parametrize("pad_start_frames", [True, False])
def test_to_sleap_analysis_file_frame_range(
    dataset,
    frame_indices,
    pad_start_frames,
    new_h5_file,
    request,
):
    """Test SLEAP export frame ranges, gaps, occupancy, and confidence."""
    ds = request.getfixturevalue(dataset).isel(time=frame_indices)
    ds = ds.assign_coords(time=np.asarray(frame_indices))
    first_output_frame = 0 if pad_start_frames else frame_indices[0]
    output_frames = np.arange(first_output_frame, frame_indices[-1] + 1)
    output_rows = np.asarray(frame_indices) - first_output_frame

    save_poses.to_sleap_analysis_file(
        ds, new_h5_file, pad_start_frames=pad_start_frames
    )

    with h5py.File(new_h5_file, "r") as f:
        n_frames = {
            key: f[key].shape[-1]
            for key in ["tracks", "point_scores", "instance_scores"]
        }
        n_frames["track_occupancy"] = f["track_occupancy"].shape[0]
        assert set(n_frames.values()) == {len(output_frames)}

        tracks = f["tracks"][:]
        expected_tracks = ds.position.data.transpose(3, 1, 2, 0)
        np.testing.assert_allclose(
            tracks[..., output_rows], expected_tracks, equal_nan=True
        )
        missing_rows = np.setdiff1d(np.arange(len(output_frames)), output_rows)
        np.testing.assert_array_equal(
            np.isnan(tracks[..., missing_rows]), True
        )

        expected_occupancy = (
            ds.position.notnull().any(["space", "keypoint"]).values.astype(int)
        )
        np.testing.assert_array_equal(
            f["track_occupancy"][output_rows], expected_occupancy
        )
        np.testing.assert_array_equal(f["track_occupancy"][missing_rows], 0)

        if "keypoint" in ds.confidence.dims:
            confidence = f["point_scores"][:]
            expected_confidence = ds.confidence.data.T
        else:
            confidence = f["instance_scores"][:]
            expected_confidence = ds.confidence.data.T
        np.testing.assert_allclose(
            confidence[..., output_rows], expected_confidence, equal_nan=True
        )
        np.testing.assert_array_equal(
            np.isnan(confidence[..., missing_rows]), True
        )


def test_to_sleap_analysis_file_pads_start_frames_by_default(
    valid_poses_dataset, new_h5_file
):
    """Test that SLEAP export pads non-zero starting frames by default."""
    ds = valid_poses_dataset.isel(time=[2, 4, 7]).assign_coords(time=[2, 4, 7])
    save_poses.to_sleap_analysis_file(ds, new_h5_file)

    with h5py.File(new_h5_file, "r") as f:
        assert f["tracks"].shape[-1] == 8
        np.testing.assert_allclose(
            f["tracks"][..., [2, 4, 7]],
            ds.position.data.transpose(3, 1, 2, 0),
        )


@pytest.mark.parametrize("pad_start_frames", [True, False])
@pytest.mark.parametrize("fps", [None, 30])
def test_to_sleap_analysis_file_roundtrip_frame_mapping(
    valid_poses_dataset, pad_start_frames, fps, new_h5_file
):
    """Test that SLEAP export and import preserve frame/time mapping."""
    frame_indices = np.array([2, 4, 7])
    ds = valid_poses_dataset.isel(time=frame_indices)
    if fps is None:
        ds = ds.assign_coords(time=frame_indices)
        output_frames = np.arange(
            0 if pad_start_frames else frame_indices[0], frame_indices[-1] + 1
        )
        expected_time = output_frames
        original_time = frame_indices
    else:
        ds = ds.assign_coords(time=frame_indices / fps).assign_attrs(
            fps=fps, time_unit="seconds"
        )
        output_frames = np.arange(
            0 if pad_start_frames else frame_indices[0], frame_indices[-1] + 1
        )
        expected_time = output_frames / fps
        original_time = frame_indices / fps

    save_poses.to_sleap_analysis_file(
        ds, new_h5_file, pad_start_frames=pad_start_frames
    )
    ds_loaded = load_poses.from_sleap_file(new_h5_file, fps=fps)
    expected = ds.assign_coords(time=original_time).reindex(time=expected_time)

    np.testing.assert_allclose(ds_loaded.time.values, expected_time)
    xr.testing.assert_allclose(ds_loaded.position, expected.position)
    xr.testing.assert_allclose(ds_loaded.confidence, expected.confidence)


@pytest.mark.parametrize(
    "invalid_poses_dataset, expected_exception",
    invalid_poses_datasets_and_exceptions,
)
def test_to_sleap_analysis_file_invalid_dataset(
    invalid_poses_dataset, expected_exception, new_h5_file, request
):
    """Test that saving an invalid pose dataset to a valid
    SLEAP-style file returns the appropriate errors.
    """
    ds = request.getfixturevalue(invalid_poses_dataset)
    with pytest.raises(expected_exception):
        save_poses.to_sleap_analysis_file(ds, new_h5_file)


@pytest.mark.parametrize(
    "dataset",
    [
        "valid_poses_dataset",
        "valid_poses_dataset_with_individual_wise_confidence",
    ],
)
@pytest.mark.parametrize("fps", [None, 30])
@pytest.mark.parametrize("pad_start_frames", [True, False])
def test_to_sleap_analysis_file_with_frame_gaps(
    dataset, fps, pad_start_frames, new_h5_file, request
):
    """Test that saving a dataset with a non-zero start frame and gaps
    between its frames to a SLEAP analysis file fills the missing frames
    with NaN (from frame 0 if ``pad_start_frames`` is True, otherwise
    from the first frame), and that the reloaded dataset has contiguous
    time coordinates with each original frame at its frame index.
    """
    # Frames 1, 3, 5, 7, 9
    ds = request.getfixturevalue(dataset).isel(time=slice(1, None, 2))
    original_frames = ds.time.values
    if fps is not None:
        ds = ds.assign_coords(time=ds.time / fps)
        ds.attrs.update({"fps": fps, "time_unit": "seconds"})
    save_poses.to_sleap_analysis_file(
        ds, new_h5_file, pad_start_frames=pad_start_frames
    )
    expected_frames = np.arange(0 if pad_start_frames else 1, 10)
    with h5py.File(new_h5_file, "r") as f:
        n_frames = {
            key: f[key].shape[-1]
            for key in ["tracks", "point_scores", "instance_scores"]
        }
        n_frames["track_occupancy"] = f["track_occupancy"].shape[0]
    assert set(n_frames.values()) == {len(expected_frames)}
    ds_loaded = load_poses.from_sleap_file(new_h5_file, fps=fps)
    np.testing.assert_allclose(
        ds_loaded.time.values,
        expected_frames / fps if fps else expected_frames,
    )
    is_original = np.isin(expected_frames, original_frames)
    for var in ["position", "confidence"]:
        np.testing.assert_allclose(
            ds_loaded[var].isel(time=is_original).values,
            ds[var].transpose(*ds_loaded[var].dims).values,
        )
        # Padded frames are NaN
        assert ds_loaded[var].isel(time=~is_original).isnull().all()


nwb_file_expectations_ind = {
    "default_kwargs-single_ind": {
        "nwbfile_kwargs": [
            {"session_description": "not set", "identifier": "id_0"}
        ],
        "processing_module_kwargs": [
            {"description": "processed behavioral data"}
        ],
        "subject_kwargs": [{"subject_id": "id_0"}],
        "pose_estimation_kwargs": [
            {"name": "PoseEstimation", "source_software": "test"}
        ],
        "skeleton_kwargs": [
            {"name": "skeleton_id_0", "nodes": ["centroid", "left", "right"]}
        ],
    },
    "default_kwargs-multi_ind": {
        "nwbfile_kwargs": [
            {"session_description": "not set", "identifier": "id_0"},
            {"session_description": "not set", "identifier": "id_1"},
        ],
        "processing_module_kwargs": [
            {"description": "processed behavioral data"},
            {"description": "processed behavioral data"},
        ],
        "subject_kwargs": [
            {"subject_id": "id_0"},
            {"subject_id": "id_1"},
        ],
        "pose_estimation_kwargs": [
            {"name": "PoseEstimation", "source_software": "test"},
            {"name": "PoseEstimation", "source_software": "test"},
        ],
        "skeleton_kwargs": [
            {"name": "skeleton_id_0", "nodes": ["centroid", "left", "right"]},
            {"name": "skeleton_id_1", "nodes": ["centroid", "left", "right"]},
        ],
    },
    "shared_kwargs-single_ind": {
        "nwbfile_kwargs": [
            {"session_description": "test session", "identifier": "subj0"}
        ],
        "processing_module_kwargs": [
            {"description": "processed behav for test session"}
        ],
        "subject_kwargs": [{"age": "P90D", "subject_id": "subj0"}],
        "pose_estimation_kwargs": [
            {"name": "subj0", "source_software": "other"}
        ],
        "skeleton_kwargs": [
            {"name": "skeleton0", "nodes": ["anchor", "left_ear", "right_ear"]}
        ],
    },
    "shared_kwargs-multi_ind": {
        "nwbfile_kwargs": [
            {"session_description": "test session", "identifier": "id_0"},
            {"session_description": "test session", "identifier": "id_1"},
        ],
        "processing_module_kwargs": [
            {"description": "processed behav for test session"},
            {"description": "processed behav for test session"},
        ],
        "subject_kwargs": [
            {"age": "P90D", "subject_id": "id_0"},
            {"age": "P90D", "subject_id": "id_1"},
        ],
        "pose_estimation_kwargs": [
            {"name": "id_0", "source_software": "other"},
            {"name": "id_1", "source_software": "other"},
        ],
        "skeleton_kwargs": [
            {"name": "id_0", "nodes": ["anchor", "left_ear", "right_ear"]},
            {"name": "id_1", "nodes": ["anchor", "left_ear", "right_ear"]},
        ],
    },
    "custom_kwargs-single_ind": {
        "nwbfile_kwargs": [
            {"session_description": "session subj0", "identifier": "subj0"}
        ],
        "processing_module_kwargs": [
            {"description": "processed behav for subj0"}
        ],
        "subject_kwargs": [{"age": "P90D", "subject_id": "subj0"}],
        "pose_estimation_kwargs": [
            {"name": "subj0", "source_software": "other0"}
        ],
        "skeleton_kwargs": [
            {"name": "skeleton_id_0", "nodes": ["node1", "node2", "node3"]}
        ],
    },
    "custom_kwargs-multi_ind": {
        "nwbfile_kwargs": [
            {"session_description": "session subj0", "identifier": "subj0"},
            {"session_description": "session subj1", "identifier": "subj1"},
        ],
        "processing_module_kwargs": [
            {"description": "processed behav for subj0"},
            {"description": "processed behav for subj1"},
        ],
        "subject_kwargs": [
            {"age": "P90D", "subject_id": "subj0"},
            {"age": "P91D", "subject_id": "subj1"},
        ],
        "pose_estimation_kwargs": [
            {"name": "subj0", "source_software": "other0"},
            {"name": "subj1", "source_software": "other1"},
        ],
        "skeleton_kwargs": [
            {"name": "skeleton_id_0", "nodes": ["node1", "node2", "node3"]},
            {"name": "skeleton_id_1", "nodes": ["node4", "node5", "node6"]},
        ],
    },
}


@pytest.mark.parametrize(
    "selection_fn",
    [
        lambda ds: ds.sel(individual="id_0"),
        lambda ds: ds,
    ],
    ids=["single_ind", "multi_ind"],
)
@pytest.mark.parametrize(
    "config",
    [None, "shared_nwb_config", "per_entity_nwb_config"],
    ids=["default_kwargs", "shared_kwargs", "custom_kwargs"],
)
def test_to_nwb_file_with_single_or_multi_ind_ds(
    selection_fn, config, valid_poses_dataset, request
):
    """Test that saving single-/multi-individual poses dataset to NWBFile(s)
    with various configurations correctly sets the per-individual
    NWBFile, Subject, PoseEstimation, and Skeleton attributes.
    """
    ds = selection_fn(valid_poses_dataset)
    config = request.getfixturevalue(config) if config else config
    test_id = request.node.callspec.id
    nwb_files = save_poses.to_nwb_file_object(ds, config)
    if ds.individual.size == 1:
        nwb_files = [nwb_files]
    actual_nwbfile_kwargs = []
    actual_processing_module_kwargs = []
    actual_subject_kwargs = []
    actual_pose_estimation_kwargs = []
    actual_skeleton_kwargs = []
    expected_nwbfile_kwargs = nwb_file_expectations_ind.get(test_id).get(
        "nwbfile_kwargs"
    )
    expected_processing_module_kwargs = nwb_file_expectations_ind.get(
        test_id
    ).get("processing_module_kwargs")
    expected_subject_kwargs = nwb_file_expectations_ind.get(test_id).get(
        "subject_kwargs"
    )
    expected_pose_estimation_kwargs = nwb_file_expectations_ind.get(
        test_id
    ).get("pose_estimation_kwargs")
    expected_skeleton_kwargs = nwb_file_expectations_ind.get(test_id).get(
        "skeleton_kwargs"
    )
    for expected_skeleton, expected_pe, nwb_file in zip(
        expected_skeleton_kwargs,
        expected_pose_estimation_kwargs,
        nwb_files,
        strict=True,
    ):
        processing_module = nwb_file.processing["behavior"]
        pose_estimation = processing_module[expected_pe["name"]]
        skeleton = processing_module["Skeletons"][expected_skeleton["name"]]
        actual_nwbfile_kwargs.append(
            {key: getattr(nwb_file, key) for key in expected_nwbfile_kwargs[0]}
        )
        actual_processing_module_kwargs.append(
            {
                key: getattr(processing_module, key)
                for key in expected_processing_module_kwargs[0]
            }
        )
        actual_subject_kwargs.append(
            {
                key: getattr(nwb_file.subject, key)
                for key in expected_subject_kwargs[0]
            }
        )
        actual_pose_estimation_kwargs.append(
            {
                key: getattr(pose_estimation, key)
                for key in expected_pose_estimation_kwargs[0]
            }
        )
        actual_skeleton_kwargs.append(
            {
                key: getattr(skeleton, key)
                for key in expected_skeleton_kwargs[0]
            }
        )
    assert actual_nwbfile_kwargs == expected_nwbfile_kwargs
    assert actual_processing_module_kwargs == expected_processing_module_kwargs
    assert actual_subject_kwargs == expected_subject_kwargs
    assert actual_pose_estimation_kwargs == expected_pose_estimation_kwargs
    assert actual_skeleton_kwargs == expected_skeleton_kwargs


nwb_file_expectations_keypoint = {
    "default_kwargs-single_keypoint": {
        "pose_estimation_series_kwargs": [
            {
                "reference_frame": "(0,0,0) corresponds to ...",
                "unit": "pixels",
                "name": "centroid",
            },
        ],
    },
    "default_kwargs-multi_keypoint": {
        "pose_estimation_series_kwargs": [
            {
                "reference_frame": "(0,0,0) corresponds to ...",
                "unit": "pixels",
                "name": "centroid",
            },
            {
                "reference_frame": "(0,0,0) corresponds to ...",
                "unit": "pixels",
                "name": "left",
            },
            {
                "reference_frame": "(0,0,0) corresponds to ...",
                "unit": "pixels",
                "name": "right",
            },
        ],
    },
    "shared_kwargs-single_keypoint": {
        "pose_estimation_series_kwargs": [
            {"reference_frame": "(0,0) is ...", "name": "anchor"}
        ],
    },
    "shared_kwargs-multi_keypoint": {
        "pose_estimation_series_kwargs": [
            {"reference_frame": "(0,0) is ...", "name": "centroid"},
            {"reference_frame": "(0,0) is ...", "name": "left"},
            {"reference_frame": "(0,0) is ...", "name": "right"},
        ],
    },
    "custom_kwargs-single_keypoint": {
        "pose_estimation_series_kwargs": [{"name": "anchor"}],
    },
    "custom_kwargs-multi_keypoint": {
        "pose_estimation_series_kwargs": [
            {"name": "anchor"},
            {"name": "left_ear"},
            {"name": "right"},
        ],
    },
}


@pytest.mark.parametrize(
    "selection_fn",
    [
        lambda ds: ds.sel(keypoint=["centroid"]),
        lambda ds: ds,
    ],
    ids=["single_keypoint", "multi_keypoint"],
)
@pytest.mark.parametrize(
    "config",
    [None, "shared_nwb_config", "per_entity_nwb_config"],
    ids=["default_kwargs", "shared_kwargs", "custom_kwargs"],
)
def test_to_nwb_file_with_single_or_multi_keypoint_ds(
    selection_fn, config, valid_poses_dataset, request
):
    """Test saving single-/multi-keypoint poses dataset to NWBFile(s) with
    various configurations correctly sets the per-keypoint PoseEstimationSeries
    attributes.
    """
    # Use single-individual dataset for simplicity
    ds = selection_fn(valid_poses_dataset).isel(individual=0)
    test_id = request.node.callspec.id
    config = request.getfixturevalue(config) if config else config
    nwb_file = save_poses.to_nwb_file_object(ds, config)
    pose_estimation_name = (
        "PoseEstimation" if "default" in test_id else "subj0"
    )
    expected_pes_kwargs = nwb_file_expectations_keypoint.get(test_id).get(
        "pose_estimation_series_kwargs"
    )
    actual_pes_kwargs = []
    for pes in nwb_file.processing["behavior"][
        pose_estimation_name
    ].pose_estimation_series.values():
        actual_pes_kwargs.append(
            {key: getattr(pes, key) for key in expected_pes_kwargs[0]}
        )
    assert actual_pes_kwargs == expected_pes_kwargs


def test_remove_unoccupied_tracks(valid_poses_dataset):
    """Test that removing unoccupied tracks from a valid pose dataset
    returns the expected result.
    """
    new_individuals = [f"id_{i}" for i in range(3)]
    # Add new individual with NaN data
    ds = valid_poses_dataset.reindex(individual=new_individuals)
    ds = save_poses._remove_unoccupied_tracks(ds)
    xr.testing.assert_equal(ds, valid_poses_dataset)
