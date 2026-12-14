import h5py
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from movement.io import load_dataset, load_poses, save_dataset, save_poses
from movement.kinematics import compute_speed


@pytest.fixture(params=["dlc.h5", "dlc.csv"])
def dlc_output_file(request, tmp_path):
    """Return the output file path for a DLC .h5 or .csv file."""
    return tmp_path / request.param


@pytest.fixture
def dataset_with_extra_variable(valid_poses_dataset):
    """Create a dataset with an additional variable non-essential to the
    movement dataset structure.
    """
    ds = valid_poses_dataset.copy()
    ds["speed"] = compute_speed(ds["position"])
    return ds


@pytest.fixture
def dataset_with_datetime_index(valid_poses_dataset):
    """Create a dataset with a pd.DateTimeIndex as the time coordinate."""
    ds = valid_poses_dataset.copy()
    timestamps = pd.date_range(
        start=pd.Timestamp.now(),
        periods=ds.sizes["time"],
        freq=pd.Timedelta(seconds=1),
    )
    ds.assign_coords(time=timestamps)
    return ds


@pytest.mark.parametrize(
    "dlc_poses_df", ["valid_dlc_poses_df", "valid_dlc_3d_poses_df"]
)
def test_load_and_save_dlc_style_df(dlc_poses_df, request):
    """Test that loading pose tracks from a DLC-style DataFrame and
    converting back to a DataFrame returns the same data values.
    """
    dlc_poses_df = request.getfixturevalue(dlc_poses_df)
    ds = load_poses.from_dlc_style_df(dlc_poses_df)
    df = save_poses.to_dlc_style_df(ds, split_individuals=False)
    np.testing.assert_allclose(df.values, dlc_poses_df.values)


def test_save_and_load_dlc_file(dlc_output_file, valid_poses_dataset):
    """Test that saving pose tracks to DLC .h5 and .csv files and then
    loading them back in returns the same Dataset.
    """
    save_poses.to_dlc_file(
        valid_poses_dataset, dlc_output_file, split_individuals=False
    )
    ds = load_poses.from_dlc_file(dlc_output_file)
    xr.testing.assert_allclose(ds, valid_poses_dataset)


def test_convert_sleap_to_dlc_file(sleap_file, dlc_output_file):
    """Test that pose tracks loaded from SLEAP .slp and .h5 files,
    when converted to DLC .h5 and .csv files and re-loaded return
    the same Datasets.
    """
    sleap_ds = load_poses.from_sleap_file(sleap_file)
    save_poses.to_dlc_file(sleap_ds, dlc_output_file, split_individuals=False)
    dlc_ds = load_poses.from_dlc_file(dlc_output_file)
    xr.testing.assert_allclose(sleap_ds, dlc_ds)


@pytest.mark.parametrize(
    "dataset",
    [
        "valid_poses_dataset",
        "valid_poses_dataset_with_individual_wise_confidence",
    ],
)
def test_save_and_load_sleap_file(dataset, new_h5_file, request):
    """Test that saving pose tracks with keypoint- and individual-wise
    confidence to SLEAP-style .h5 analysis files and then loading them
    back in returns the same Dataset.
    """
    ds_saved = request.getfixturevalue(dataset)
    save_poses.to_sleap_analysis_file(ds_saved, new_h5_file)
    ds_loaded = load_poses.from_sleap_file(new_h5_file)
    xr.testing.assert_allclose(ds_saved, ds_loaded)


@pytest.mark.parametrize("pad_start_frames", [True, False])
def test_save_and_load_sleap_file_with_nonzero_start(
    valid_poses_dataset, pad_start_frames, new_h5_file
):
    """Test SLEAP round-trip loading with a non-zero starting frame."""
    frame_indices = np.array([2, 4, 7])
    ds = valid_poses_dataset.isel(time=frame_indices).assign_coords(
        time=frame_indices
    )
    first_frame = 0 if pad_start_frames else frame_indices[0]
    expected = ds.reindex(time=np.arange(first_frame, frame_indices[-1] + 1))

    save_poses.to_sleap_analysis_file(
        ds, new_h5_file, pad_start_frames=pad_start_frames
    )
    ds_loaded = load_poses.from_sleap_file(new_h5_file)

    xr.testing.assert_allclose(ds_loaded.position, expected.position)
    np.testing.assert_array_equal(ds_loaded.time, expected.time)


@pytest.mark.parametrize(
    "sleap_h5_file, fps",
    [
        ("SLEAP_single-mouse_EPM.analysis.h5", 30),
        ("SLEAP_three-mice_Aeon_proofread.analysis.h5", None),
        ("SLEAP_three-mice_Aeon_mixed-labels.analysis.h5", 50),
    ],
)
def test_to_sleap_analysis_file_returns_same_h5_file_content(
    sleap_h5_file, fps, new_h5_file
):
    """Test that saving pose tracks (loaded from a SLEAP analysis
    file) to a SLEAP-style .h5 analysis file returns the same file
    contents.
    """
    sleap_h5_file_path = pytest.DATA_PATHS.get(sleap_h5_file)
    ds = load_poses.from_sleap_file(sleap_h5_file_path, fps=fps)
    save_poses.to_sleap_analysis_file(ds, new_h5_file)

    with (
        h5py.File(ds.source_file, "r") as file_in,
        h5py.File(new_h5_file, "r") as file_out,
    ):
        assert set(file_in.keys()) == set(file_out.keys())
        keys = [
            "track_occupancy",
            "tracks",
            "point_scores",
        ]
        for key in keys:
            np.testing.assert_allclose(file_in[key][:], file_out[key][:])


@pytest.mark.parametrize(
    "file",
    [
        "DLC_single-wasp.predictions.h5",
        "DLC_two-mice.predictions.csv",
        "SLEAP_single-mouse_EPM.analysis.h5",
        "SLEAP_three-mice_Aeon_proofread.predictions.slp",
    ],
)
def test_to_sleap_analysis_file_source_file(file, new_h5_file):
    """Test that saving pose tracks (loaded from valid source files)
    to a SLEAP-style .h5 analysis file stores the .slp labels path
    only when the source file is a .slp file.
    """
    file_path = pytest.DATA_PATHS.get(file)
    if file.startswith("DLC"):
        ds = load_poses.from_dlc_file(file_path)
    else:
        ds = load_poses.from_sleap_file(file_path)
    save_poses.to_sleap_analysis_file(ds, new_h5_file)

    with h5py.File(new_h5_file, "r") as f:
        if file_path.suffix == ".slp":
            assert file_path.name in f["labels_path"][()].decode()
        else:
            assert f["labels_path"][()].decode() == ""


def test_save_and_load_nwb_file(valid_poses_dataset):
    """Test that saving pose tracks to NWBFile and then loading
    the file back in returns the same Dataset.
    """
    nwb_files = save_poses.to_nwb_file_object(valid_poses_dataset)
    ds_singles = [load_poses.from_nwb_file(nwb_file) for nwb_file in nwb_files]
    ds = xr.merge(ds_singles, join="outer", compat="no_conflicts")
    # Change expected differences to match valid_poses_dataset
    ds["time"] = ds.time.astype(int)
    ds.attrs["time_unit"] = valid_poses_dataset.attrs["time_unit"]
    ds.attrs["source_file"] = valid_poses_dataset.attrs["source_file"]
    del ds.attrs["fps"]
    xr.testing.assert_allclose(ds, valid_poses_dataset)


@pytest.mark.parametrize(
    "source_software, filename, dataset_fixture",
    [
        ("DeepLabCut", "dataset.h5", "valid_poses_dataset"),
        ("SLEAP", "dataset.h5", "valid_poses_dataset"),
        ("VIA-tracks", "dataset.csv", "valid_bboxes_dataset"),
        ("NWB", "dataset.nwb", "valid_poses_dataset"),
    ],
)
def test_save_dataset_and_load_dataset_roundtrip(
    source_software, filename, dataset_fixture, request, tmp_path
):
    """Test that save_dataset followed by load_dataset returns an equivalent
    dataset across supported formats.

    Note: Because DLC single-individual format omits the "individuals" column,
    saving a single-individual dataset in DLC format will not preserve the
    individual ID when reloaded. The DLC case passes here only because the
    dataset fixture uses the same default ID (`id_0`) that is assigned on load.
    """
    # Reduce to single individual for simplicity
    ds = request.getfixturevalue(dataset_fixture).isel(individual=[0])
    file_path = tmp_path / filename
    save_dataset(ds, file_path, target_software=source_software)
    loaded = load_dataset(file_path, source_software=source_software)
    xr.testing.assert_allclose(loaded, ds)


@pytest.mark.parametrize(
    "dataset",
    [
        "valid_poses_dataset",
        "valid_poses_dataset_with_nan",
        "valid_bboxes_dataset",  # time unit is in frames
        "valid_bboxes_dataset_in_seconds",
        "valid_bboxes_dataset_with_nan",
        "dataset_with_extra_variable",
        "dataset_with_datetime_index",
    ],
)
@pytest.mark.parametrize("engine", ["netcdf4", "scipy", "h5netcdf"])
def test_save_and_load_netcdf(dataset, engine, tmp_path, request):
    """Test that saving a movement dataset (via ``save_dataset``) to a
    NetCDF file and then loading it back returns the same Dataset,
    including any extra variables.

    NetCDF has no registered ``load_dataset`` loader yet, so we load
    back with ``xr.load_dataset``. We test across all 3 NetCDF engines
    supported by xarray.
    """
    ds = request.getfixturevalue(dataset)
    netcdf_file = tmp_path / "test_dataset.nc"
    save_dataset(ds, netcdf_file, engine=engine)
    loaded_ds = xr.load_dataset(netcdf_file)
    xr.testing.assert_identical(loaded_ds, ds)
