"""Valid and invalid file fixtures.

Notes
-----
- NWB file fixtures are in tests/fixtures/nwb.py.
- COCO file fixtures are in tests/fixtures/coco.py.

"""

import os
from pathlib import Path
from unittest.mock import mock_open, patch

import h5py
import numpy as np
import pandas as pd
import pytest
from sleap_io.io.slp import read_labels, write_labels
from sleap_io.model.labels import LabeledFrame, Labels


# ------------------ Generic file fixtures ----------------------
@pytest.fixture
def unreadable_file(tmp_path):
    """Return the path to an unreadable .h5 file."""
    file_path = tmp_path / "unreadable.h5"
    file_mock = mock_open()
    file_mock.return_value.read.side_effect = PermissionError
    with (
        patch("builtins.open", side_effect=file_mock),
        patch.object(Path, "exists", return_value=True),
    ):
        yield file_path


@pytest.fixture
def unwriteable_file(tmp_path):
    """Return the path to an unwriteable .h5 file."""
    unwriteable_dir = tmp_path / "no_write"
    unwriteable_dir.mkdir()
    original_access = os.access

    def mock_access(path, mode):
        if path == unwriteable_dir and mode == os.W_OK:
            return False
        # Ensure that the original access function is called
        # for all other cases
        return original_access(path, mode)

    with patch("os.access", side_effect=mock_access):
        file_path = unwriteable_dir / "unwriteable.h5"
        yield file_path


@pytest.fixture
def wrong_extension_file(tmp_path):
    """Return the path to a file with unsupported extension."""
    file_path = tmp_path / "wrong_extension.txt"
    with open(file_path, "w") as f:
        f.write("")
    return file_path


@pytest.fixture
def nonexistent_file(tmp_path):
    """Return the path to a nonexistent file."""
    file_path = tmp_path / "nonexistent.h5"
    return file_path


@pytest.fixture
def data_as_list_h5_file(tmp_path):
    """Return the path to a .h5 file with "data_as_list" dataset."""
    file_path = tmp_path / "no_dataframe.h5"
    with h5py.File(file_path, "w") as f:
        f.create_dataset("data_as_list", data=[1, 2, 3])
    return file_path


@pytest.fixture
def fake_h5_file(tmp_path):
    """Return the path to a .h5 file that is not in HDF5 format."""
    file_path = tmp_path / "fake.h5"
    with open(file_path, "w") as f:
        f.write("")
    return file_path


@pytest.fixture
def invalid_single_individual_csv_file(tmp_path):
    """Return the path to a fake single-individual .csv file."""
    file_path = tmp_path / "fake_single_individual.csv"
    with open(file_path, "w") as f:
        f.write("scorer,columns\nsome,columns\ncoords,columns\n")
        f.write("1,2")
    return file_path


@pytest.fixture
def invalid_multi_individual_csv_file(tmp_path):
    """Return the path to a fake multi-individual .csv file."""
    file_path = tmp_path / "fake_multi_individual.csv"
    with open(file_path, "w") as f:
        f.write(
            "scorer,columns\nindividuals,columns\nbodyparts,columns\nsome,columns\n"
        )
        f.write("1,2")
    return file_path


@pytest.fixture
def wrong_extension_new_file(tmp_path):
    """Return the path to a new file with unsupported extension."""
    return tmp_path / "wrong_extension_new_file.txt"


@pytest.fixture
def directory(tmp_path):
    """Return the path to a directory."""
    file_path = tmp_path / "directory"
    file_path.mkdir()
    return file_path


@pytest.fixture
def readable_csv_file(tmp_path):
    """Return the path to a readable .csv file."""
    file_path = tmp_path / "readable.csv"
    with open(file_path, "w") as f:
        f.write("header1,header2\n1,2\n3,4")
    return file_path


@pytest.fixture
def new_h5_file(tmp_path):
    """Return the path to a new .h5 file."""
    return tmp_path / "new_file.h5"


@pytest.fixture
def new_csv_file(tmp_path):
    """Return the path to a new .csv file."""
    return tmp_path / "new_file.csv"


# ---------------- Anipose file fixtures ----------------------------
@pytest.fixture
def missing_keypoint_columns_anipose_csv_file(tmp_path):
    """Return the path to a single-individual anipose .csv file
    missing the z-coordinate of keypoint kp0 "kp0_z".
    """
    file_path = tmp_path / "missing_keypoint_columns.csv"
    columns = [
        "fnum",
        "center_0",
        "center_1",
        "center_2",
        "M_00",
        "M_01",
        "M_02",
        "M_10",
        "M_11",
        "M_12",
        "M_20",
        "M_21",
        "M_22",
    ]
    # Here we are missing kp0_z:
    columns.extend(["kp0_x", "kp0_y", "kp0_score", "kp0_error", "kp0_ncams"])
    with open(file_path, "w") as f:
        f.write(",".join(columns))
        f.write("\n")
        f.write(",".join(["1"] * len(columns)))
    return file_path


@pytest.fixture
def spurious_column_anipose_csv_file(tmp_path):
    """Return the path to a single-individual anipose .csv file
    with an unexpected column.
    """
    file_path = tmp_path / "spurious_column.csv"
    columns = [
        "fnum",
        "center_0",
        "center_1",
        "center_2",
        "M_00",
        "M_01",
        "M_02",
        "M_10",
        "M_11",
        "M_12",
        "M_20",
        "M_21",
        "M_22",
    ]
    columns.extend(["funny_column"])
    with open(file_path, "w") as f:
        f.write(",".join(columns))
        f.write("\n")
        f.write(",".join(["1"] * len(columns)))
    return file_path


# ---------------- DeepLabCut file fixtures ----------------------------
@pytest.fixture
def dlc_h5_file():
    """Return the path to a DeepLabCut .h5 file."""
    return pytest.DATA_PATHS.get("DLC_single-wasp.predictions.h5")


@pytest.fixture
def dlc_csv_file():
    """Return the path to a DeepLabCut .csv file."""
    return pytest.DATA_PATHS.get("DLC_single-wasp.predictions.csv")


@pytest.fixture
def dlc_csv_file_with_uniquebodyparts(tmp_path):
    """Return the path to a multi-animal DLC .csv with uniquebodyparts.

    Mimics a DLC project with 5 tracked individuals (bird1-5), each
    with 3 multi-animal bodyparts (leftwing, rightwing, middle), plus
    3 uniquebodyparts (boatBL, boatBR, boatTip) assigned to a "single"
    pseudo-individual. The resulting DataFrame has a ragged multi-index:
    not every individual has every bodypart.

    Uses 10 data rows so that a silent reshape in ``from_dlc_style_df``
    produces exactly 5 corrupted frames (10 * 18 * 3 = 5 * 36 * 3).
    """
    file_path = tmp_path / "dlc_uniquebodyparts.csv"
    df = _build_dlc_df_with_uniquebodyparts(n_frames=10)
    df.to_csv(file_path)
    return file_path


def _build_dlc_df_with_uniquebodyparts(
    n_frames: int,
) -> pd.DataFrame:
    """Build a DLC-style DataFrame with uniquebodyparts."""
    scorer = "fake_scorer"
    individuals = ["bird1", "bird2", "bird3", "bird4", "bird5"]
    multi_bodyparts = ["leftwing", "rightwing", "middle"]
    unique_bodyparts = ["boatBL", "boatBR", "boatTip"]

    tuples = [
        (scorer, ind, bp, c)
        for ind in individuals
        for bp in multi_bodyparts
        for c in ("x", "y", "likelihood")
    ] + [
        (scorer, "single", bp, c)
        for bp in unique_bodyparts
        for c in ("x", "y", "likelihood")
    ]
    columns = pd.MultiIndex.from_tuples(
        tuples,
        names=["scorer", "individuals", "bodyparts", "coords"],
    )

    frames = np.arange(n_frames, dtype=float)
    data = np.full((n_frames, len(tuples)), np.nan)

    # Multi-animal bodyparts: linear motion per individual
    for i in range(len(individuals)):
        for j in range(len(multi_bodyparts)):
            col = (i * len(multi_bodyparts) + j) * 3
            data[:, col] = 100 * (i + 1) + frames
            data[:, col + 1] = 200 * (i + 1) + 50 * j + frames * 0.5
            data[:, col + 2] = 0.99

    # Unique bodyparts: fixed positions
    fixed_xy = [(500, 500), (600, 500), (550, 450)]
    base = len(individuals) * len(multi_bodyparts) * 3
    for k, (fx, fy) in enumerate(fixed_xy):
        col = base + k * 3
        data[:, col] = fx
        data[:, col + 1] = fy
        data[:, col + 2] = 0.99

    return pd.DataFrame(data, columns=columns, index=range(n_frames))


@pytest.fixture
def lp_csv_file():
    """Return the path to a LightningPose .csv file."""
    return pytest.DATA_PATHS.get("LP_mouse-face_AIND.predictions.csv")


# ---------------- SLEAP file fixtures ----------------------------
@pytest.fixture(
    params=[
        "SLEAP_single-mouse_EPM.analysis.h5",
        "SLEAP_single-mouse_EPM.predictions.slp",
        "SLEAP_three-mice_Aeon_proofread.analysis.h5",
        "SLEAP_three-mice_Aeon_proofread.predictions.slp",
        "SLEAP_three-mice_Aeon_mixed-labels.analysis.h5",
        "SLEAP_three-mice_Aeon_mixed-labels.predictions.slp",
    ]
)
def sleap_file(request):
    """Return the path to a SLEAP .h5 or .slp file."""
    return pytest.DATA_PATHS.get(request.param)


@pytest.fixture
def sleap_slp_file():
    """Return the path to a SLEAP .slp file."""
    return pytest.DATA_PATHS.get(
        "SLEAP_three-mice_Aeon_proofread.predictions.slp"
    )


@pytest.fixture
def sleap_analysis_file():
    """Return the path to a SLEAP analysis .h5 file."""
    return pytest.DATA_PATHS.get("SLEAP_three-mice_Aeon_proofread.analysis.h5")


@pytest.fixture
def sleap_slp_file_without_tracks(tmp_path):
    """Mock and return the path to a SLEAP .slp file without tracks."""
    sleap_file = pytest.DATA_PATHS.get(
        "SLEAP_single-mouse_EPM.predictions.slp"
    )
    labels = read_labels(sleap_file)
    file_path = tmp_path / "track_is_none.slp"
    lfs = []
    for lf in labels.labeled_frames:
        instances = []
        for inst in lf.instances:
            inst.track = None
            inst.tracking_score = 0
            instances.append(inst)
        lfs.append(
            LabeledFrame(
                video=lf.video, frame_idx=lf.frame_idx, instances=instances
            )
        )
    write_labels(
        file_path,
        Labels(
            labeled_frames=lfs,
            videos=labels.videos,
            skeletons=labels.skeletons,
        ),
    )
    return file_path


@pytest.fixture
def sleap_h5_file_without_tracks(tmp_path):
    """Mock and return the path to a SLEAP .h5 file without tracks."""
    sleap_file = pytest.DATA_PATHS.get("SLEAP_single-mouse_EPM.analysis.h5")
    file_path = tmp_path / "track_is_none.h5"
    with h5py.File(sleap_file, "r") as f1, h5py.File(file_path, "w") as f2:
        for key in list(f1.keys()):
            if key == "track_names":
                f2.create_dataset(key, data=[])
            else:
                f1.copy(key, f2, name=key)
    return file_path


@pytest.fixture(
    params=[
        "sleap_h5_file_without_tracks",
        "sleap_slp_file_without_tracks",
    ]
)
def sleap_file_without_tracks(request):
    """Fixture to parametrize the SLEAP files without tracks."""
    return request.getfixturevalue(request.param)


# ---------------- VIA tracks CSV file fixtures ----------------------------
via_tracks_csv_file_valid_header = (
    "filename,file_size,file_attributes,region_count,"
    "region_id,region_shape_attributes,region_attributes\n"
)


@pytest.fixture
def via_tracks_csv():
    """Return the path to a VIA tracks .csv file."""
    return pytest.DATA_PATHS.get("VIA_single-crab_MOCA-crab-1.csv")


@pytest.fixture
def via_tracks_csv_factory(tmp_path, request):
    """Return the file path for a VIA tracks .csv file with
    content defined by the given fixture name.
    """

    def _via_tracks_csv_factory(content):
        file_path = tmp_path / "test_via_tracks.csv"
        with open(file_path, "w") as f:
            f.write(request.getfixturevalue(content))
        return file_path

    return _via_tracks_csv_factory


@pytest.fixture
def via_invalid_header():
    """Return the content of a VIA tracks .csv file with invalid header."""
    return "filename,file_size,file_attributes\n1,2,3"


@pytest.fixture
def via_frame_number_in_file_attribute_not_integer():
    """Return the content of a VIA tracks .csv file with invalid frame
    number defined as file_attribute.
    """
    return (
        via_tracks_csv_file_valid_header
        + "04.09.2023-04-Right_RE_test_frame_A.png,"
        "26542080,"
        '"{""clip"":123, ""frame"":""FOO""}",'  # frame number is a string
        "1,"
        "0,"
        '"{""name"":""rect"",""x"":526.236,""y"":393.281,""width"":46,""height"":38}",'
        '"{""track"":""71""}"'
    )


@pytest.fixture
def via_frame_number_in_filename_wrong_pattern():
    """Return the content of a VIA tracks .csv file with invalid frame
    number defined in the frame's filename.
    """
    return (
        via_tracks_csv_file_valid_header
        + "04.09.2023-04-Right_RE_test_frame_1.png,"  # frame not zero-padded
        "26542080,"
        '"{""clip"":123}",'
        "1,"
        "0,"
        '"{""name"":""rect"",""x"":526.236,""y"":393.281,""width"":46,""height"":38}",'
        '"{""track"":""71""}"'
    )


@pytest.fixture
def via_more_frame_numbers_than_filenames():
    """Return the content of a VIA tracks .csv file with more
    frame numbers than filenames.
    """
    return (
        via_tracks_csv_file_valid_header + "04.09.2023-04-Right_RE_test.png,"
        "26542080,"
        '"{""clip"":123, ""frame"":24}",'
        "1,"
        "0,"
        '"{""name"":""rect"",""x"":526.236,""y"":393.281,""width"":46,""height"":38}",'
        '"{""track"":""71""}"'
        "\n"
        "04.09.2023-04-Right_RE_test.png,"  # same filename as previous row
        "26542080,"
        '"{""clip"":123, ""frame"":25}",'  # different frame number
        "1,"
        "0,"
        '"{""name"":""rect"",""x"":526.236,""y"":393.281,""width"":46,""height"":38}",'
        '"{""track"":""71""}"'
    )


@pytest.fixture
def via_less_frame_numbers_than_filenames():
    """Return the content of a VIA tracks .csv file with with less
    frame numbers than filenames.
    """
    return (
        via_tracks_csv_file_valid_header + "04.09.2023-04-Right_RE_test_A.png,"
        "26542080,"
        '"{""clip"":123, ""frame"":24}",'
        "1,"
        "0,"
        '"{""name"":""rect"",""x"":526.236,""y"":393.281,""width"":46,""height"":38}",'
        '"{""track"":""71""}"'
        "\n"
        "04.09.2023-04-Right_RE_test_B.png,"  # different filename
        "26542080,"
        '"{""clip"":123, ""frame"":24}",'  # same frame as previous row
        "1,"
        "0,"
        '"{""name"":""rect"",""x"":526.236,""y"":393.281,""width"":46,""height"":38}",'
        '"{""track"":""71""}"'
    )


@pytest.fixture
def via_region_shape_attribute_not_rect():
    """Return the content of a VIA tracks .csv file with invalid shape in
    region_shape_attributes.
    """
    return (
        via_tracks_csv_file_valid_header
        + "04.09.2023-04-Right_RE_test_frame_01.png,"
        "26542080,"
        '"{""clip"":123}",'
        "1,"
        "0,"
        '"{""name"":""circle"",""cx"":1049,""cy"":1006,""r"":125}",'
        '"{""track"":""71""}"'
    )  # annotation of circular shape


@pytest.fixture
def via_region_shape_attribute_missing_x():
    """Return the content of a VIA tracks .csv file with missing `x` key in
    region_shape_attributes.
    """
    return (
        via_tracks_csv_file_valid_header
        + "04.09.2023-04-Right_RE_test_frame_01.png,"
        "26542080,"
        '"{""clip"":123}",'
        "1,"
        "0,"
        '"{""name"":""rect"",""y"":393.281,""width"":46,""height"":38}",'
        '"{""track"":""71""}"'
    )  # region_shape_attributes is missing ""x"" key


@pytest.fixture
def via_region_attribute_missing_track():
    """Return the content of a VIA tracks .csv file with missing track
    attribute in region_attributes.
    """
    return (
        via_tracks_csv_file_valid_header
        + "04.09.2023-04-Right_RE_test_frame_01.png,"
        "26542080,"
        '"{""clip"":123}",'
        "1,"
        "0,"
        '"{""name"":""rect"",""x"":526.236,""y"":393.281,""width"":46,""height"":38}",'
        '"{""foo"":""71""}"'  # missing ""track""
    )


@pytest.fixture
def via_track_id_not_castable_as_int():
    """Return the content of a VIA tracks .csv file with a track ID
    attribute not castable as an integer.
    """
    return (
        via_tracks_csv_file_valid_header
        + "04.09.2023-04-Right_RE_test_frame_01.png,"
        "26542080,"
        '"{""clip"":123}",'
        "1,"
        "0,"
        '"{""name"":""rect"",""x"":526.236,""y"":393.281,""width"":46,""height"":38}",'
        '"{""track"":""FOO""}"'  # ""track"" not castable as int
    )


@pytest.fixture
def via_track_ids_not_unique_per_frame():
    """Return the content of a VIA tracks .csv file with a track ID
    that appears twice in the same frame.
    """
    return (
        via_tracks_csv_file_valid_header
        + "04.09.2023-04-Right_RE_test_frame_01.png,"
        "26542080,"
        '"{""clip"":123}",'
        "1,"
        "0,"
        '"{""name"":""rect"",""x"":526.236,""y"":393.281,""width"":46,""height"":38}",'
        '"{""track"":""71""}"'
        "\n"
        "04.09.2023-04-Right_RE_test_frame_01.png,"
        "26542080,"
        '"{""clip"":123}",'
        "1,"
        "0,"
        '"{""name"":""rect"",""x"":2567.627,""y"":466.888,""width"":40,""height"":37}",'
        '"{""track"":""71""}"'  # same track ID as the previous row
    )


@pytest.fixture
def via_non_consecutive_frame_numbers():
    """Return the content of a VIA tracks .csv file with a single
    individual tracked in frames 10, 15 and 20.

    The frame numbers neither start at 0 nor are consecutive.
    As a result, this fixture allows us to test both the offset applied
    to the frame numbers and the preservation of the gaps between them.
    """
    rows = [
        (
            f"04.09.2023-04-Right_RE_test_frame_{frame}.png,"
            "26542080,"
            f'"{{""clip"":123, ""frame"":{frame}}}",'
            "1,"
            "0,"
            '"{""name"":""rect"",""x"":526.236,""y"":393.281,'
            '""width"":46,""height"":38}",'
            '"{""track"":""71""}"'
        )
        for frame in [10, 15, 20]
    ]
    return via_tracks_csv_file_valid_header + "\n".join(rows)


# ---------------- Anipose file fixtures ----------------------------
@pytest.fixture
def anipose_csv_file():
    """Return the path to an Anipose .csv file."""
    return pytest.DATA_PATHS.get(
        "anipose_mouse-paw_anipose-paper.triangulation.csv"
    )


# ---------------- netCDF file fixtures ----------------------------
@pytest.fixture
def valid_netcdf_file():
    """Return the path to a valid netCDF file."""
    return pytest.DATA_PATHS.get("MOVE_two-mice_octagon.analysis.nc")


@pytest.fixture
def invalid_netcdf_file_missing_confidence(tmp_path, valid_poses_dataset):
    """Create an invalid 'poses' netCDF file missing the
    'confidence' variable.
    """
    file_path = tmp_path / "invalid_file_missing_confidence.nc"
    valid_poses_dataset.drop_vars("confidence").to_netcdf(file_path)
    return str(file_path)


@pytest.fixture
def invalid_dstype_netcdf_file(tmp_path, valid_poses_dataset):
    """Create a valid netCDF file but with an invalid 'ds_type' attribute."""
    ds = valid_poses_dataset.assign_attrs(ds_type="not_a_valid_type")
    file_path = tmp_path / "invalid_dstype_file.nc"
    ds.to_netcdf(file_path)
    return str(file_path)


@pytest.fixture
def grouped_netcdf_file(tmp_path, valid_poses_dataset):
    """Create a netCDF file with 'poses' group containing a valid dataset."""
    file_path = tmp_path / "grouped_file.nc"
    valid_poses_dataset.to_netcdf(file_path, group="poses")
    return str(file_path)


@pytest.fixture
def legacy_dims_netcdf_file(tmp_path, valid_poses_dataset):
    """Create a netCDF file with the plural dimension names used by
    movement < 0.17.0 ("keypoints", "individuals").
    """
    ds = valid_poses_dataset.rename(
        {"keypoint": "keypoints", "individual": "individuals"}
    )
    file_path = tmp_path / "legacy_dims_file.nc"
    ds.to_netcdf(file_path)
    return str(file_path)


@pytest.fixture
def valid_netcdf_file_3d(tmp_path, valid_poses_dataset_3d):
    """Create a valid netCDF file containing a 3D poses dataset."""
    file_path = tmp_path / "poses_3d.nc"
    valid_poses_dataset_3d.to_netcdf(file_path)
    return str(file_path)


@pytest.fixture
def valid_netcdf_file_multiview(tmp_path, valid_poses_dataset_multiview):
    """Create a valid netCDF file containing a multi-view poses dataset."""
    file_path = tmp_path / "poses_multiview.nc"
    valid_poses_dataset_multiview.to_netcdf(file_path)
    return str(file_path)
