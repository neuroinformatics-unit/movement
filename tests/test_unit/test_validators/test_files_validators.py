import json
import re
from contextlib import nullcontext as does_not_raise
from pathlib import Path
from unittest.mock import MagicMock, Mock

import numpy as np
import pandas as pd
import pytest
from attrs import define, field

from movement.validators.files import (
    DEFAULT_FRAME_REGEXP,
    ValidAniposeCSV,
    ValidBonsaiCSV,
    ValidCOCOKeypointAnnotations,
    ValidCOCOKeypointResults,
    ValidDeepLabCutCSV,
    ValidDeepLabCutH5,
    ValidMovementNetCDF,
    ValidNWBFile,
    ValidROICollectionGeoJSON,
    ValidSleapAnalysis,
    ValidSleapLabels,
    ValidVIATracksCSV,
    _hdf5_validator,
    _if_instance_of,
    _json_validator,
    validate_file_path,
)
from tests.fixtures.coco import COCO_KEYPOINT_RESULT_1, COCO_KEYPOINT_RESULT_2


@pytest.mark.parametrize(
    "input, permission, suffixes, expected_context",
    [
        ("readable_csv_file", "r", None, does_not_raise()),
        ("readable_csv_file", "r", {".csv"}, does_not_raise()),
        ("readable_csv_file", "r", {".csv", ".h5"}, does_not_raise()),
        ("new_csv_file", "w", None, does_not_raise()),
        ("unreadable_file", "r", None, pytest.raises(PermissionError)),
        ("unwriteable_file", "w", None, pytest.raises(PermissionError)),
        ("fake_h5_file", "w", None, pytest.raises(FileExistsError)),
        (
            "wrong_extension_file",
            "r",
            {".h5", ".csv"},
            pytest.raises(ValueError),
        ),
        ("nonexistent_file", "r", None, pytest.raises(FileNotFoundError)),
        ("directory", "r", None, pytest.raises(IsADirectoryError)),
        ("new_csv_file", "x", None, pytest.raises(ValueError)),
    ],
    ids=[
        "has read permission, exists, and is not a directory",
        "has expected suffix",
        "has one of the expected suffixes",
        "has write permission and does not exist",
        "lacks read permission",
        "lacks write permission",
        "write permission is expected, but file already exists",
        "invalid file suffix",
        "read permission is expected, but file does not exist",
        "path is a directory",
        "invalid expected permission",
    ],
)
def test_validate_file_path(
    input, permission, suffixes, expected_context, request
):
    """Test `validate_file_path` and the underlying `_file_validator`.
    If input is valid, the returned value is a Path object, otherwise
    the appropriate error is raised.
    """
    file_path = request.getfixturevalue(input)
    with expected_context:
        validated_file = validate_file_path(
            file_path,
            permission=permission,
            suffixes=suffixes,
        )
        assert isinstance(validated_file, Path)


@pytest.mark.parametrize(
    "input, expected_datasets, expected_context",
    [
        (
            "data_as_list_h5_file",
            {"dataframe"},
            pytest.raises(
                ValueError, match="Could not find the expected dataset"
            ),
        ),
        (
            "fake_h5_file",
            set(),
            pytest.raises(ValueError, match="Could not open file as HDF5"),
        ),
        ("data_as_list_h5_file", {"data_as_list"}, does_not_raise()),
    ],
)
def test_hdf5_validator(input, expected_datasets, expected_context, request):
    """Test `_hdf5_validator` with valid and invalid inputs."""

    @define
    class _StubValidator:
        file: Path = field(
            converter=Path,
            validator=_hdf5_validator(datasets=expected_datasets),
        )

    with expected_context:
        _StubValidator(file=request.getfixturevalue(input))


@pytest.mark.parametrize(
    "value, validator_should_be_called",
    [
        (1, True),
        (1.00, False),
    ],
)
def test_if_instance_of(value, validator_should_be_called):
    """Test the `_if_instance_of` validator.

    The validator should only apply the mocked validator if the value
    is an instance of the specified type (int in this case).
    """
    mock_validator = Mock()

    @define
    class _StubValidator:
        value: int | float = field(
            validator=_if_instance_of(int, mock_validator)
        )

    _StubValidator(value=value)
    if validator_should_be_called:
        mock_validator.assert_called_once()
    else:
        mock_validator.assert_not_called()


@pytest.mark.parametrize(
    "validator_cls, file_fixture, expected_context",
    [
        (ValidSleapAnalysis, "sleap_analysis_file", does_not_raise()),
        (
            ValidSleapAnalysis,
            "sleap_slp_file",
            pytest.raises(ValueError, match="Expected file with suffix"),
        ),
        (
            ValidSleapAnalysis,
            "dlc_h5_file",
            pytest.raises(
                ValueError, match="Could not find the expected dataset"
            ),
        ),
        (ValidSleapLabels, "sleap_slp_file", does_not_raise()),
        (
            ValidSleapLabels,
            "sleap_analysis_file",
            pytest.raises(ValueError, match="Expected file with suffix"),
        ),
    ],
    ids=[
        "Analysis file validator used with SLEAP analysis file",
        "Analysis file validator used with SLEAP labels file",
        "Analysis file validator used with DeepLabCut .h5 file",
        "Labels file validator used with SLEAP labels file",
        "Labels file validator used with SLEAP analysis file",
    ],
)
def test_sleap_validators(
    validator_cls, file_fixture, expected_context, request
):
    """Test SLEAP validators with valid and invalid inputs."""
    file = request.getfixturevalue(file_fixture)
    with expected_context:
        validator_cls(file)


@pytest.mark.parametrize(
    "validator_cls, file_fixture, expected_context",
    [
        (ValidDeepLabCutCSV, "dlc_csv_file", does_not_raise()),
        (
            ValidDeepLabCutCSV,
            "dlc_h5_file",
            pytest.raises(ValueError, match="Expected file with suffix"),
        ),
        (
            ValidDeepLabCutCSV,
            "invalid_single_individual_csv_file",
            pytest.raises(ValueError, match="header rows do not match"),
        ),
        (
            ValidDeepLabCutCSV,
            "invalid_multi_individual_csv_file",
            pytest.raises(ValueError, match="header rows do not match"),
        ),
        (ValidDeepLabCutH5, "dlc_h5_file", does_not_raise()),
        (
            ValidDeepLabCutH5,
            "dlc_csv_file",
            pytest.raises(ValueError, match="Expected file with suffix"),
        ),
        (
            ValidDeepLabCutH5,
            "sleap_analysis_file",
            pytest.raises(
                ValueError, match="Could not find the expected dataset"
            ),
        ),
    ],
    ids=[
        "CSV file validator used with DLC .csv file",
        "CSV file validator used with DLC .h5 file",
        "Invalid single-individual DLC .csv file",
        "Invalid multi-individual DLC .csv file",
        "H5 file validator used with DLC .h5 file",
        "H5 file validator used with DLC .csv file",
        "H5 file validator used with SLEAP analysis file",
    ],
)
def test_deeplabcut_validators(
    validator_cls, file_fixture, expected_context, request
):
    """Test DeepLabCut validators with valid and invalid inputs."""
    file = request.getfixturevalue(file_fixture)
    with expected_context:
        validator_cls(file)


@pytest.mark.parametrize(
    "region_attributes, expected_confidence",
    [
        ('"{""track"":""1""}"', np.nan),
        ('"{""track"":""1"",""confidence"":0.9}"', 0.9),
    ],
    ids=["no_confidence", "with_confidence"],
)
def test_via_tracks_validator_parsed_values(
    region_attributes, expected_confidence, tmp_path
):
    """Test that ValidVIATracksCSV correctly parses bbox geometry,
    track IDs, frame numbers, and confidence from a valid file.
    """
    header = (
        "filename,file_size,file_attributes,region_count,"
        "region_id,region_shape_attributes,region_attributes\n"
    )
    expected_id = 1
    expected_frame_number = 42
    expected_x = 10.0
    expected_y = 20.0
    expected_w = 30.0
    expected_h = 40.0

    row = (
        "frame_001.png,"
        "12345,"
        '"{'
        f'""frame"":{expected_frame_number}'
        '}",'
        f"{expected_id},"
        "0,"
        '"{""name"":""rect"",'
        f'""x"":{expected_x},""y"":{expected_y},'
        f'""width"":{expected_w},""height"":{expected_h}'
        '}",'
        f"{region_attributes}"
    )
    file_path = tmp_path / "test_via.csv"
    file_path.write_text(header + row)

    via = ValidVIATracksCSV(file_path)

    np.testing.assert_array_equal(
        via.ids, np.array(expected_id, dtype=np.int32)
    )
    np.testing.assert_array_equal(
        via.frame_numbers, np.array(expected_frame_number, dtype=np.int64)
    )
    np.testing.assert_array_equal(
        via.x, np.array(expected_x, dtype=np.float32)
    )
    np.testing.assert_array_equal(
        via.y, np.array(expected_y, dtype=np.float32)
    )
    np.testing.assert_array_equal(
        via.w, np.array(expected_w, dtype=np.float32)
    )
    np.testing.assert_array_equal(
        via.h, np.array(expected_h, dtype=np.float32)
    )
    np.testing.assert_allclose(
        via.confidence,
        np.array(expected_confidence, dtype=np.float32),
        equal_nan=True,
    )


@pytest.mark.parametrize(
    "filename, file_attributes, expected_frame_number",
    [
        ("any_filename.png", '"{""frame"": 42}"', 42),
        ("frame_0275.png", '"{""foo"": 123}"', 275),
        ("0275.png", '"{""foo"": 123}"', 275),
    ],
)
def test_via_tracks_validator_frame_number_extraction(
    filename, file_attributes, expected_frame_number, tmp_path
):
    """Test frame number extraction from file_attributes and filename."""
    header = (
        "filename,file_size,file_attributes,region_count,"
        "region_id,region_shape_attributes,region_attributes\n"
    )
    row = (
        f"{filename},"
        "12345,"
        f"{file_attributes},"
        "1,"
        "0,"
        '"{""name"":""rect"",""x"":10,""y"":20,'
        '""width"":30,""height"":40}",'
        '"{""track"":""1""}"'
    )
    file_path = tmp_path / "test_via.csv"
    file_path.write_text(header + row)

    via = ValidVIATracksCSV(file_path)

    assert via.frame_numbers == [expected_frame_number]


@pytest.mark.parametrize(
    "frame_regexp, log_message",
    [
        (
            r"\d+",
            "The regexp pattern must contain exactly one capture "
            r"group for the frame number (got \d+).",
        ),  # no capture group
        (
            r"(\d+)\.(\w+)",
            "The regexp pattern must contain exactly one capture "
            r"group for the frame number (got (\d+)\.(\w+)).",
        ),  # two capture groups
        (
            r"*",
            "regular expression for the frame numbers (*) "
            "could not be compiled.",
        ),  # compilation error
    ],
)
def test_via_tracks_validator_invalid_frame_regexp(frame_regexp, log_message):
    """Test _frame_regexp_valid rejects invalid patterns."""
    with pytest.raises(ValueError, match=re.escape(log_message)):
        ValidVIATracksCSV._frame_regexp_valid(None, frame_regexp)


def test_via_tracks_validator_invalid_header(via_tracks_csv_factory):
    """Test _file_contains_valid_header rejects a wrong header."""
    invalid_df = pd.read_csv(via_tracks_csv_factory("via_invalid_header"))
    with pytest.raises(
        ValueError, match=re.escape(".csv header row does not match")
    ):
        ValidVIATracksCSV._file_contains_valid_header(None, invalid_df)


@pytest.mark.parametrize(
    "invalid_input, log_message",
    [
        (
            "via_frame_number_in_file_attribute_not_integer",
            "Some frame numbers cannot be cast as integer. ",
        ),
        (
            "via_frame_number_in_filename_wrong_pattern",
            "Could not extract frame numbers from the filenames "
            r"using the regular expression (0\d*)\.\w+$.",
        ),
        (
            "via_more_frame_numbers_than_filenames",
            "number of unique frame numbers does not match",
        ),
        (
            "via_less_frame_numbers_than_filenames",
            "number of unique frame numbers does not match",
        ),
    ],
)
def test_via_tracks_validator_invalid_frame_numbers(
    via_tracks_csv_factory, invalid_input, log_message
):
    """Test _file_contains_valid_frame_numbers rejects bad frames."""
    invalid_df = pd.read_csv(via_tracks_csv_factory(invalid_input))

    # mock "self" with default frame regexp attribute
    mock_self = MagicMock()
    mock_self.frame_regexp = DEFAULT_FRAME_REGEXP
    with pytest.raises(ValueError, match=re.escape(log_message)):
        ValidVIATracksCSV._file_contains_valid_frame_numbers(
            mock_self, invalid_df
        )


@pytest.mark.parametrize(
    "invalid_input, log_message",
    [
        (
            "via_region_shape_attribute_not_rect",
            "The bounding box shape in row 1 is expected to be "
            "'rect' (rectangular) but instead got circle.",
        ),
        (
            "via_region_shape_attribute_missing_x",
            "The bounding box in row 1 is missing "
            "a geometric parameter (x, y, width, height). ",
        ),
        (
            "via_region_attribute_missing_track",
            "The bounding box in row 1 is missing a track ID. ",
        ),
        (
            "via_track_id_not_castable_as_int",
            "The track ID of the bounding box in row 1 cannot be "
            "cast as an integer (got track ID 'FOO').",
        ),
    ],
)
def test_via_tracks_validator_invalid_tracked_bboxes(
    via_tracks_csv_factory, invalid_input, log_message
):
    """Test _file_contains_tracked_bboxes rejects bad bbox data."""
    invalid_df = pd.read_csv(via_tracks_csv_factory(invalid_input))
    with pytest.raises(ValueError, match=re.escape(log_message)):
        ValidVIATracksCSV._file_contains_tracked_bboxes(None, invalid_df)


def test_via_tracks_validator_duplicate_track_ids_per_frame(
    via_tracks_csv_factory,
):
    """Test _file_contains_unique_track_ids_per_filename rejects
    duplicate IDs within a frame.
    """
    invalid_df = pd.read_csv(
        via_tracks_csv_factory("via_track_ids_not_unique_per_frame")
    )
    _, _, _, _, ids, _ = ValidVIATracksCSV._file_contains_tracked_bboxes(
        None, invalid_df
    )
    with pytest.raises(
        ValueError,
        match=re.escape(
            "Duplicate track IDs found in the following files: "
            "['04.09.2023-04-Right_RE_test_frame_01.png']. "
        ),
    ):
        ValidVIATracksCSV._file_contains_unique_track_ids_per_filename(
            None, invalid_df, ids
        )


@pytest.mark.parametrize(
    "input, expected_context",
    [
        (
            "invalid_single_individual_csv_file",
            pytest.raises(ValueError, match="missing some expected columns"),
        ),
        (
            "missing_keypoint_columns_anipose_csv_file",
            pytest.raises(ValueError, match="missing some expected suffixes"),
        ),
        (
            "spurious_column_anipose_csv_file",
            pytest.raises(ValueError, match="ends with an unexpected suffix"),
        ),
        ("anipose_csv_file", does_not_raise()),
    ],
)
def test_anipose_csv_validator(input, expected_context, request):
    """Test ValidAniposeCSV with valid and invalid inputs.

    Errors to check:
    - .csv is missing some columns
    - .csv misses some of the expected columns for a keypoint
    - .csv has columns that are not expected (common or keypoint-specific)
    """
    file_path = request.getfixturevalue(input)
    with expected_context:
        ValidAniposeCSV(file_path)


@pytest.mark.parametrize(
    "lines, expected_prefixes",
    [
        (
            [
                "Item1.Width,Item2.Value.Centroid.X,Item2.Value.Centroid.Y",
                "640,1.0,2.0",
            ],
            ["Item2.Value"],
        ),
        (["Centroid.X,Centroid.Y", "NaN,NaN"], [""]),
        (
            [
                "Item4.Centroid.X,Item2.Centroid.X,Item2.Centroid.Y,"
                "Item4.Centroid.Y",
                "1,2,3,4",
            ],
            ["Item4", "Item2"],
        ),
    ],
    ids=["prefixed pair", "unprefixed pair", "two pairs in header order"],
)
def test_bonsai_csv_validator_valid(
    bonsai_csv_file_factory, lines, expected_prefixes
):
    """Test ValidBonsaiCSV finds the centroid column pairs, in header order."""
    file_path = bonsai_csv_file_factory(lines)
    assert ValidBonsaiCSV(file_path).centroid_prefixes == expected_prefixes


@pytest.mark.parametrize(
    "lines, expected_error_message",
    [
        ([], "file is empty"),
        (["Centroid.X,Centroid.Y"], "has a header row but no data rows"),
        (["1.0,2.0", "3.0,4.0"], "No Bonsai centroid columns found"),
        (
            ["Centroid.Position.X,Centroid.Position.Y", "1.0,2.0"],
            "No Bonsai centroid columns found",
        ),
        (["Item2.Centroid.X,Item2.Area", "1.0,5"], "exactly one"),
        (["Item2.Centroid.X,Item3.Centroid.Y", "1.0,2.0"], "exactly one"),
        (["Centroid.X,Centroid.X,Centroid.Y", "1.0,1.0,2.0"], "exactly one"),
    ],
    ids=[
        "empty file",
        "header only",
        "no header",
        "SLEAP-style centroid",
        "missing Y column",
        "mismatched prefixes",
        "duplicated X column",
    ],
)
def test_bonsai_csv_validator_invalid(
    bonsai_csv_file_factory, lines, expected_error_message
):
    """Test ValidBonsaiCSV raises an informative error for invalid files."""
    file_path = bonsai_csv_file_factory(lines)
    with pytest.raises(ValueError, match=expected_error_message):
        ValidBonsaiCSV(file_path)


def test_bonsai_csv_validator_wrong_suffix(bonsai_csv_file_factory):
    """Test ValidBonsaiCSV rejects files without a .csv suffix."""
    file_path = bonsai_csv_file_factory(
        ["Centroid.X,Centroid.Y", "1.0,2.0"], file_name="bonsai.txt"
    )
    with pytest.raises(ValueError, match="Expected file with suffix"):
        ValidBonsaiCSV(file_path)


@pytest.mark.parametrize(
    "input, expected_context",
    [
        ("nwb_file", does_not_raise()),
        ("nwbfile_object", does_not_raise()),
        (
            "dlc_csv_file",
            pytest.raises(ValueError, match="Expected file with suffix"),
        ),
    ],
)
def test_nwb_file_validator(input, expected_context, request):
    """Test ValidNWBFile with valid and invalid inputs."""
    file = request.getfixturevalue(input)
    if input.startswith("nwb"):
        file = file()
    with expected_context:
        ValidNWBFile(file)


_SIMPLE_SCHEMA = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "type": "object",
    "required": ["key"],
    "properties": {"key": {"type": "string"}},
}


@pytest.mark.parametrize(
    "content, schema, expected_context",
    [
        pytest.param(
            '{"key": "value"}',
            None,
            does_not_raise(),
            id="valid JSON, no schema",
        ),
        pytest.param(
            "not valid json {",
            None,
            pytest.raises(ValueError, match="not valid JSON"),
            id="invalid JSON",
        ),
        pytest.param(
            '{"key": "value"}',
            _SIMPLE_SCHEMA,
            does_not_raise(),
            id="valid JSON matching schema",
        ),
        pytest.param(
            '{"other": "value"}',
            _SIMPLE_SCHEMA,
            pytest.raises(ValueError, match="does not match schema"),
            id="valid JSON not matching schema",
        ),
    ],
)
def test_json_validator(content, schema, expected_context, tmp_path):
    """Test `_json_validator` with (in)valid basic JSON content and schemas."""

    @define
    class _StubValidator:
        file: Path = field(
            converter=Path,
            validator=_json_validator(schema=schema, data_attr="stored_json"),
        )
        stored_json: dict = field(init=False, factory=dict)

    file_path = tmp_path / "test.json"
    file_path.write_text(content)
    with expected_context:
        valid_file = _StubValidator(file=file_path)
        assert valid_file.stored_json == json.loads(content)


_POLYGON_FEATURE = (
    '{"type": "Feature", "geometry": {"type": "Polygon", '
    '"coordinates": [[[0,0],[1,0],[1,1],[0,0]]]}, "properties": {}}'
)


def _feature_collection(*features: str) -> str:
    """Build a GeoJSON FeatureCollection string."""
    joined = ", ".join(features)
    return f'{{"type": "FeatureCollection", "features": [{joined}]}}'


def _feature_with_roi_type(geom_type: str, coords: str, roi_type: str) -> str:
    """Build a GeoJSON Feature string with an roi_type property."""
    return (
        f'{{"type": "Feature", '
        f'"geometry": {{"type": "{geom_type}", '
        f'"coordinates": {coords}}}, '
        f'"properties": {{"roi_type": "{roi_type}"}}}}'
    )


@pytest.mark.parametrize(
    "content, expected_context",
    [
        pytest.param(
            _feature_collection(_POLYGON_FEATURE),
            does_not_raise(),
            id="valid FeatureCollection with polygon",
        ),
        pytest.param(
            _feature_collection(),
            does_not_raise(),
            id="valid empty FeatureCollection",
        ),
        pytest.param(
            '{"type": "FutureCollection", "features": []}',
            pytest.raises(
                ValueError,
                match="'FeatureCollection' was expected",
            ),
            id="not a FeatureCollection",
        ),
        pytest.param(
            '{"type": "FeatureCollection"}',
            pytest.raises(
                ValueError,
                match="'features' is a required property",
            ),
            id="missing features key",
        ),
        pytest.param(
            _feature_collection('{"type": "Feature", "properties": {}}'),
            pytest.raises(
                ValueError,
                match="'geometry' is a required property",
            ),
            id="feature missing geometry",
        ),
        pytest.param(
            _feature_collection(
                '{"type": "Feature", "geometry": null, "properties": {}}'
            ),
            pytest.raises(
                ValueError,
                match="None is not of type 'object'",
            ),
            id="feature with null geometry",
        ),
        pytest.param(
            _feature_collection(
                '{"type": "Feature", '
                '"geometry": {"type": "Point", '
                '"coordinates": [0, 0]}, "properties": {}}'
            ),
            pytest.raises(
                ValueError,
                match="'Point' is not one of "
                "\\['Polygon', 'LineString', 'LinearRing'\\]",
            ),
            id="unsupported geometry type (Point)",
        ),
        pytest.param(
            _feature_collection(
                _feature_with_roi_type(
                    "LineString",
                    "[[0,0],[1,1]]",
                    "PolygonOfInterest",
                )
            ),
            pytest.raises(
                TypeError,
                match="does not match geometry type",
            ),
            id="roi_type mismatch: LineString/PolygonOfInterest",
        ),
        pytest.param(
            _feature_collection(
                _feature_with_roi_type(
                    "Polygon",
                    "[[[0,0],[1,0],[1,1],[0,0]]]",
                    "UnknownROI",
                )
            ),
            pytest.raises(
                ValueError,
                match="'UnknownROI' is not one of "
                "\\['PolygonOfInterest', 'LineOfInterest'\\]",
            ),
            id="unknown roi_type",
        ),
    ],
)
def test_roi_collection_geojson_validator(content, expected_context, tmp_path):
    """Test ValidROICollectionGeoJSON with valid and invalid inputs."""
    file_path = tmp_path / "test.geojson"
    file_path.write_text(content)
    with expected_context:
        validated = ValidROICollectionGeoJSON(file_path)
        assert validated.file == file_path


@pytest.mark.parametrize(
    "validator, filename, content, match",
    [
        pytest.param(
            ValidCOCOKeypointResults,
            "coco_results.txt",
            [COCO_KEYPOINT_RESULT_1],
            "suffix",
            id="results-wrong-suffix",
        ),
        pytest.param(
            ValidCOCOKeypointResults,
            "coco_results.json",
            [],
            "empty",
            id="results-empty-list",
        ),
        pytest.param(
            ValidCOCOKeypointResults,
            "coco_results.json",
            {"invalid": "schema"},
            "schema",
            id="results-schema-mismatch",
        ),
        pytest.param(
            ValidCOCOKeypointAnnotations,
            "coco_annotations.txt",
            {
                "images": [],
                "annotations": [],
                "categories": [
                    {"id": 1, "name": "person", "keypoints": ["nose"]}
                ],
            },
            "suffix",
            id="annotations-wrong-suffix",
        ),
        pytest.param(
            ValidCOCOKeypointAnnotations,
            "coco_annotations.json",
            {"invalid": "schema"},
            "schema",
            id="annotations-schema-mismatch",
        ),
    ],
)
def test_coco_validators_invalid_file(
    tmp_path,
    validator,
    filename,
    content,
    match,
):
    """Test COCO keypoint annotations and results validators reject wrong
    suffixes and schema mismatches.
    """
    file = tmp_path / filename
    with open(file, "w") as f:
        json.dump(content, f)
    with pytest.raises(ValueError, match=match):
        validator(file=file)


@pytest.mark.parametrize(
    "annotations_fixture, expected_category_names, expected_keypoint_names",
    [
        pytest.param(
            "coco_keypoint_annotations_file_valid",
            {1: "person", 2: "cat", 3: "dog"},
            ["nose", "left_eye"],
            id="with-annotations",
        ),
        pytest.param(None, None, None, id="without-annotations"),
    ],
)
def test_coco_results_validator(
    coco_keypoint_results_file_categories_out_of_order,
    annotations_fixture,
    expected_category_names,
    expected_keypoint_names,
    request,
):
    """Test ValidCOCOKeypointResults with and without annotations."""
    annotations_file = (
        request.getfixturevalue(annotations_fixture)
        if annotations_fixture
        else None
    )
    validated = ValidCOCOKeypointResults(
        file=coco_keypoint_results_file_categories_out_of_order,
        annotations_file=annotations_file,
    )
    assert validated.data == [
        COCO_KEYPOINT_RESULT_2,
        COCO_KEYPOINT_RESULT_1,
    ]
    assert validated.category_names == expected_category_names
    assert validated.keypoint_names == expected_keypoint_names


_COCO_PERSON_CATEGORY = {
    "id": 1,
    "name": "person",
    "keypoints": ["nose", "eye"],
}


@pytest.mark.parametrize(
    "results, categories, match",
    [
        pytest.param(
            [{**COCO_KEYPOINT_RESULT_1, "category_id": 4}],
            [_COCO_PERSON_CATEGORY],
            "not present in the annotations file",
            id="unknown-category",
        ),
        pytest.param(
            [{**COCO_KEYPOINT_RESULT_1, "keypoints": [10, 20, 2, 30]}],
            None,
            "multiple of 3",
            id="keypoints-not-divisible-by-3",
        ),
        pytest.param(
            [
                COCO_KEYPOINT_RESULT_1,
                {**COCO_KEYPOINT_RESULT_1, "keypoints": [50, 60, 2]},
            ],
            None,
            "same length",
            id="different-keypoint-lengths",
        ),
        pytest.param(
            [COCO_KEYPOINT_RESULT_1],
            [{**_COCO_PERSON_CATEGORY, "keypoints": ["nose"]}],
            "keypoint.*count",
            id="keypoint-count-does-not-match-annotations",
        ),
    ],
)
def test_coco_results_validator_content_errors(
    coco_keypoint_results_file,
    coco_keypoint_annotations_file,
    results,
    categories,
    match,
):
    """Test ValidCOCOKeypointResults rejects invalid results file content."""
    annotations_file = (
        coco_keypoint_annotations_file(categories)
        if categories is not None
        else None
    )
    results_file = coco_keypoint_results_file(results)
    with pytest.raises(ValueError, match=match):
        ValidCOCOKeypointResults(
            file=results_file, annotations_file=annotations_file
        )


def test_coco_annotations_validator(
    coco_keypoint_annotations_file_valid,
):
    """Test ValidCOCOKeypointAnnotations with valid annotations."""
    validated = ValidCOCOKeypointAnnotations(
        file=coco_keypoint_annotations_file_valid,
    )
    assert validated.data == {
        "images": [],
        "annotations": [],
        "categories": [
            {
                "id": 1,
                "name": "person",
                "keypoints": ["nose", "left_eye"],
            },
            {
                "id": 2,
                "name": "cat",
                "keypoints": ["nose", "left_eye"],
            },
            {
                "id": 3,
                "name": "dog",
                "keypoints": ["nose", "left_eye"],
            },
        ],
    }


@pytest.mark.parametrize(
    "categories, match",
    [
        pytest.param([], "schema", id="empty-categories"),
        pytest.param(
            [{**_COCO_PERSON_CATEGORY, "keypoints": []}],
            "schema",
            id="empty-category-keypoints",
        ),
        pytest.param(
            [
                _COCO_PERSON_CATEGORY,
                {"id": 2, "name": "cat", "keypoints": ["nose", "head"]},
            ],
            "same keypoint names",
            id="different-keypoint-names",
        ),
        pytest.param(
            [
                _COCO_PERSON_CATEGORY,
                {"id": 2, "name": "cat", "keypoints": ["eye", "nose"]},
            ],
            "same keypoint names",
            id="different-keypoint-order",
        ),
    ],
)
def test_coco_annotations_validator_invalid_categories(
    coco_keypoint_annotations_file, categories, match
):
    """Test ValidCOCOKeypointAnnotations rejects invalid categories."""
    file = coco_keypoint_annotations_file(categories)
    with pytest.raises(ValueError, match=match):
        ValidCOCOKeypointAnnotations(file=file)


@pytest.mark.parametrize(
    "input, extra_kwargs, expected_context",
    [
        ("valid_netcdf_file", {}, does_not_raise()),
        ("valid_netcdf_file", {"engine": "h5netcdf"}, does_not_raise()),
        # scipy does not read the HDF5-based netCDF4 test file
        ("valid_netcdf_file", {"engine": "scipy"}, pytest.raises(TypeError)),
        (
            "invalid_netcdf_file_missing_confidence",
            {},
            pytest.raises(ValueError, match="Missing required data variables"),
        ),
        # kwargs that change what is loaded
        (
            "valid_netcdf_file",
            {"drop_variables": ["confidence"]},
            pytest.raises(ValueError, match="Missing required data variables"),
        ),
        (
            "grouped_netcdf_file",
            {},
            pytest.raises(ValueError, match="unknown 'ds_type' attribute"),
        ),
        ("grouped_netcdf_file", {"group": "poses"}, does_not_raise()),
        (
            "invalid_dstype_netcdf_file",
            {},
            pytest.raises(ValueError, match="unknown 'ds_type' attribute"),
        ),
        (
            "legacy_dims_netcdf_file",
            {},
            pytest.raises(ValueError, match="legacy dimension names"),
        ),
        (
            "anipose_csv_file",
            {},
            pytest.raises(ValueError, match="Expected file with suffix"),
        ),
    ],
)
def test_movement_netcdf_validator(
    input, extra_kwargs, expected_context, request
):
    """Test ValidMovementNetCDF with valid and invalid files, opened
    with the given ``extra_kwargs``.
    """
    file = request.getfixturevalue(input)
    with expected_context:
        validated = ValidMovementNetCDF(file=file, extra_kwargs=extra_kwargs)
        assert validated.file == Path(file)
