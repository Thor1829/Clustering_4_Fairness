import json
import pytest
from c4fairness.filereader import (
    read_json_file, validate_config,
    TOP_LEVEL_KEYS, REQUIRED_KEYS, OPTIONAL_KEYS,
    DEFAULT_EXPERIMENTS, DEFAULT_EXPERIMENTS_WITHOUT_REGULAR,
)


# ----------------- Helpers and fixtures

@pytest.fixture
def config():
    """A valid configuration; each test gets a fresh copy to modify."""
    return {
        "categorical_features": ["sex", "race"],
        "regular_features": ["priors_count"],
        "sensitive_features": ["sex", "race", "age"],
        "error_column": ["error"],
        "y": ["true_class"],
        "y_hat": ["predicted_class"],
        "experiments": [{
            "name": "REG + SEN + ERR",
            "feature_set": ["regular_features", "sensitive_features", "error_column"],
        }],
    }


@pytest.fixture
def minimal_config():
    """The smallest valid configuration: only the required key and one prediction route."""
    return {"sensitive_features": ["sex"], "error_column": ["error"]}


def write_json(tmp_path, data, name="config.json"):
    path = tmp_path / name
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def write_text(tmp_path, text, name="config.json"):
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


def has_error(errors, fragment):
    """True if any error message contains the given text."""
    return any(fragment in e for e in errors)


def experiment_names(config):
    return [e["name"] for e in config["experiments"]]


# ----------------- No problems

def test_valid_config_has_no_errors(config):
    assert validate_config(config) == []


def test_valid_file_is_read_correctly(tmp_path, config):
    result = read_json_file(write_json(tmp_path, config))
    assert result == config
    assert list(result) == TOP_LEVEL_KEYS


def test_path_can_be_string(tmp_path, config):
    path = write_json(tmp_path, config)
    assert read_json_file(str(path)) == config


# ----------------- Invalid filename

def test_nonexistent_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError, match="not found"):
        read_json_file(tmp_path / "does_not_exist.json")


def test_directory_instead_of_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        read_json_file(tmp_path)


# ----------------- Invalid filetype

def test_csv_content_raises(tmp_path):
    path = write_text(tmp_path, "a,b,c\n1,2,3", name="data.csv")
    with pytest.raises(ValueError, match="Invalid JSON"):
        read_json_file(path)


def test_empty_file_raises(tmp_path):
    path = write_text(tmp_path, "")
    with pytest.raises(ValueError, match="Invalid JSON"):
        read_json_file(path)


# ----------------- Invalid JSON structure

@pytest.mark.parametrize("text", [
    '{"y": ["a"],}',        # trailing comma
    '{"y": ["a"]',          # missing closing brace
    "{'y': ['a']}",         # single quotes
    '{“y”: ["a"]}',         # typographic quotes
])
def test_malformed_json_raises(tmp_path, text):
    with pytest.raises(ValueError, match="Invalid JSON"):
        read_json_file(write_text(tmp_path, text))


@pytest.mark.parametrize("text", ['[1, 2, 3]', '"text"', '42', 'null'])
def test_root_must_be_object(tmp_path, text):
    with pytest.raises(ValueError, match="root of the config"):
        read_json_file(write_text(tmp_path, text))


# ----------------- Missing and unknown keys

@pytest.mark.parametrize("key", REQUIRED_KEYS)
def test_missing_required_key(config, key):
    del config[key]
    assert has_error(validate_config(config), f"Missing required keys: ['{key}']")


def test_missing_experiment_key(config):
    del config["experiments"][0]["name"]
    errors = validate_config(config)
    assert has_error(errors, "experiments[0]: Missing required keys: ['name']")


def test_unknown_top_level_key(config):
    config["extra"] = ["x"]
    assert has_error(validate_config(config), "Unknown key 'extra'")


def test_unknown_experiment_key(config):
    config["experiments"][0]["extra"] = "x"
    assert has_error(validate_config(config), "experiments[0]: Unknown key 'extra'")


def test_each_unknown_key_is_reported_once(config):
    config["extra_one"] = ["x"]
    config["extra_two"] = ["y"]
    errors = validate_config(config)
    assert len([e for e in errors if "Unknown key" in e]) == 2


# ----------------- Optional keys

@pytest.mark.parametrize("key", [k for k in OPTIONAL_KEYS if k != "regular_features"])
def test_missing_optional_key_is_allowed(config, key):
    del config[key]
    assert validate_config(config) == []


def test_missing_experiments_key_is_allowed(config):
    del config["experiments"]
    assert validate_config(config) == []


def test_minimal_config_is_valid(minimal_config):
    assert validate_config(minimal_config) == []


def test_minimal_config_gets_default_experiments_without_regular(minimal_config):
    validate_config(minimal_config)
    assert experiment_names(minimal_config) == ["+SEN +ERR", "+SEN"]


def test_missing_optional_keys_are_not_added_to_result(tmp_path, minimal_config):
    result = read_json_file(write_json(tmp_path, minimal_config))
    assert set(result) == {"sensitive_features", "error_column", "experiments"}


def test_removing_unassigned_categoricals_does_not_add_the_key(config):
    del config["categorical_features"]
    validate_config(config)
    assert "categorical_features" not in config


# ----------------- Prediction keys (y / y_hat / error_column)

def test_only_error_column_is_valid(config):
    del config["y"], config["y_hat"]
    assert validate_config(config) == []


def test_only_y_and_y_hat_is_valid(config):
    del config["error_column"]
    assert validate_config(config) == []


def test_error_column_and_y_y_hat_together_is_valid(config):
    assert "error_column" in config and "y" in config and "y_hat" in config
    assert validate_config(config) == []


def test_no_prediction_keys_is_invalid(config):
    del config["error_column"], config["y"], config["y_hat"]
    errors = validate_config(config)
    assert has_error(errors, "At least one of 'error_column' or both 'y' and 'y_hat'")


@pytest.mark.parametrize("with_error_column", [True, False])
@pytest.mark.parametrize("missing", ["y", "y_hat"])
def test_y_and_y_hat_must_come_as_a_pair(config, missing, with_error_column):
    del config[missing]
    if not with_error_column:
        del config["error_column"]
    assert has_error(validate_config(config), "'y' and 'y_hat' must be defined together")


# ----------------- Regular features and default experiments

def test_default_experiments_with_regular_features(config):
    del config["experiments"]
    assert validate_config(config) == []
    assert experiment_names(config) == [e["name"] for e in DEFAULT_EXPERIMENTS]


def test_default_experiments_without_regular_features(config):
    del config["experiments"], config["regular_features"]
    assert validate_config(config) == []
    assert experiment_names(config) == ["+SEN +ERR", "+SEN"]


def test_empty_regular_features_counts_as_missing(config):
    del config["experiments"]
    config["regular_features"] = []
    assert validate_config(config) == []
    assert experiment_names(config) == ["+SEN +ERR", "+SEN"]


@pytest.mark.parametrize("with_regular, constant", [
    (True, DEFAULT_EXPERIMENTS),
    (False, DEFAULT_EXPERIMENTS_WITHOUT_REGULAR),
])
def test_default_experiments_are_copies(config, with_regular, constant):
    del config["experiments"]
    if not with_regular:
        del config["regular_features"]
    validate_config(config)
    assert config["experiments"] == constant
    assert config["experiments"] is not constant
    config["experiments"][0]["name"] = "changed"
    assert constant[0]["name"] != "changed"


def test_experiments_requiring_regular_features_are_removed(config, capsys):
    del config["regular_features"]
    config["experiments"] = [
        {"name": "REG", "feature_set": ["regular_features"]},
        {"name": "SEN", "feature_set": ["sensitive_features"]},
    ]
    assert validate_config(config) == []
    assert experiment_names(config) == ["SEN"]
    assert "REG" in capsys.readouterr().out


def test_nothing_is_removed_or_printed_when_no_experiment_needs_regular(config, capsys):
    del config["regular_features"]
    config["experiments"] = [{"name": "SEN", "feature_set": ["sensitive_features"]}]
    assert validate_config(config) == []
    assert experiment_names(config) == ["SEN"]
    assert "Removed experiments" not in capsys.readouterr().out


def test_all_experiments_require_regular_features(config):
    del config["regular_features"]       # the fixture's only experiment uses regular_features
    errors = validate_config(config)
    assert has_error(errors, "Every experiment requires 'regular_features'")


@pytest.mark.parametrize("bad_experiments, expected", [
    (["not a dict"], "experiments[0] must be a dictionary"),
    ([{"name": "a"}], "Missing required keys: ['feature_set']"),
    ([{"feature_set": ["sensitive_features"]}], "Missing required keys: ['name']"),
    ([{"name": "a", "feature_set": "regular_features"}], "'feature_set' must be a list of strings"),
    ("text", "'experiments' must be a non-empty list"),
    (None, "'experiments' must be a non-empty list"),
])
def test_malformed_experiments_do_not_crash_without_regular_features(config, bad_experiments, expected):
    del config["regular_features"]
    config["experiments"] = bad_experiments
    errors = validate_config(config)       # must report errors, not raise
    assert has_error(errors, expected)


# ----------------- Invalid value type

@pytest.mark.parametrize("bad_value", ["text", None, 5, {"a": 1}])
def test_list_key_must_be_a_list(config, bad_value):
    config["y"] = bad_value
    assert has_error(validate_config(config), "'y' must be a list of strings")


def test_error_message_shows_the_wrong_value(config):
    config["y"] = "true_class"
    assert has_error(validate_config(config), "got: 'true_class'")


@pytest.mark.parametrize("bad_value", ["text", None, {}, []])
def test_experiments_must_be_non_empty_list(config, bad_value):
    config["experiments"] = bad_value
    assert has_error(validate_config(config), "'experiments' must be a non-empty list")


def test_experiment_must_be_dict(config):
    config["experiments"] = ["not a dict"]
    assert has_error(validate_config(config), "experiments[0] must be a dictionary")


def test_feature_set_must_be_list(config):
    config["experiments"][0]["feature_set"] = "regular_features"
    assert has_error(validate_config(config), "'feature_set' must be a list of strings")


@pytest.mark.parametrize("bad_value", [None, 0, {}])
def test_non_list_feature_set_is_not_reported_as_empty(config, bad_value):
    config["experiments"][0]["feature_set"] = bad_value
    errors = validate_config(config)
    assert has_error(errors, "'feature_set' must be a list of strings")
    assert not has_error(errors, "is empty")


def test_empty_feature_set_is_invalid(config):
    config["experiments"][0]["feature_set"] = []
    assert has_error(validate_config(config), "'feature_set' is empty")


# ----------------- Invalid items in the value array

@pytest.mark.parametrize("bad_list", [["priors_count", 5], [None], [["nested"]]])
def test_list_items_must_be_strings(config, bad_list):
    config["regular_features"] = bad_list
    assert has_error(validate_config(config), "'regular_features' must be a list of strings")


def test_unknown_feature_set_item(config):
    config["experiments"][0]["feature_set"] = ["regular_features", "banana"]
    assert has_error(validate_config(config), "unknown feature set 'banana'")


def test_categorical_features_is_not_an_allowed_feature_set(config):
    config["experiments"][0]["feature_set"] = ["categorical_features"]
    assert has_error(validate_config(config), "unknown feature set 'categorical_features'")


# ----------------- Spelling errors

def test_misspelled_top_level_key_gets_suggestion(config):
    config["sensitive_feature"] = config.pop("sensitive_features")
    errors = validate_config(config)
    assert has_error(errors, "Unknown key 'sensitive_feature'. Did you mean 'sensitive_features'?")
    assert has_error(errors, "Missing required keys: ['sensitive_features']")


def test_misspelled_optional_key_is_reported_not_silently_ignored(config):
    config["regular_feature"] = config.pop("regular_features")
    errors = validate_config(config)
    assert has_error(errors, "Unknown key 'regular_feature'. Did you mean 'regular_features'?")


def test_misspelled_experiment_key_gets_suggestion(config):
    exp = config["experiments"][0]
    exp["feature_sets"] = exp.pop("feature_set")
    errors = validate_config(config)
    assert has_error(errors, "experiments[0]: Unknown key 'feature_sets'. Did you mean 'feature_set'?")


def test_misspelled_feature_set_item_gets_suggestion(config):
    config["experiments"][0]["feature_set"] = ["sensitve_features"]
    errors = validate_config(config)
    assert has_error(errors, "unknown feature set 'sensitve_features'. Did you mean 'sensitive_features'?")


def test_no_suggestion_when_nothing_is_close(config):
    config["experiments"][0]["feature_set"] = ["xyz"]
    errors = validate_config(config)
    assert not has_error(errors, "Did you mean")


# ----------------- Features in more than one feature set

def test_column_in_regular_and_sensitive(config):
    config["regular_features"] = ["priors_count", "age"]
    errors = validate_config(config)
    assert errors == [
        "Columns in both 'regular_features' and 'sensitive_features': ['age']. "
        "A column can have only one feature set."
    ]


def test_column_in_sensitive_and_error_column(config):
    config["error_column"] = ["age"]
    errors = validate_config(config)
    assert has_error(errors, "Columns in both 'sensitive_features' and 'error_column'")


def test_error_column_in_regular_features(config):
    config["regular_features"].append("error")
    assert has_error(validate_config(config), "Columns in both 'regular_features' and 'error_column'")


def test_overlap_is_found_when_regular_and_error_column_are_disjoint(config):
    """Regression: overlaps with sensitive_features were missed when both other sets were filled."""
    config["regular_features"] = ["priors_count", "age"]
    config["error_column"] = ["error"]
    assert has_error(validate_config(config), "Columns in both 'regular_features' and 'sensitive_features'")


# ----------------- Extra: other consistency checks

def test_target_used_as_feature(config):
    config["regular_features"].append("true_class")
    assert has_error(validate_config(config), "'y' columns also listed as features: ['true_class']")


def test_y_hat_used_as_feature(config):
    config["regular_features"].append("predicted_class")
    assert has_error(validate_config(config), "'y_hat' columns also listed as features: ['predicted_class']")


def test_y_and_y_hat_share_a_column(config):
    config["y_hat"] = ["true_class"]
    assert has_error(validate_config(config), "Columns in both 'y' and 'y_hat': ['true_class']")


def test_duplicate_experiment_names(config):
    config["experiments"].append(dict(config["experiments"][0]))
    assert has_error(validate_config(config), "Duplicate experiment name: 'REG + SEN + ERR'")


def test_error_column_in_categorical_is_allowed(config):
    config["categorical_features"].append("error")
    assert validate_config(config) == []


# ----------------- Categorical columns without a feature set

def test_categorical_column_without_feature_set_is_removed(config, capsys):
    config["categorical_features"] += ["marital", "marital"]   # also covers duplicates
    assert validate_config(config) == []
    assert config["categorical_features"] == ["sex", "race"]
    assert "marital" in capsys.readouterr().out


def test_nothing_is_printed_when_all_categoricals_have_a_feature_set(config, capsys):
    assert validate_config(config) == []
    assert "Categorical columns" not in capsys.readouterr().out


# ----------------- Error reporting through read_json_file

def test_read_json_file_lists_all_problems(tmp_path, config):
    config["y"] = "text"
    del config["y_hat"]
    path = write_json(tmp_path, config)
    with pytest.raises(ValueError) as excinfo:
        read_json_file(path)
    message = str(excinfo.value)
    assert "Problems found in" in message
    assert "'y' must be a list of strings" in message
    assert "'y' and 'y_hat' must be defined together" in message