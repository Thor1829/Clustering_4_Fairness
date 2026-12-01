import json
import pytest
from c4fairness.filereader import read_json_file, validate_config, TOP_LEVEL_KEYS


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


# ----------------- Missing keys

@pytest.mark.parametrize("key", TOP_LEVEL_KEYS)
def test_missing_top_level_key(config, key):
    del config[key]
    errors = validate_config(config)
    assert has_error(errors, f"Missing required key '{key}'")


def test_missing_experiment_key(config):
    del config["experiments"][0]["name"]
    errors = validate_config(config)
    assert has_error(errors, "experiments[0]: Missing required key 'name'")


def test_unknown_top_level_key(config):
    config["extra"] = ["x"]
    assert has_error(validate_config(config), "Unknown key 'extra'")


# ----------------- Duplicate keys

def test_duplicate_top_level_key_raises(tmp_path):
    path = write_text(tmp_path, '{"y": ["a"], "y": ["b"]}')
    with pytest.raises(ValueError, match="Duplicate key"):
        read_json_file(path)


def test_duplicate_key_inside_experiment_raises(tmp_path):
    text = '{"experiments": [{"name": "a", "name": "b"}]}'
    with pytest.raises(ValueError, match="Duplicate key"):
        read_json_file(write_text(tmp_path, text))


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
    assert has_error(errors, "Missing required key 'sensitive_features'")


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


# ----------------- Features in both the regular and sensitive list

def test_column_in_regular_and_sensitive(config):
    config["regular_features"] = ["priors_count", "age"]
    errors = validate_config(config)
    assert errors == [
        "Columns in both 'regular_features' and 'sensitive_features': ['age']. "
        "A column can have only one role."
    ]


def test_error_column_in_regular_features(config):
    config["regular_features"].append("error")
    assert has_error(validate_config(config), "Columns in both 'regular_features' and 'error_column'")


# ----------------- Extra: other consistency checks

def test_target_used_as_feature(config):
    config["regular_features"].append("true_class")
    assert has_error(validate_config(config), "'y' columns also listed as features: ['true_class']")


def test_categorical_column_without_role(config):
    config["categorical_features"].append("marital")
    assert has_error(validate_config(config), "Categorical columns with no role")


def test_duplicate_experiment_names(config):
    config["experiments"].append(dict(config["experiments"][0]))
    assert has_error(validate_config(config), "Duplicate experiment name: 'REG + SEN + ERR'")


def test_error_column_in_categorical_is_allowed(config):
    config["categorical_features"].append("error")
    assert validate_config(config) == []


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
    assert "Missing required key 'y_hat'" in message