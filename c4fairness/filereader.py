from itertools import combinations
import json
from difflib import get_close_matches
from pathlib import Path
import os


# Constants for expected keys in the JSON configuration

LIST_KEYS = ["categorical_features", "regular_features", "sensitive_features",
             "error_column", "y", "y_hat"]
TOP_LEVEL_KEYS = LIST_KEYS + ["experiments"]
FEATURE_SET = ["regular_features", "sensitive_features", "error_column"]
TARGET_KEYS = ["y", "y_hat"]
EXPERIMENT_KEYS = ["name", "feature_set"]
ALLOWED_FEATURE_SETS = FEATURE_SET  # feature_set can only include these keys



# ----------------- Public functions

def read_json_file(file_path):
    """
    Read and validate a JSON file describing the features and experiments.

    Expected structure:

    {
        "categorical_features": ["cat1", "cat2"],
        "regular_features": ["reg1", "reg2"],
        "sensitive_features": ["sens1", "sens2"],
        "error_column": ["error_column_name"],
        "y": ["groundtruth"],
        "y_hat": ["prediction"],
        "experiments": [
            {"name": "exp1", "feature_set": ["regular_features", "sensitive_features"]},
            {"name": "exp2", "feature_set": ["regular_features", "error_column"]}
        ]
    }

    Parameters
    ----------
    file_path : str or Path
        Path to the JSON file.

    Returns
    -------
    dict
        The validated configuration, containing the feature lists and experiments.

    Raises
    ------
    FileNotFoundError
        If the file does not exist.
    ValueError
        If the file is not valid JSON or the content is inconsistent.
    KeyError
        If required keys are missing.
    TypeError
        If values have the wrong type.
    """
    path = Path(file_path)
    data = _load_json(path)
    data_errors = validate_config(data)
    if data_errors:
        raise ValueError(
            f"Problems found in {path}:\n" + "\n".join(f"  - {e}" for e in data_errors)
        )
    return {key: data[key] for key in TOP_LEVEL_KEYS}

def validate_config(data):
    """Return a list of error messages; an empty list means the config is valid.
    
    Parameters
    ----------
    data : dict
        The configuration data to validate.

    Returns
    -------
    list of str
        A list of error messages (if any errors are found).
    """
    structural_errors = _check_top_level_keys(data) + _check_if_values_are_lists(data)
    errors = structural_errors + _check_experiments_section(data)
    if not structural_errors:               # overlap checks need valid lists
        errors += _check_overlaps(data)
    return errors



# ----------------- Helper functions for validation and error checking

# File reading and JSON loading
def _load_json(path):
    """Load a JSON file and return its content as a dictionary, checking for duplicates.
    Parameters
    ----------
    path : Path
        The path to the JSON file.

    Returns
    -------
    dict
        The configuration data.

    Raises
    ------
    FileNotFoundError
        If the file is not found.
    ValueError
        If the JSON is invalid or has duplicate keys.
    """
    is_file_found = os.path.isfile(path)
    if not is_file_found:
        raise FileNotFoundError(f"Config file not found: {path}")
    try:
        with open(path, "r", encoding="utf-8") as file:
            data = json.load(file, object_pairs_hook=_reject_duplicate_keys)
    except json.JSONDecodeError as e:
        raise ValueError(f"Invalid JSON in {path}: {e}") from e
    if not isinstance(data, dict):
        raise ValueError("The root of the config must be a JSON object.")
    return data


# Suggestion and type checking
def _suggest(unknown, allowed):
    """Return a ' Did you mean ...?' hint, or an empty string.
    Parameters
    ----------
    unknown : str
        The unknown key.
    allowed : list of str
        The list of allowed keys.

    Returns
    -------
    str
        A hint message or an empty string.
    """
    match = get_close_matches(str(unknown), allowed, n=1, cutoff=0.6)
    return f" Did you mean '{match[0]}'?" if match else ""

def _is_str_list(value):
    """Check if the value is a list of strings."""
    if not isinstance(value, list):
        return False
    for array_obj in value:
        if not isinstance(array_obj, str):
            return False
    return True


# Duplicate key rejection
def _reject_duplicate_keys(pairs):
    """Reject duplicate keys in a JSON object. Raise ValueError if duplicates are found.
    Parameters
    ----------
    pairs : list of tuple
        A list of (key, value) pairs.

    Returns
    -------
    dict
        A dictionary with unique keys.

    Raises
    ------
    ValueError
        If duplicate keys are found.
    """
    keys = [k for k, _ in pairs]
    duplicates = sorted({k for k in keys if keys.count(k) > 1})
    if duplicates:
        raise ValueError(f"Duplicate key(s) in JSON: {duplicates}")
    return dict(pairs)


# Validation helpers for checking keys and values
def _check_keys(actual, expected, prefix=""):
    """Check for unknown or missing keys in a dictionary.
    
    Parameters
    ----------
    actual : dict
        The dictionary to check.
    expected : list
        The list of expected keys.
    prefix : str, optional
        A prefix to add to each error message.
    
    Returns
    -------
    list
        A list of error messages.
    """
    errors = []
    for k in actual:
        if k not in expected:
            errors.append(f"{prefix}Unknown key '{k}'.{_suggest(k, expected)}")
    for k in expected:
        if k not in actual:
            errors.append(f"{prefix}Missing required key '{k}'.")
    return errors

def _check_top_level_keys(data):
    """Check for unknown or missing top-level keys in the configuration data. Calls _check_keys.
    Parameters
    ----------
    data : dict
        The configuration data to check.
    Returns
    -------
    list
        A list of error messages; an empty list means the keys are valid.
    """
    return _check_keys(data, TOP_LEVEL_KEYS)

def _check_single_experiment_keys(exp, label):
    """Check for unknown or missing keys in an experiment dictionary. Calls _check_keys.
    Parameters
    ----------
    exp : dict
        The experiment dictionary to check.
    label : str
        A label to prepend to each error message.
    Returns
    -------
    list
        A list of error messages; an empty list means the keys are valid.
    """
    return _check_keys(exp, EXPERIMENT_KEYS, prefix=f"{label}: ")

def _check_if_values_are_lists(data):
    """Check that the values for the keys are indeed lists of strings."""
    errors = []
    for k in LIST_KEYS:
        if k in data and not _is_str_list(data[k]):
            errors.append(f"'{k}' must be a list of strings, got: {data[k]!r}")
    return errors

def _check_feature_set(exp, label):
    """Check that the 'feature_set' in an experiment is a list of allowed feature set names."""
    if "feature_set" not in exp:
        return []
    
    feature_set = exp["feature_set"]
    if not _is_str_list(feature_set):
        return [f"{label}: 'feature_set' must be a list of strings."]
    
    errors = []
    for item in feature_set:
        if item not in ALLOWED_FEATURE_SETS:
            hint = _suggest(item, ALLOWED_FEATURE_SETS)
            errors.append(f"{label}: unknown feature set '{item}'.{hint}")
    return errors


# Experiment checks
# todo: expand so that if experiments is not present, a list of default experiments is created (see your written notebook)
def _check_experiments_section(data):
    """Check the 'experiments' key in the configuration data for structure and content."""
    if "experiments" not in data:
        # Create a list of default experiments if none are provided
        data["experiments"] = _create_default_experiments()
    experiments = data["experiments"]
    if not isinstance(experiments, list) or not experiments:
        return ["'experiments' must be a non-empty list of dictionary objects."]
    errors = []
    for index, exp in enumerate(experiments):
        errors += _check_single_experiment(exp, index)
    return errors + _check_unique_experiment_names(experiments)

def _create_default_experiments():
    return None  # Placeholder for default experiment creation logic

def _check_single_experiment(exp, index):
    """Check an individual experiment dictionary for structure and content."""
    label = f"experiments[{index}]"
    if not isinstance(exp, dict):
        return [f"{label} must be a dictionary object."]
    return _check_single_experiment_keys(exp, label) + _check_feature_set(exp, label)

def _check_unique_experiment_names(experiments):
    """Check for duplicate experiment names in the list of experiments."""
    names = []
    for exp in experiments:
        if isinstance(exp, dict) and isinstance(exp.get("name"), str):
            names.append(exp["name"])

    duplicates = set()
    for name in names:
        if names.count(name) > 1:
            duplicates.add(name)

    errors = []
    for name in sorted(duplicates):
        errors.append(f"Duplicate experiment name: '{name}'.")
    return errors


# Overlap and role checks for features and targets
def _check_overlaps(data):
    """Check for various overlaps and inconsistencies in the configuration data."""
    return (_check_feature_set_overlap(data)
            + _check_target_leakage(data)
            + _check_target_overlap(data)
            + _check_categorical_roles(data))

def _check_feature_set_overlap(data):
    """Check that no column has more than one feature set (regular, sensitive, error)."""
    errors = []
    for a, b in combinations(FEATURE_SET, 2):
        common = sorted(set(data[a]) & set(data[b]))
        if common:
            errors.append(f"Columns in both '{a}' and '{b}': {common}. "
                          f"A column can have only one feature set.")
    return errors

def _check_target_leakage(data):
    """Check for target columns (y, y_hat) that are also listed as features."""
    used = set(data["categorical_features"]).union(*(data[k] for k in FEATURE_SET))
    errors = []
    for key in TARGET_KEYS:
        leak = sorted(set(data[key]) & used)
        if leak:
            errors.append(f"'{key}' columns also listed as features: {leak}.")
    return errors

def _check_target_overlap(data):
    """Check that 'y' and 'y_hat' do not share columns."""
    common = sorted(set(data["y"]) & set(data["y_hat"]))
    if not common:
        return []
    return [f"Columns in both 'y' and 'y_hat': {common}."]

def _check_categorical_roles(data):
    """Check for categorical columns that have no role (regular, sensitive or error)."""
    roles = set().union(*(data[k] for k in FEATURE_SET))
    no_role = sorted(set(data["categorical_features"]) - roles)
    if not no_role:
        return []
    return [f"Categorical columns with no feature set "
            f"(not regular, sensitive or error): {no_role}."]