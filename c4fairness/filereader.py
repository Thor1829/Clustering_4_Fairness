import copy
from itertools import combinations
import json
from difflib import get_close_matches
from pathlib import Path
from collections import Counter
from collections.abc import Set
import logging
logger = logging.getLogger(__name__)

# Constants for expected keys in the JSON configuration

REQUIRED_KEYS = ["sensitive_features"]
OPTIONAL_KEYS = ["categorical_features", "regular_features"]
PREDICTION_KEYS = ["y", "y_hat", "error_column"]
LIST_KEYS = REQUIRED_KEYS + OPTIONAL_KEYS + PREDICTION_KEYS
TOP_LEVEL_KEYS = LIST_KEYS + ["experiments"]
FEATURE_SET = ["regular_features", "sensitive_features", "error_column"]
TARGET_KEYS = ["y", "y_hat"]
EXPERIMENT_KEYS = ["name", "feature_set"]
DEFAULT_EXPERIMENTS = [{"name": "+REG +SEN +ERR", "feature_set": ["regular_features", "sensitive_features", "error_column"]},
                       {"name": "+REG +SEN", "feature_set": ["regular_features", "sensitive_features"]},
                       {"name": "+REG +ERR", "feature_set": ["regular_features", "error_column"]},
                       {"name": "+REG", "feature_set": ["regular_features"]},
                       {"name": "+SEN +ERR", "feature_set": ["sensitive_features", "error_column"]},
                       {"name": "+SEN", "feature_set": ["sensitive_features"]}]
DEFAULT_EXPERIMENTS_WITHOUT_REGULAR = [{"name": "+SEN +ERR", "feature_set": ["sensitive_features", "error_column"]},
                                       {"name": "+SEN", "feature_set": ["sensitive_features"]}]

# ----------------- Public functions

def read_json_file(file_path: str | Path) -> dict:
    """
    Read and validate a JSON file describing the features and experiments.

    Expected structure:

    {
        OPTIONAL "categorical_features": ["cat1", "cat2"],
        OPTIONAL "regular_features": ["reg1", "reg2"],
        "sensitive_features": ["sens1", "sens2"],
        OPTIONAL "error_column": ["error_column_name"],
        OPTIONAL, ALWAYS PAIRED WITH y_hat "y": ["groundtruth"],
        OPTIONAL, ALWAYS PAIRED WITH y "y_hat": ["prediction"],
        OPTIONAL"experiments": [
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
    """
    path = Path(file_path)
    data = _load_json(path)
    data_errors = validate_config(data)
    if data_errors:
        raise ValueError(
            f"Problems found in {path}:\n" + "\n".join(f"  - {e}" for e in data_errors)
        )
    
    validated_config = {}
    for key in TOP_LEVEL_KEYS:
        if key in data:
            validated_config[key] = data[key]
    return validated_config # Ensures that only the allowed keys are returned. Some can be missing (e.g. regular_features) but if they are present, they must be valid.

def validate_config(data: dict) -> list[str]:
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
    data_keys = data.keys()
    structural_errors = _check_missing_required_keys(data_keys) + _check_unknown_top_level_keys(data_keys) + _check_prediction_keys(data_keys) + _check_values(data)
    experiment_errors = _check_experiments_section(data)
    errors = structural_errors + experiment_errors
    if not structural_errors:               # overlap checks need valid lists
        errors += _check_overlaps(data)
        if not experiment_errors:            # only check if experiments are valid
            errors += _exclude_experiments_without_regular_features(data)
        _remove_duplicate_values(data)
        _remove_unassigned_categorical_features(data)  # This modifies the data in place to remove unused categorical features
    return errors


# ----------------- Helper functions for validation and error checking

# File reading and JSON loading

def _load_json(path: Path) -> dict:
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
    is_file_found = path.is_file()
    if not is_file_found:
        raise FileNotFoundError(f"Config file not found: {path}")
    try:
        with open(path, "r", encoding="utf-8") as file:
            data = json.load(file, object_pairs_hook=_reject_duplicate_keys)
    except ValueError as e:
        raise ValueError(f"Invalid JSON in {path}: {e}") from e
    if not isinstance(data, dict):
        raise ValueError(f"The root of the config {path} must be a JSON object.")
    return data


# Duplicate key rejection

def _reject_duplicate_keys(pairs: list[tuple]) -> dict:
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
    duplicates = _find_duplicates(keys)
    if duplicates:
        raise ValueError(f"Duplicate key(s) in JSON: {duplicates}")
    return dict(pairs)


# Suggestion and type checking

def _suggest(unknown: str, 
             allowed: list[str]) -> str:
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
    if match:
        return f" Did you mean '{match[0]}'?"
    else:
        return ""


def _is_str_list(value) -> bool:
    """Check if the value is a list of strings."""
    if not isinstance(value, list):
        return False
    for item in value:
        if not isinstance(item, str):
            return False
    return True


# Validation helpers for checking keys and values

def _find_duplicates(items: list[str]) -> list[str]:
    """Return the sorted duplicate items; an empty list means all items are unique."""
    counts = Counter(items)
    return sorted(i for i, n in counts.items() if n > 1)


def _check_missing_keys(actual: Set[str],
                        expected: list[str], 
                        prefix: str = "") -> list[str]:
    """Check for missing keys in a set.

    Parameters
    ----------
    actual : set of str
        The set of actual keys.
    expected : list of str
        The list of expected keys.
    prefix : str, optional
        A prefix to add to each error message.

    Returns
    -------
    list
        A list of error messages; an empty list means the keys are valid.
    """
    errors = []
    expected_set = set(expected)
    missing_keys = expected_set - actual
    if missing_keys:
        errors.append(f"{prefix}Missing keys: {sorted(missing_keys)}.")
    return errors


def _check_unknown_keys(keys: Set[str], expected: list[str], prefix: str = "") -> list[str]:
    """Check for unknown keys in the configuration data.

    Parameters
    ----------
    keys : set of str
        The set of keys to check.
    expected : list of str
        The list of expected keys.
    prefix : str, optional
        A prefix to add to each error message.

    Returns
    -------
    list
        A list of error messages; an empty list means the keys are valid.
    """
    errors = []
    expected_set = set(expected)
    for k in sorted(keys - expected_set):
        errors.append(f"{prefix}Unknown key '{k}'.{_suggest(k, expected)}")
    return errors


def _check_missing_required_keys(keys: Set[str]) -> list[str]:
    """Check for missing required keys in the configuration data.

    Parameters
    ----------
    keys : set of str
        The set of keys to check.
    Returns
    -------
    list
        A list of error messages; an empty list means the keys are valid.
    """
    return _check_missing_keys(keys, REQUIRED_KEYS, prefix="")


def _check_unknown_top_level_keys(keys: Set[str]) -> list[str]:
    """Check for unknown top-level keys in the configuration data."""
    return _check_unknown_keys(keys, TOP_LEVEL_KEYS, prefix="")


def _check_values(data: dict) -> list[str]:
    """Check that the values for the keys (in the configuration) are indeed lists of strings."""
    errors = []
    for k in LIST_KEYS:
        if k not in data:
            continue
        values = data[k]
        if not _is_str_list(values): # Will never excute the error if a key isn't present in data!
            errors.append(f"'{k}' must be a list of strings, got: {values!r}")
    return errors

def _remove_duplicate_values(data: dict) -> None:
    """Remove duplicate values from the list per key."""
    for k in LIST_KEYS:
        values = data.get(k)
        if not _is_str_list(values):
            continue
        duplicates = _find_duplicates(values)
        if duplicates:
            logger.warning("Removed duplicate values from %s: %s", k, duplicates)
            data[k] = list(dict.fromkeys(values))


def _exclude_experiments_without_regular_features(data: dict) -> list[str]:
    """Check if 'regular_features' is defined in the config. If not, remove any experiments that require it."""
    if data.get("regular_features"):          # present and non-empty
        return []
    experiments = data["experiments"]
    kept = [e for e in experiments if "regular_features" not in e["feature_set"]]
    if not kept:
        return ["Every experiment requires 'regular_features', but it is not defined."]
    data["experiments"] = kept
    if len(kept) < len(experiments):
        removed = [e["name"] for e in experiments if "regular_features" in e["feature_set"]]
        logger.warning("Removed experiments that require 'regular_features' (not defined): %s.", removed)
    return []


def _check_prediction_keys(keys: Set[str]) -> list[str]:
    """Check the prediction keys: 'y' and 'y_hat' come as a pair, and at least one of
    'error_column' or the pair must be defined."""
    has_y = "y" in keys
    has_y_hat = "y_hat" in keys
    if has_y != has_y_hat:
        return ["'y' and 'y_hat' must be defined together."]
    if not has_y and "error_column" not in keys:
        return ["At least one of 'error_column' or both 'y' and 'y_hat' must be defined."]
    return []


# Experiment checks

def _check_experiments_section(data: dict) -> list[str]:
    """Check the 'experiments' key in the configuration data for structure and content."""
    if "experiments" not in data:
        # Create a list of default experiments if none are provided
        logger.warning("No 'experiments' key found. Using default experiments.")
        data["experiments"] = _create_default_experiments(data)
    experiments = data["experiments"]
    if not isinstance(experiments, list) or not experiments:
        return ["'experiments' must be a non-empty list of dictionary objects."]
    errors = []
    for index, exp in enumerate(experiments):
        errors += _check_single_experiment(exp, index)
    return errors + _check_unique_experiment_names(experiments)

def _create_default_experiments(data: dict) -> list[dict]:
    """Return the list of default experiments."""
    if data.get("regular_features"):  # present and non-empty
        return copy.deepcopy(DEFAULT_EXPERIMENTS)
    else:
        return copy.deepcopy(DEFAULT_EXPERIMENTS_WITHOUT_REGULAR)

def _check_single_experiment(exp: dict, 
                             index: int) -> list[str]:
    """Check an individual experiment dictionary for structure and content."""
    label = f"experiments[{index}]"
    if not isinstance(exp, dict): # immediately return when an invalid experiment is detected
        return [f"{label} must be a dictionary object."]
    errors = (_check_single_experiment_keys(exp, label) + _check_feature_set(exp, label) + _check_experiment_name(exp, label))
    _remove_duplicate_features(exp, label)
    return errors


def _check_experiment_name(exp: dict, label: str) -> list[str]:
    """Check that the 'name' key in an experiment is a non-empty string."""
    if "name" not in exp:
        return []
    name = exp["name"]
    if not isinstance(name, str) or not name.strip():
        return [f"{label}: 'name' must be a non-empty string."]
    return []

def _check_single_experiment_keys(exp: dict, 
                                  label: str) -> list[str]:
    """Check for unknown or missing keys in an experiment dictionary.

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
    key_set = exp.keys()
    prefix = f"{label}: "
    return _check_missing_keys(key_set, EXPERIMENT_KEYS, prefix) + _check_unknown_keys(key_set, EXPERIMENT_KEYS, prefix)

def _check_feature_set(exp: dict, label: str) -> list[str]:
    """Check that the 'feature_set' in an experiment is a list of allowed feature set names.

    Parameters
    ----------
    exp : dict
        The experiment dictionary to check.
    label : str
        A label to prepend to each error message.
    Returns
    -------
    list
        A list of error messages; an empty list means the feature set is valid.        
    """
    if "feature_set" not in exp:
        return []
    feature_set = exp["feature_set"]
    if not _is_str_list(feature_set):
        return [f"{label}: 'feature_set' must be a list of strings."]
    if not feature_set:
        return [f"{label}: 'feature_set' is empty."]
    errors = []
    for item in feature_set:
        if item not in FEATURE_SET:
            hint = _suggest(item, FEATURE_SET)
            errors.append(f"{label}: unknown feature set '{item}'.{hint}")
    return errors

def _check_unique_experiment_names(experiments: list[dict]) -> list[str]:
    """Check for duplicate experiment names in the list of experiments."""
    names = [exp["name"] for exp in experiments
             if isinstance(exp, dict) and isinstance(exp.get("name"), str)]
    return [f"Duplicate experiment name: '{d}'." for d in _find_duplicates(names)]


def _remove_duplicate_features(exp: dict, label: str) -> None:
    """Remove duplicate features in the feature set of an experiment."""
    feature_set = exp.get("feature_set")
    if not _is_str_list(feature_set):
        return
    duplicates = _find_duplicates(feature_set)
    if duplicates:
        logger.warning("Removed duplicate features from %s: %s", label, duplicates)
        exp["feature_set"] = list(dict.fromkeys(feature_set))


# Overlap and role checks for features and targets

def _check_overlaps(data: dict) -> list[str]:
    """Check for various overlaps and inconsistencies in the configuration data."""
    return (_check_feature_set_overlap(data)
            + _check_target_leakage(data)
            + _check_target_overlap(data))

def _check_feature_set_overlap(data: dict) -> list[str]:
    """Check that no column has more than one feature set (regular, sensitive, error)."""
    errors = []
    for a, b in combinations(FEATURE_SET, 2):
        common = sorted(set(data.get(a, [])) & set(data.get(b, [])))
        if common:
            errors.append(f"Columns in both '{a}' and '{b}': {common}. "
                          f"A column can have only one feature set.")
    return errors

def _check_target_leakage(data: dict) -> list[str]:
    """Check for target columns (y, y_hat) that are also listed as features."""

    used = set(data.get("categorical_features", [])).union(*(data.get(k, []) for k in FEATURE_SET))
    errors = []
    for key in TARGET_KEYS:
        leak = sorted(set(data.get(key, [])) & used) # document leaked target columns
        if leak:
            errors.append(f"'{key}' columns also listed as features: {leak}.")
    return errors

def _check_target_overlap(data: dict) -> list[str]:
    """Check that 'y' and 'y_hat' do not share columns."""
    common = sorted(set(data.get("y", [])) & set(data.get("y_hat", [])))
    if not common:
        return []
    return [f"Columns in both 'y' and 'y_hat': {common}."]

def _remove_unassigned_categorical_features(data: dict) -> None:
    """Remove categorical columns that have no feature set (regular, sensitive or error)."""
    cat_features = data.get("categorical_features", [])
    if not cat_features:
        return
    assigned = set().union(*(data.get(k, []) for k in FEATURE_SET))
    unassigned = sorted(set(cat_features) - assigned)
    if not unassigned:
        return
    unassigned_set = set(unassigned)
    data["categorical_features"] = [col for col in cat_features if col not in unassigned_set]
    logger.warning("Categorical columns with no feature set removed from configuration: %s.", unassigned)