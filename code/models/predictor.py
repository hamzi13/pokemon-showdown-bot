"""Predict the opponent's next action class from a live poke-env Battle.

Loads models/saved/opponent_predictor.joblib once on import and exposes
predict_opponent(battle), returning {"attack": p, "status": p, "switch": p}.
Running this file directly checks live Battle predictions against rows.csv.gz
on 20 battles from the step 6-A validation split.
"""

import logging
import random
import sys
import time
from pathlib import Path

import joblib
import pandas as pd

# Add code/ to sys.path so sibling packages import cleanly from any entry point.
CODE_DIR = Path(__file__).resolve().parent.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from data.loader import SIM_DIR, iter_decisions
from features.features import FEATURE_NAMES, features

# Define paths and constants shared by prediction and the validation self-test.
MODEL_PATH = CODE_DIR / "models" / "saved" / "opponent_predictor.joblib"
ROWS_PATH = CODE_DIR / "data" / "processed" / "rows.csv.gz"
CLASS_NAMES = ["attack", "status", "switch"]
MIN_ACTOR_RATING = 1500
SPLIT_SEED = 42
SELF_TEST_BATTLES = 20

# Load the saved final model once when this module is imported so live turns stay fast.
MODEL = joblib.load(MODEL_PATH)


def probabilities_to_dict(probabilities, model_classes):
    """Map one probability row into an attack/status/switch dict summing to 1."""
    # Pair each probability column with its label from the model's classes_ array.
    raw_by_class = {}
    for index, class_name in enumerate(model_classes):
        raw_by_class[str(class_name)] = float(probabilities[index])

    # Build a plain dict in the fixed attack / status / switch key order.
    result = {}
    total = 0.0
    for class_name in CLASS_NAMES:
        value = raw_by_class[class_name]
        result[class_name] = value
        total += value

    # Normalize only if floating-point rounding shifted the sum away from 1.0.
    if total > 0.0 and total != 1.0:
        for class_name in CLASS_NAMES:
            result[class_name] = result[class_name] / total

    return result


def predict_opponent(battle):
    """Return predicted opponent action probabilities for one poke-env Battle."""
    # Extract all 106 observer-visible features using the shared feature function.
    feature_values = features(battle)

    # Place values into a one-row DataFrame in the exact FEATURE_NAMES column order.
    ordered_values = []
    for feature_name in FEATURE_NAMES:
        ordered_values.append(feature_values[feature_name])
    feature_frame = pd.DataFrame([ordered_values], columns=FEATURE_NAMES)

    # Score the row and map the output columns to attack, status, and switch.
    probabilities = MODEL.predict_proba(feature_frame)[0]
    return probabilities_to_dict(probabilities, MODEL.classes_)


def load_validation_rows():
    """Load rows.csv.gz and rebuild the exact step 6-A validation split."""
    # Filter to actor_rating >= 1500 first so the battle split matches step 6-A.
    dataframe = pd.read_csv(ROWS_PATH)
    filtered = dataframe[dataframe["actor_rating"] >= MIN_ACTOR_RATING].copy()
    filtered = filtered.reset_index(drop=True)

    # Shuffle sorted unique battle IDs with seed 42 and take the 70%-85% slice.
    battle_ids = sorted(filtered["battle_id"].unique().tolist())
    rng = random.Random(SPLIT_SEED)
    rng.shuffle(battle_ids)

    total_battles = len(battle_ids)
    train_end = int(total_battles * 0.70)
    val_end = int(total_battles * 0.85)
    val_battle_ids = battle_ids[train_end:val_end]

    val_battle_set = set(val_battle_ids)
    val_df = filtered[filtered["battle_id"].isin(val_battle_set)].copy()
    return val_df, val_battle_ids


def make_quiet_logger():
    """Create a silent logger so poke-env replay playback does not spam output."""
    quiet_logger = logging.getLogger("predictor.self_test.poke_env")
    quiet_logger.setLevel(logging.CRITICAL + 1)
    quiet_logger.propagate = False
    if not quiet_logger.handlers:
        quiet_logger.addHandler(logging.NullHandler())
    return quiet_logger


def run_self_test():
    """Verify live Battle predictions match rows.csv.gz on 20 validation battles."""
    start_time = time.perf_counter()

    # Rebuild the step 6-A validation split and keep observer "p1" rows.
    val_df, val_battle_ids = load_validation_rows()
    p1_val_df = val_df[val_df["observer"] == "p1"].copy()
    p1_battle_set = set(p1_val_df["battle_id"].unique().tolist())

    # Pick the first 20 validation battles that have observer "p1" rows.
    selected_battle_ids = []
    for battle_id in val_battle_ids:
        if battle_id in p1_battle_set:
            selected_battle_ids.append(battle_id)
            if len(selected_battle_ids) == SELF_TEST_BATTLES:
                break

    # Compute the model's predict_proba on the matching rows from rows.csv.gz.
    selected_rows = p1_val_df[p1_val_df["battle_id"].isin(selected_battle_ids)].copy()
    selected_rows = selected_rows.reset_index(drop=True)
    csv_probabilities = MODEL.predict_proba(selected_rows[FEATURE_NAMES])

    # Index each raw CSV predict_proba output by (battle_id, turn, observer), matching build_rows.py.
    csv_lookup = {}
    for row_index in range(len(selected_rows)):
        row = selected_rows.iloc[row_index]
        key = (row["battle_id"], int(row["turn"]), row["observer"])
        row_probs = {}
        for class_index, class_name in enumerate(MODEL.classes_):
            row_probs[str(class_name)] = float(csv_probabilities[row_index][class_index])
        csv_lookup[key] = row_probs

    # Replay each battle with iter_decisions("p1") and skip forced decisions as in build_rows.py.
    quiet_logger = make_quiet_logger()
    matched_decisions = 0
    unmatched_decisions = 0
    max_abs_diff = 0.0
    max_sum_error = 0.0
    examples = []

    for battle_id in selected_battle_ids:
        sim_path = SIM_DIR / f"{battle_id}.json.gz"
        for battle, decision in iter_decisions(sim_path, "p1", logger=quiet_logger):
            if decision["forced"]:
                continue

            key = (battle_id, int(decision["turn"]), "p1")
            if key not in csv_lookup:
                unmatched_decisions += 1
                continue

            # Compare predict_opponent(battle) with the matching rows.csv.gz prediction.
            live_probs = predict_opponent(battle)
            csv_probs = csv_lookup[key]
            matched_decisions += 1

            prob_sum = live_probs["attack"] + live_probs["status"] + live_probs["switch"]
            sum_error = abs(prob_sum - 1.0)
            if sum_error > max_sum_error:
                max_sum_error = sum_error

            for class_name in CLASS_NAMES:
                diff = abs(live_probs[class_name] - csv_probs[class_name])
                if diff > max_abs_diff:
                    max_abs_diff = diff

            if len(examples) < 3:
                examples.append((battle_id, int(decision["turn"]), live_probs))

    # Print verification results and fail clearly if parity checks do not pass.
    elapsed_seconds = time.perf_counter() - start_time
    print("=== Predictor Self-Test (Validation Split, Observer p1) ===")
    print(f"Model loaded                : {MODEL_PATH}")
    print(f"Validation battles checked  : {len(selected_battle_ids)}")
    print(f"Decisions matched           : {matched_decisions}")
    print(f"Unmatched unforced decisions: {unmatched_decisions}")
    print(f"Largest |sum(probs) - 1.0|  : {max_sum_error:.3e}")
    print(f"Largest absolute difference : {max_abs_diff:.3e}")

    print("\n3 example outputs of predict_opponent(battle):")
    for index, (battle_id, turn, probs) in enumerate(examples, start=1):
        print(f"  {index}. {battle_id} (turn {turn}): {probs}")

    print(f"\nTotal run time: {elapsed_seconds:.2f} seconds")

    if matched_decisions <= 0:
        raise RuntimeError("Self-test matched 0 decisions.")
    if max_abs_diff >= 1e-9:
        raise RuntimeError(
            f"Largest absolute difference {max_abs_diff:.3e} is not below 1e-9."
        )


if __name__ == "__main__":
    run_self_test()
