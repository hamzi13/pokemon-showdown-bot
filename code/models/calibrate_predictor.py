"""Check calibration of the trained opponent predictor and save the final model.

Reads data/processed/rows.csv.gz, rebuilds the exact 6-A battle split, and checks
validation reliability of models/saved/hist_gradient_boosting.joblib.
Tests isotonic calibration on validation half A vs half B, saves a reliability plot
to models/figures/reliability_6b.png, writes results to models/results_6b.txt, and
saves the chosen final model to models/saved/opponent_predictor.joblib.
"""

import random
import sys
import time
from pathlib import Path

import joblib
import matplotlib

# Use the non-interactive Agg backend so plotting works cleanly from PowerShell.
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.metrics import log_loss

# Add code/ to sys.path so sibling packages like features.features import cleanly.
CODE_DIR = Path(__file__).resolve().parent.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from features.features import FEATURE_NAMES

# Define input and output file paths relative to code/.
ROWS_PATH = CODE_DIR / "data" / "processed" / "rows.csv.gz"
RAW_MODEL_PATH = CODE_DIR / "models" / "saved" / "hist_gradient_boosting.joblib"
FINAL_MODEL_PATH = CODE_DIR / "models" / "saved" / "opponent_predictor.joblib"
FIGURES_DIR = CODE_DIR / "models" / "figures"
FIGURE_PATH = FIGURES_DIR / "reliability_6b.png"
RESULTS_PATH = CODE_DIR / "models" / "results_6b.txt"

# Match the step 6-A filter, split seed, class order, and calibration decision rules.
MIN_ACTOR_RATING = 1500
SPLIT_SEED = 42
CLASS_NAMES = ["attack", "status", "switch"]
PROBABILITY_CLIP_MIN = 1e-15
NUM_RELIABILITY_BINS = 10
MIN_LOG_LOSS_IMPROVEMENT = 0.002

# Record the exact step 6-A split row counts so we can verify an identical split.
EXPECTED_TRAIN_ROWS = 529672
EXPECTED_VAL_ROWS = 111106
EXPECTED_TEST_ROWS = 114405


def log_line(report_lines, text=""):
    """Print one line to the terminal and record it for results_6b.txt."""
    print(text)
    report_lines.append(text)


def load_filtered_rows(rows_path):
    """Load rows.csv.gz and keep only rows with actor_rating >= 1500."""
    # Read the full dataset and drop lower-rated actor rows to match step 6-A.
    dataframe = pd.read_csv(rows_path)
    total_rows = len(dataframe)
    filtered = dataframe[dataframe["actor_rating"] >= MIN_ACTOR_RATING].copy()
    filtered = filtered.reset_index(drop=True)
    return filtered, total_rows


def split_by_battle_id(dataframe, seed):
    """Split rows into 70% train, 15% validation, and 15% test by battle_id."""
    # Sort unique battle IDs first so shuffling with seed 42 matches step 6-A exactly.
    battle_ids = sorted(dataframe["battle_id"].unique().tolist())
    rng = random.Random(seed)
    rng.shuffle(battle_ids)

    # Slice the shuffled battle list into 70% train, 15% validation, and 15% test.
    total_battles = len(battle_ids)
    train_end = int(total_battles * 0.70)
    val_end = int(total_battles * 0.85)

    train_battle_set = set(battle_ids[:train_end])
    val_battle_set = set(battle_ids[train_end:val_end])
    test_battle_set = set(battle_ids[val_end:])

    # Assign every row to the split that owns its battle_id so battles never leak.
    train_df = dataframe[dataframe["battle_id"].isin(train_battle_set)].copy()
    val_df = dataframe[dataframe["battle_id"].isin(val_battle_set)].copy()
    test_df = dataframe[dataframe["battle_id"].isin(test_battle_set)].copy()

    # Check the actual split DataFrames to confirm zero battle IDs appear twice.
    train_ids_seen = set(train_df["battle_id"].unique().tolist())
    val_ids_seen = set(val_df["battle_id"].unique().tolist())
    test_ids_seen = set(test_df["battle_id"].unique().tolist())
    overlap_ids = (
        (train_ids_seen & val_ids_seen)
        | (train_ids_seen & test_ids_seen)
        | (val_ids_seen & test_ids_seen)
    )

    return train_df, val_df, test_df, len(overlap_ids)


def split_validation_in_half(val_df, seed):
    """Split validation rows into two disjoint halves (A and B) by battle_id."""
    # Sort and shuffle validation battle IDs so half A and half B share no battles.
    val_battle_ids = sorted(val_df["battle_id"].unique().tolist())
    rng = random.Random(seed)
    rng.shuffle(val_battle_ids)

    midpoint = len(val_battle_ids) // 2
    half_a_ids = set(val_battle_ids[:midpoint])
    half_b_ids = set(val_battle_ids[midpoint:])

    # Filter validation rows into half A (for fitting calibration) and half B (for testing).
    half_a_df = val_df[val_df["battle_id"].isin(half_a_ids)].copy()
    half_b_df = val_df[val_df["battle_id"].isin(half_b_ids)].copy()

    overlap_ids = set(half_a_df["battle_id"].unique().tolist()) & set(
        half_b_df["battle_id"].unique().tolist()
    )
    return half_a_df, half_b_df, len(overlap_ids)


def align_probabilities(probabilities, model_classes):
    """Reorder probability columns to match CLASS_NAMES (attack, status, switch)."""
    # Build a lookup from each class label to its column index in model output.
    class_to_index = {}
    for index, class_name in enumerate(model_classes):
        class_to_index[class_name] = index

    # Copy each class column into the fixed CLASS_NAMES order.
    num_rows = probabilities.shape[0]
    aligned = np.zeros((num_rows, len(CLASS_NAMES)), dtype=float)
    for target_index, class_name in enumerate(CLASS_NAMES):
        source_index = class_to_index[class_name]
        aligned[:, target_index] = probabilities[:, source_index]
    return aligned


def compute_clipped_log_loss(labels, probabilities):
    """Compute multiclass log loss after clipping probabilities to [1e-15, 1]."""
    # Clip exact zeros so log loss never blows up to infinity.
    clipped = np.clip(probabilities, PROBABILITY_CLIP_MIN, 1.0)
    return float(log_loss(labels, clipped, labels=CLASS_NAMES))


def compute_class_reliability(class_probabilities, true_is_class):
    """Bin one class's probabilities into 10 intervals and compute bin stats and ECE."""
    total_rows = len(class_probabilities)
    bin_rows = []
    expected_calibration_error = 0.0

    # Walk through the 10 equal-width bins: [0.0, 0.1), ..., [0.9, 1.0].
    for bin_index in range(NUM_RELIABILITY_BINS):
        low_edge = bin_index / NUM_RELIABILITY_BINS
        high_edge = (bin_index + 1) / NUM_RELIABILITY_BINS

        # Include 1.0 in the top bin so every probability in [0, 1] lands in one bin.
        if bin_index == NUM_RELIABILITY_BINS - 1:
            in_bin = (class_probabilities >= low_edge) & (
                class_probabilities <= high_edge
            )
        else:
            in_bin = (class_probabilities >= low_edge) & (
                class_probabilities < high_edge
            )

        bin_count = int(in_bin.sum())
        if bin_count == 0:
            continue

        # Measure average predicted probability and true class rate inside this bin.
        mean_predicted = float(class_probabilities[in_bin].mean())
        actual_share = float(true_is_class[in_bin].mean())
        weight = bin_count / total_rows
        expected_calibration_error += weight * abs(mean_predicted - actual_share)

        bin_rows.append(
            {
                "label": f"{low_edge:.1f}-{high_edge:.1f}",
                "count": bin_count,
                "mean_predicted": mean_predicted,
                "actual_share": actual_share,
            }
        )

    return bin_rows, expected_calibration_error


def compute_all_class_reliability(labels, probabilities):
    """Compute reliability bins and ECE separately for attack, status, and switch."""
    bins_by_class = {}
    ece_by_class = {}

    # Evaluate each class one-vs-rest so we can inspect calibration per action type.
    for class_index, class_name in enumerate(CLASS_NAMES):
        class_probabilities = probabilities[:, class_index]
        true_is_class = (labels == class_name).to_numpy(dtype=float)
        bin_rows, class_ece = compute_class_reliability(
            class_probabilities, true_is_class
        )
        bins_by_class[class_name] = bin_rows
        ece_by_class[class_name] = class_ece

    return bins_by_class, ece_by_class


def log_reliability_tables(bins_by_class, ece_by_class, report_lines):
    """Print the 10-bin reliability table and ECE for each of the 3 classes."""
    log_line(report_lines, "")
    log_line(report_lines, "=== Step 3: Validation Reliability Tables (Raw HGB) ===")

    # Print one table per class so miscalibrated probability ranges stand out clearly.
    for class_name in CLASS_NAMES:
        log_line(report_lines, "")
        log_line(report_lines, f"--- Class: {class_name} ---")
        log_line(
            report_lines,
            f"  {'bin':<8}  {'rows':>8}  {'mean_pred':>10}  {'actual_share':>12}",
        )
        for entry in bins_by_class[class_name]:
            log_line(
                report_lines,
                f"  {entry['label']:<8}  {entry['count']:>8,d}  "
                f"{entry['mean_predicted']:>10.6f}  {entry['actual_share']:>12.6f}",
            )
        log_line(
            report_lines,
            f"  Expected calibration error ({class_name}): {ece_by_class[class_name]:.6f}",
        )

    # Also report the simple average ECE across the three classes.
    mean_ece = sum(ece_by_class.values()) / len(CLASS_NAMES)
    log_line(report_lines, "")
    log_line(report_lines, f"Mean expected calibration error (3 classes): {mean_ece:.6f}")


def save_reliability_figure(bins_by_class, ece_by_class, output_path):
    """Save a 3-panel reliability diagram (attack, status, switch) to output_path."""
    # Create the figures folder if it does not exist yet.
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(1, 3, figsize=(12, 4))

    # Draw one calibration panel per class with a dashed y = x reference line.
    for index, class_name in enumerate(CLASS_NAMES):
        axis = axes[index]
        mean_predicted_values = []
        actual_share_values = []
        for entry in bins_by_class[class_name]:
            mean_predicted_values.append(entry["mean_predicted"])
            actual_share_values.append(entry["actual_share"])

        axis.plot(
            [0.0, 1.0],
            [0.0, 1.0],
            linestyle="--",
            color="0.5",
            label="Perfect (y = x)",
        )
        axis.plot(
            mean_predicted_values,
            actual_share_values,
            marker="o",
            color="black",
            label="Raw HGB",
        )
        axis.set_xlim(0.0, 1.0)
        axis.set_ylim(0.0, 1.0)
        axis.set_xlabel("Mean predicted probability")
        axis.set_ylabel("Actual share")
        axis.set_title(f"{class_name} (ECE = {ece_by_class[class_name]:.4f})")
        axis.grid(True, alpha=0.3)
        axis.legend(loc="upper left")

    figure.suptitle("Validation Reliability Diagram: HistGradientBoosting")
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def log_ece_summary(label_text, ece_by_class, report_lines):
    """Print per-class and mean ECE for one model on validation half B."""
    mean_ece = sum(ece_by_class.values()) / len(CLASS_NAMES)
    log_line(report_lines, f"{label_text} expected calibration error:")
    for class_name in CLASS_NAMES:
        log_line(report_lines, f"  {class_name:<8}: {ece_by_class[class_name]:.6f}")
    log_line(report_lines, f"  {'mean':<8}: {mean_ece:.6f}")


def main():
    """Run reliability checks, test isotonic calibration, and save the final model."""
    start_time = time.perf_counter()
    report_lines = []

    # Step 1: load rows.csv.gz, filter actor_rating >= 1500, and rebuild the 6-A split.
    log_line(report_lines, "=== Step 1: Data Filter and Battle-Level Split (seed=42) ===")
    log_line(report_lines, f"Loading rows from: {ROWS_PATH}")
    dataframe, total_rows = load_filtered_rows(ROWS_PATH)
    log_line(report_lines, f"Total rows loaded            : {total_rows:,}")
    log_line(
        report_lines,
        f"Rows with actor_rating >= {MIN_ACTOR_RATING}: {len(dataframe):,}",
    )

    train_df, val_df, test_df, overlap_count = split_by_battle_id(dataframe, SPLIT_SEED)
    log_line(
        report_lines,
        f"Train      : {len(train_df):>9,} rows | {train_df['battle_id'].nunique():>6,} battles",
    )
    log_line(
        report_lines,
        f"Validation : {len(val_df):>9,} rows | {val_df['battle_id'].nunique():>6,} battles",
    )
    log_line(
        report_lines,
        f"Test       : {len(test_df):>9,} rows | {test_df['battle_id'].nunique():>6,} battles (held out)",
    )
    log_line(report_lines, f"Battle IDs in more than one split: {overlap_count}")

    # Verify the rebuilt split matches step 6-A exactly before evaluating any model.
    if overlap_count != 0:
        raise ValueError(f"Expected 0 overlapping battle IDs, found {overlap_count}")
    if (
        len(train_df) != EXPECTED_TRAIN_ROWS
        or len(val_df) != EXPECTED_VAL_ROWS
        or len(test_df) != EXPECTED_TEST_ROWS
    ):
        raise ValueError(
            "Split sizes do not match step 6-A: "
            f"train={len(train_df)}, val={len(val_df)}, test={len(test_df)}"
        )

    # Step 2: load the trained HistGradientBoosting model and predict on validation.
    log_line(report_lines, "")
    log_line(report_lines, "=== Step 2: Load Saved HistGradientBoosting Model ===")
    log_line(report_lines, f"Loading model from: {RAW_MODEL_PATH}")
    raw_model = joblib.load(RAW_MODEL_PATH)

    val_features = val_df[FEATURE_NAMES]
    val_labels = val_df["opp_class"]
    raw_val_probs = align_probabilities(
        raw_model.predict_proba(val_features), raw_model.classes_
    )
    raw_val_log_loss = compute_clipped_log_loss(val_labels, raw_val_probs)
    log_line(report_lines, f"Validation rows scored : {len(val_features):,}")
    log_line(report_lines, f"Feature columns used   : {len(FEATURE_NAMES)}")
    log_line(report_lines, f"Class order            : {', '.join(CLASS_NAMES)}")
    log_line(report_lines, f"Raw validation log loss: {raw_val_log_loss:.6f}")

    # Step 3: build 10-bin reliability tables and ECE for each class on validation.
    val_bins_by_class, val_ece_by_class = compute_all_class_reliability(
        val_labels, raw_val_probs
    )
    log_reliability_tables(val_bins_by_class, val_ece_by_class, report_lines)

    # Step 4: plot and save the 3-panel reliability diagram.
    save_reliability_figure(val_bins_by_class, val_ece_by_class, FIGURE_PATH)
    log_line(report_lines, "")
    log_line(report_lines, "=== Step 4: Reliability Figure ===")
    log_line(report_lines, f"Saved 3-panel reliability figure to: {FIGURE_PATH}")

    # Step 5: split validation into halves A and B by battle_id and test isotonic calibration.
    log_line(report_lines, "")
    log_line(report_lines, "=== Step 5: Calibration Fix Test (Validation Half A -> Half B) ===")
    half_a_df, half_b_df, val_half_overlap = split_validation_in_half(val_df, SPLIT_SEED)
    log_line(
        report_lines,
        f"Half A (calibration fit)  : {len(half_a_df):>7,} rows | "
        f"{half_a_df['battle_id'].nunique():>5,} battles",
    )
    log_line(
        report_lines,
        f"Half B (calibration test) : {len(half_b_df):>7,} rows | "
        f"{half_b_df['battle_id'].nunique():>5,} battles",
    )
    log_line(report_lines, f"Battle IDs in both halves : {val_half_overlap}")

    if val_half_overlap != 0:
        raise ValueError(
            f"Expected 0 overlapping battle IDs between half A and half B, found {val_half_overlap}"
        )

    # Fit isotonic calibration on half A while keeping the base HGB model frozen.
    half_a_features = half_a_df[FEATURE_NAMES]
    half_a_labels = half_a_df["opp_class"]
    half_a_weights = half_a_df["row_weight"]

    calibrated_model = CalibratedClassifierCV(
        FrozenEstimator(raw_model),
        method="isotonic",
    )
    calibrated_model.fit(
        half_a_features,
        half_a_labels,
        sample_weight=half_a_weights,
    )

    # Score both raw and isotonic-calibrated models on half B.
    half_b_features = half_b_df[FEATURE_NAMES]
    half_b_labels = half_b_df["opp_class"]

    raw_half_b_probs = align_probabilities(
        raw_model.predict_proba(half_b_features), raw_model.classes_
    )
    calibrated_half_b_probs = align_probabilities(
        calibrated_model.predict_proba(half_b_features), calibrated_model.classes_
    )

    raw_half_b_log_loss = compute_clipped_log_loss(half_b_labels, raw_half_b_probs)
    calibrated_half_b_log_loss = compute_clipped_log_loss(
        half_b_labels, calibrated_half_b_probs
    )

    _, raw_half_b_ece = compute_all_class_reliability(half_b_labels, raw_half_b_probs)
    _, calibrated_half_b_ece = compute_all_class_reliability(
        half_b_labels, calibrated_half_b_probs
    )

    log_line(report_lines, "")
    log_line(report_lines, f"Half B raw model log loss        : {raw_half_b_log_loss:.6f}")
    log_line(
        report_lines,
        f"Half B calibrated model log loss : {calibrated_half_b_log_loss:.6f}",
    )
    log_line(report_lines, "")
    log_ece_summary("Half B raw model", raw_half_b_ece, report_lines)
    log_line(report_lines, "")
    log_ece_summary("Half B calibrated model", calibrated_half_b_ece, report_lines)

    # Step 6: apply the 0.002 log-loss improvement rule and save the chosen final model.
    log_line(report_lines, "")
    log_line(report_lines, "=== Step 6: Final Model Decision ===")
    log_loss_improvement = raw_half_b_log_loss - calibrated_half_b_log_loss
    log_line(
        report_lines,
        f"Log loss improvement (raw - calibrated): {log_loss_improvement:+.6f}",
    )
    log_line(
        report_lines,
        f"Required improvement threshold         : {MIN_LOG_LOSS_IMPROVEMENT:.6f}",
    )

    if log_loss_improvement >= MIN_LOG_LOSS_IMPROVEMENT:
        final_model = calibrated_model
        chosen_model_name = "calibrated HistGradientBoosting (isotonic)"
        decision_reason = (
            f"Calibrated log loss on half B ({calibrated_half_b_log_loss:.6f}) is lower "
            f"than raw ({raw_half_b_log_loss:.6f}) by {log_loss_improvement:.6f}, "
            f"which meets the >= {MIN_LOG_LOSS_IMPROVEMENT:.3f} threshold."
        )
    else:
        final_model = raw_model
        chosen_model_name = "raw HistGradientBoosting"
        decision_reason = (
            f"Calibrated log loss on half B ({calibrated_half_b_log_loss:.6f}) improved "
            f"over raw ({raw_half_b_log_loss:.6f}) by {log_loss_improvement:+.6f}, "
            f"which is below the >= {MIN_LOG_LOSS_IMPROVEMENT:.3f} threshold."
        )

    log_line(report_lines, f"Chosen final model: {chosen_model_name}")
    log_line(report_lines, f"Reason            : {decision_reason}")

    FINAL_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_model, FINAL_MODEL_PATH)
    log_line(report_lines, f"Saved final model to: {FINAL_MODEL_PATH}")

    # Step 7: record elapsed time and write every printed line to results_6b.txt.
    elapsed_seconds = time.perf_counter() - start_time
    log_line(report_lines, "")
    log_line(report_lines, f"Report written to : {RESULTS_PATH}")
    log_line(report_lines, f"Total run time    : {elapsed_seconds:.2f} seconds")

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text("\n".join(report_lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
