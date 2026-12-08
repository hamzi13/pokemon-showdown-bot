"""Train and evaluate opponent action predictors on high-rated Showdown rows.

Reads data/processed/rows.csv.gz, keeps rows with actor_rating >= 1500, and
splits battles 70/15/15 into train, validation, and test by battle_id.
Trains two baselines, logistic regression, and HistGradientBoosting, writes
validation results to models/results_6a.txt, and saves trained models to models/saved/.
"""

import random
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, log_loss, recall_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# Add code/ to sys.path so sibling packages like features.features import cleanly.
CODE_DIR = Path(__file__).resolve().parent.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from features.features import FEATURE_NAMES

ROWS_PATH = CODE_DIR / "data" / "processed" / "rows.csv.gz"
RESULTS_PATH = CODE_DIR / "models" / "results_6a.txt"
SAVED_MODELS_DIR = CODE_DIR / "models" / "saved"

MIN_ACTOR_RATING = 1500
SPLIT_SEED = 42
CLASS_NAMES = ["attack", "status", "switch"]
PROBABILITY_CLIP_MIN = 1e-15


def log_line(report_lines, text=""):
    """Print one line to the terminal and record it for results_6a.txt."""
    print(text)
    report_lines.append(text)


def load_filtered_rows(rows_path):
    """Load rows.csv.gz and keep only rows with actor_rating >= 1500."""
    print(f"Loading rows from {rows_path}...")
    dataframe = pd.read_csv(rows_path)
    total_rows = len(dataframe)

    # Filter to high-rated actor decisions so models learn stronger play.
    filtered = dataframe[dataframe["actor_rating"] >= MIN_ACTOR_RATING].copy()
    filtered = filtered.reset_index(drop=True)
    return filtered, total_rows


def split_by_battle_id(dataframe, seed):
    """Split rows into 70% train, 15% validation, and 15% test by battle_id."""
    # Sort unique battle IDs first so shuffling with a fixed seed is reproducible.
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

    # Assign every row to the split that owns its battle_id so no battle leaks across splits.
    train_df = dataframe[dataframe["battle_id"].isin(train_battle_set)].copy()
    val_df = dataframe[dataframe["battle_id"].isin(val_battle_set)].copy()
    test_df = dataframe[dataframe["battle_id"].isin(test_battle_set)].copy()

    # Check the actual split DataFrames to confirm zero battle IDs appear in two splits.
    train_ids_seen = set(train_df["battle_id"].unique().tolist())
    val_ids_seen = set(val_df["battle_id"].unique().tolist())
    test_ids_seen = set(test_df["battle_id"].unique().tolist())
    overlap_ids = (
        (train_ids_seen & val_ids_seen)
        | (train_ids_seen & test_ids_seen)
        | (val_ids_seen & test_ids_seen)
    )

    return train_df, val_df, test_df, len(overlap_ids)


def align_probabilities(probabilities, model_classes):
    """Reorder probability columns to match CLASS_NAMES (attack, status, switch)."""
    # Build a lookup from class label to its column index in the model output.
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


def predict_majority(train_labels, num_val_rows):
    """Return 1/0/0 validation probabilities for the most common class in train."""
    # Count each class in train_labels to find the single most frequent class.
    best_class_index = 0
    best_count = -1
    for index, class_name in enumerate(CLASS_NAMES):
        count = int((train_labels == class_name).sum())
        if count > best_count:
            best_count = count
            best_class_index = index

    # Assign probability 1.0 to the majority class and 0.0 to the other two classes.
    probabilities = np.zeros((num_val_rows, len(CLASS_NAMES)), dtype=float)
    probabilities[:, best_class_index] = 1.0
    return probabilities


def predict_class_prior(train_labels, num_val_rows):
    """Return constant validation probabilities equal to the train class shares."""
    # Compute each class's fraction in train_labels using the fixed CLASS_NAMES order.
    total_train = len(train_labels)
    priors = np.zeros(len(CLASS_NAMES), dtype=float)
    for index, class_name in enumerate(CLASS_NAMES):
        priors[index] = float((train_labels == class_name).sum()) / total_train

    # Repeat the train class share vector for every validation row.
    probabilities = np.tile(priors, (num_val_rows, 1))
    return probabilities


def train_logistic_regression(train_features, train_labels, train_weights, val_features):
    """Fit StandardScaler + LogisticRegression with row weights and predict on validation."""
    print("Training logistic_regression...")
    # Bundle scaler and classifier in one Pipeline so saved predictions scale inputs automatically.
    model = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(max_iter=1000)),
        ]
    )
    model.fit(train_features, train_labels, classifier__sample_weight=train_weights)

    raw_probabilities = model.predict_proba(val_features)
    val_probabilities = align_probabilities(
        raw_probabilities, model.named_steps["classifier"].classes_
    )
    return model, val_probabilities


def train_hist_gradient_boosting(train_features, train_labels, train_weights, val_features):
    """Fit HistGradientBoostingClassifier with row weights and predict on validation."""
    print("Training hist_gradient_boosting...")
    model = HistGradientBoostingClassifier(random_state=SPLIT_SEED)
    model.fit(train_features, train_labels, sample_weight=train_weights)

    raw_probabilities = model.predict_proba(val_features)
    val_probabilities = align_probabilities(raw_probabilities, model.classes_)
    return model, val_probabilities


def evaluate_model(model_name, val_labels, val_probabilities, report_lines):
    """Compute and log all validation metrics for one model."""
    # Clip probabilities to [1e-15, 1] before log loss so exact zeros do not give infinity.
    clipped_probabilities = np.clip(val_probabilities, PROBABILITY_CLIP_MIN, 1.0)
    val_log_loss = log_loss(val_labels, clipped_probabilities, labels=CLASS_NAMES)

    # Turn predicted probabilities into class labels by picking the highest-probability class.
    predicted_indices = np.argmax(val_probabilities, axis=1)
    predicted_labels = []
    for index in predicted_indices:
        predicted_labels.append(CLASS_NAMES[int(index)])

    val_accuracy = accuracy_score(val_labels, predicted_labels)
    val_macro_f1 = f1_score(
        val_labels,
        predicted_labels,
        labels=CLASS_NAMES,
        average="macro",
        zero_division=0,
    )
    val_recalls = recall_score(
        val_labels,
        predicted_labels,
        labels=CLASS_NAMES,
        average=None,
        zero_division=0,
    )
    val_confusion = confusion_matrix(val_labels, predicted_labels, labels=CLASS_NAMES)

    # Print headline metrics and per-class recall for this model.
    log_line(report_lines, "")
    log_line(report_lines, f"--- Model: {model_name} ---")
    log_line(report_lines, f"Log loss : {val_log_loss:.6f}")
    log_line(report_lines, f"Accuracy : {val_accuracy:.6f}")
    log_line(report_lines, f"Macro F1 : {val_macro_f1:.6f}")

    log_line(report_lines, "Recall per class:")
    for index, class_name in enumerate(CLASS_NAMES):
        log_line(report_lines, f"  {class_name:<8}: {val_recalls[index]:.6f}")

    # Compare each class's mean predicted probability against its true share in validation.
    log_line(report_lines, "Mean predicted probability vs true validation share:")
    log_line(report_lines, f"  {'class':<8}  {'mean_pred_prob':>14}  {'true_val_share':>14}")
    for index, class_name in enumerate(CLASS_NAMES):
        mean_pred_prob = float(val_probabilities[:, index].mean())
        true_val_share = float((val_labels == class_name).mean())
        log_line(
            report_lines,
            f"  {class_name:<8}  {mean_pred_prob:>14.6f}  {true_val_share:>14.6f}",
        )

    # Print the confusion matrix with true classes as rows and predicted classes as columns.
    log_line(report_lines, "Confusion matrix (rows = true, cols = predicted):")
    log_line(
        report_lines,
        f"  {'true \\ pred':<12}  {CLASS_NAMES[0]:>10}  {CLASS_NAMES[1]:>10}  {CLASS_NAMES[2]:>10}",
    )
    for row_index, class_name in enumerate(CLASS_NAMES):
        row_counts = val_confusion[row_index]
        log_line(
            report_lines,
            f"  {class_name:<12}  {row_counts[0]:>10,d}  {row_counts[1]:>10,d}  {row_counts[2]:>10,d}",
        )

    return {
        "model": model_name,
        "log_loss": val_log_loss,
        "accuracy": val_accuracy,
        "macro_f1": val_macro_f1,
    }


def report_switch_coefficients(logistic_model, feature_names, report_lines):
    """Print the 10 largest positive and 10 largest negative switch coefficients."""
    classifier = logistic_model.named_steps["classifier"]
    classes_list = list(classifier.classes_)
    switch_row_index = classes_list.index("switch")
    switch_coefficients = classifier.coef_[switch_row_index]

    # Store (coefficient, feature_name) pairs so plain sorted() orders by coefficient value.
    coef_pairs = []
    for index, feature_name in enumerate(feature_names):
        coef_pairs.append((float(switch_coefficients[index]), feature_name))

    largest_positive = sorted(coef_pairs, reverse=True)[:10]
    largest_negative = sorted(coef_pairs)[:10]

    log_line(report_lines, "")
    log_line(report_lines, "=== Logistic Regression: Switch Class Coefficients (Standardized) ===")
    log_line(report_lines, "Top 10 positive (push toward switch):")
    for rank, (coef_value, feature_name) in enumerate(largest_positive, start=1):
        log_line(report_lines, f"  {rank:>2}. {feature_name:<25} {coef_value:+.6f}")

    log_line(report_lines, "Top 10 negative (push away from switch):")
    for rank, (coef_value, feature_name) in enumerate(largest_negative, start=1):
        log_line(report_lines, f"  {rank:>2}. {feature_name:<25} {coef_value:+.6f}")


def print_results_table(summary_rows, report_lines):
    """Print one compact validation summary table comparing all models."""
    log_line(report_lines, "")
    log_line(report_lines, "=== Validation Summary Table ===")
    log_line(report_lines, f"{'model':<25}  {'log_loss':>10}  {'accuracy':>10}  {'macro_f1':>10}")
    log_line(report_lines, "-" * 61)
    for row in summary_rows:
        log_line(
            report_lines,
            f"{row['model']:<25}  {row['log_loss']:>10.6f}  {row['accuracy']:>10.6f}  {row['macro_f1']:>10.6f}",
        )


def main():
    """Run data loading, battle-level splitting, training, validation, and saving."""
    start_time = time.time()
    report_lines = []

    # Step 1: load rows.csv.gz and keep only high-rated actor decisions.
    dataframe, total_rows = load_filtered_rows(ROWS_PATH)
    log_line(report_lines, "=== Step 1: Data Filter ===")
    log_line(report_lines, f"Total rows loaded            : {total_rows:,}")
    log_line(report_lines, f"Rows with actor_rating >= {MIN_ACTOR_RATING}: {len(dataframe):,}")

    # Step 2: split by battle_id (70% train / 15% validation / 15% test).
    train_df, val_df, test_df, overlap_count = split_by_battle_id(dataframe, SPLIT_SEED)
    log_line(report_lines, "")
    log_line(report_lines, "=== Step 2: Battle-Level Split (seed=42) ===")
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

    if overlap_count != 0:
        raise ValueError(f"Expected 0 overlapping battle IDs, found {overlap_count}")

    # Step 3: build model inputs strictly from FEATURE_NAMES in exact order.
    train_features = train_df[FEATURE_NAMES]
    train_labels = train_df["opp_class"]
    train_weights = train_df["row_weight"]

    val_features = val_df[FEATURE_NAMES]
    val_labels = val_df["opp_class"]

    log_line(report_lines, "")
    log_line(report_lines, "=== Step 3: Features and Labels ===")
    log_line(report_lines, f"Number of input columns: {len(FEATURE_NAMES)}")
    log_line(report_lines, f"Class order            : {', '.join(CLASS_NAMES)}")

    # Steps 4 and 5: train each model and evaluate it on the validation split.
    summary_rows = []

    majority_probs = predict_majority(train_labels, len(val_labels))
    summary_rows.append(
        evaluate_model("majority", val_labels, majority_probs, report_lines)
    )

    class_prior_probs = predict_class_prior(train_labels, len(val_labels))
    summary_rows.append(
        evaluate_model("class_prior", val_labels, class_prior_probs, report_lines)
    )

    logistic_model, logistic_probs = train_logistic_regression(
        train_features, train_labels, train_weights, val_features
    )
    summary_rows.append(
        evaluate_model("logistic_regression", val_labels, logistic_probs, report_lines)
    )

    hgb_model, hgb_probs = train_hist_gradient_boosting(
        train_features, train_labels, train_weights, val_features
    )
    summary_rows.append(
        evaluate_model("hist_gradient_boosting", val_labels, hgb_probs, report_lines)
    )

    # Step 6: inspect the standardized logistic regression coefficients for switch.
    report_switch_coefficients(logistic_model, FEATURE_NAMES, report_lines)

    # Step 7: print the summary table and write the full report to results_6a.txt.
    print_results_table(summary_rows, report_lines)
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    print(f"\nWrote validation report to {RESULTS_PATH}")

    # Step 8: save the two learned models to code/models/saved/ with joblib.
    SAVED_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    logistic_save_path = SAVED_MODELS_DIR / "logistic_regression.joblib"
    hgb_save_path = SAVED_MODELS_DIR / "hist_gradient_boosting.joblib"
    joblib.dump(logistic_model, logistic_save_path)
    joblib.dump(hgb_model, hgb_save_path)
    print(f"Saved logistic_regression to {logistic_save_path}")
    print(f"Saved hist_gradient_boosting to {hgb_save_path}")

    elapsed_seconds = time.time() - start_time
    print(f"Total run time: {elapsed_seconds:.1f} seconds")


if __name__ == "__main__":
    main()
