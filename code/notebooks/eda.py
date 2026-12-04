"""Run exploratory data analysis on the built turn-level training rows.

Reads data/processed/rows.csv.gz with pandas, prints summary statistics and
sanity checks, and saves four greyscale PNG charts into notebooks/figures/.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

# Point to code/data/processed/rows.csv.gz and code/notebooks/figures/.
CODE_DIR = Path(__file__).resolve().parent.parent
ROWS_PATH = CODE_DIR / "data" / "processed" / "rows.csv.gz"
FIGURES_DIR = Path(__file__).resolve().parent / "figures"

CLASS_NAMES = ["attack", "status", "switch"]
RATING_BAND_NAMES = [
    "<1200",
    "1200-1349",
    "1350-1499",
    "1500-1649",
    "1650-1799",
    "1800+",
    "missing",
]
HP_BUCKET_EDGES = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
HP_BUCKET_LABELS = ["0-0.2", "0.2-0.4", "0.4-0.6", "0.6-0.8", "0.8-1.0"]


def compute_class_summary(dataframe):
    """Count every opp_class value and its percentage share in dataframe."""
    total_count = len(dataframe)
    filled_classes = dataframe["opp_class"].fillna("<empty>")
    value_counts = filled_classes.value_counts()

    results = []
    for class_label, count in value_counts.items():
        if total_count > 0:
            percent = count / total_count * 100.0
        else:
            percent = 0.0
        results.append((class_label, int(count), percent))
    return results


def compute_rating_band_counts(dataframe):
    """Count how many rows fall into each actor_rating band."""
    rating = dataframe["actor_rating"]
    masks = {
        "<1200": rating < 1200,
        "1200-1349": (rating >= 1200) & (rating < 1350),
        "1350-1499": (rating >= 1350) & (rating < 1500),
        "1500-1649": (rating >= 1500) & (rating < 1650),
        "1650-1799": (rating >= 1650) & (rating < 1800),
        "1800+": rating >= 1800,
        "missing": rating.isna(),
    }

    band_counts = {}
    for band_name in RATING_BAND_NAMES:
        band_counts[band_name] = int(masks[band_name].sum())
    return band_counts


def print_text_summary(dataframe, band_counts):
    """Print dataset counts, class balance, rating bands, and feature max checks."""
    total_rows = len(dataframe)
    distinct_battles = dataframe["battle_id"].nunique()

    # Print overall row and battle totals first.
    print("=== EDA Summary ===")
    print(f"Total rows: {total_rows:,}")
    print(f"Distinct battles: {distinct_battles:,}")

    # Print class balance across all rows, then only for actor_rating >= 1500.
    print("\nClass balance (all rows):")
    for class_label, count, percent in compute_class_summary(dataframe):
        print(f"  {class_label}: {count:,} ({percent:.2f}%)")

    high_rating_rows = dataframe[dataframe["actor_rating"] >= 1500]
    print(f"\nClass balance (actor_rating >= 1500, n={len(high_rating_rows):,}):")
    for class_label, count, percent in compute_class_summary(high_rating_rows):
        print(f"  {class_label}: {count:,} ({percent:.2f}%)")

    # Print row counts per actor_rating band and verify their sum matches total rows.
    print("\nRows per actor_rating band:")
    band_sum = 0
    for band_name in RATING_BAND_NAMES:
        count = band_counts[band_name]
        band_sum += count
        print(f"  {band_name:<10}: {count:,}")
    print(f"  Sum of bands: {band_sum:,} (total rows: {total_rows:,})")

    # Check maximum values of key team and action-count features for sanity.
    print("\nSanity check (max values):")
    sanity_columns = ["my_alive", "opp_alive", "n_moves", "n_switches"]
    for column_name in sanity_columns:
        max_value = dataframe[column_name].max()
        print(f"  {column_name}: {max_value}")


def save_class_balance_chart(dataframe, output_path):
    """Save grouped greyscale bar chart comparing class shares for all vs >=1500."""
    high_rating_rows = dataframe[dataframe["actor_rating"] >= 1500]
    all_percentages = []
    high_percentages = []

    # Compute attack / status / switch percentages for both groups.
    for class_name in CLASS_NAMES:
        all_share = (dataframe["opp_class"] == class_name).mean() * 100.0
        high_share = (high_rating_rows["opp_class"] == class_name).mean() * 100.0
        all_percentages.append(all_share)
        high_percentages.append(high_share)

    positions = [0, 1, 2]
    bar_width = 0.35
    left_positions = []
    right_positions = []
    for position in positions:
        left_positions.append(position - bar_width / 2)
        right_positions.append(position + bar_width / 2)

    figure, axis = plt.subplots()
    axis.bar(
        left_positions,
        all_percentages,
        width=bar_width,
        color="0.25",
        edgecolor="black",
        label="All rows",
    )
    axis.bar(
        right_positions,
        high_percentages,
        width=bar_width,
        color="0.75",
        edgecolor="black",
        label="actor_rating >= 1500",
    )
    axis.set_xticks(positions)
    axis.set_xticklabels(CLASS_NAMES)
    axis.set_xlabel("Opponent choice class")
    axis.set_ylabel("Share of rows (%)")
    axis.set_title("Opponent Class Balance: All Rows vs Rating >= 1500")
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_path)
    plt.close(figure)


def save_rating_bands_chart(band_counts, output_path):
    """Save greyscale bar chart of row counts across actor_rating bands."""
    counts = []
    for band_name in RATING_BAND_NAMES:
        counts.append(band_counts[band_name])

    figure, axis = plt.subplots()
    axis.bar(RATING_BAND_NAMES, counts, color="0.5", edgecolor="black")
    axis.set_xlabel("Actor rating band")
    axis.set_ylabel("Number of rows")
    axis.set_title("Rows per Actor Rating Band")
    axis.tick_params(axis="x", rotation=30)
    figure.tight_layout()
    figure.savefig(output_path)
    plt.close(figure)


def save_switch_rate_by_hp_chart(dataframe, output_path):
    """Save greyscale bar chart of switch rate by opponent active HP bucket."""
    # opp_hp is the active HP fraction of the opponent (the player making opp_class).
    hp_column = "opp_hp"
    print(f"\nHP column used for switch_rate_by_hp: {hp_column}")

    hp_buckets = pd.cut(
        dataframe[hp_column],
        bins=HP_BUCKET_EDGES,
        labels=HP_BUCKET_LABELS,
        include_lowest=True,
    )
    is_switch = dataframe["opp_class"] == "switch"

    switch_rates = []
    for bucket_label in HP_BUCKET_LABELS:
        bucket_mask = hp_buckets == bucket_label
        if bucket_mask.sum() > 0:
            rate = is_switch[bucket_mask].mean() * 100.0
        else:
            rate = 0.0
        switch_rates.append(rate)

    figure, axis = plt.subplots()
    axis.bar(HP_BUCKET_LABELS, switch_rates, color="0.5", edgecolor="black")
    axis.set_xlabel(f"Opponent HP fraction ({hp_column})")
    axis.set_ylabel("Switch rate (%)")
    axis.set_title("Opponent Switch Rate by Active HP Fraction")
    figure.tight_layout()
    figure.savefig(output_path)
    plt.close(figure)


def save_battle_length_chart(dataframe, output_path):
    """Save greyscale histogram of max turn per battle clipped at 100 turns."""
    battle_lengths = dataframe.groupby("battle_id")["turn"].max()
    longer_than_100 = int((battle_lengths > 100).sum())
    print(f"Battles longer than 100 turns: {longer_than_100:,}")

    figure, axis = plt.subplots()
    axis.hist(
        battle_lengths,
        bins=25,
        range=(0, 100),
        color="0.6",
        edgecolor="black",
    )
    axis.set_xlim(0, 100)
    axis.set_xlabel("Battle length (max turn)")
    axis.set_ylabel("Number of battles")
    axis.set_title("Battle Length Distribution (Clipped at 100 Turns)")
    figure.tight_layout()
    figure.savefig(output_path)
    plt.close(figure)


def main():
    """Load rows.csv.gz, print EDA summary, and save all four figures."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    dataframe = pd.read_csv(ROWS_PATH)

    band_counts = compute_rating_band_counts(dataframe)
    print_text_summary(dataframe, band_counts)

    save_class_balance_chart(dataframe, FIGURES_DIR / "class_balance.png")
    save_rating_bands_chart(band_counts, FIGURES_DIR / "rating_bands.png")
    save_switch_rate_by_hp_chart(dataframe, FIGURES_DIR / "switch_rate_by_hp.png")
    save_battle_length_chart(dataframe, FIGURES_DIR / "battle_length.png")
    print(f"\nSaved 4 charts to {FIGURES_DIR}")


if __name__ == "__main__":
    main()
