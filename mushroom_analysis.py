import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# load the mushroom dataset
# source: https://archive.ics.uci.edu/ml/datasets/Mushroom
# the .data file should be in the same directory as this script

# all 23 column names from the data dictionary (agaricus-lepiota.names)
column_names = [
    "class", "cap-shape", "cap-surface", "cap-color", "bruises", "odor",
    "gill-attachment", "gill-spacing", "gill-size", "gill-color",
    "stalk-shape", "stalk-root", "stalk-surface-above-ring",
    "stalk-surface-below-ring", "stalk-color-above-ring",
    "stalk-color-below-ring", "veil-type", "veil-color", "ring-number",
    "ring-type", "spore-print-color", "population", "habitat"
]

df_full = pd.read_csv("agaricus-lepiota.data", header=None, names=column_names)

# subset: class (target), odor, and cap-shape
df = df_full[["class", "odor", "cap-shape"]].copy()

# give meaningful column names
df.columns = ["poisonous", "odor", "cap_shape"]

print("First few rows before encoding:")
print(df.head(10))
print(f"\nDataFrame shape: {df.shape}")

# --- encode categorical values to numeric ---

# target variable: e=edible=0, p=poisonous=1
class_map = {"e": 0, "p": 1}
df["poisonous"] = df["poisonous"].map(class_map)

# odor codes from data dictionary
odor_map = {
    "a": 0,  # almond
    "l": 1,  # anise
    "c": 2,  # creosote
    "y": 3,  # fishy
    "f": 4,  # foul
    "m": 5,  # musty
    "n": 6,  # none
    "p": 7,  # pungent
    "s": 8   # spicy
}
df["odor"] = df["odor"].map(odor_map)

# cap-shape codes from data dictionary
cap_shape_map = {
    "b": 0,  # bell
    "c": 1,  # conical
    "x": 2,  # convex
    "f": 3,  # flat
    "k": 4,  # knobbed
    "s": 5   # sunken
}
df["cap_shape"] = df["cap_shape"].map(cap_shape_map)

print("\nAfter numeric encoding:")
print(df.head(10))
print(f"\nData types:\n{df.dtypes}")
print(f"\nDescriptive stats:\n{df.describe()}")

# --- exploratory data analysis ---

# distributions
fig, axes = plt.subplots(1, 3, figsize=(15, 4))

df["poisonous"].value_counts().sort_index().plot(kind="bar", ax=axes[0], color=["green", "red"])
axes[0].set_title("Distribution of Class")
axes[0].set_xlabel("0 = Edible, 1 = Poisonous")
axes[0].set_ylabel("Count")

df["odor"].value_counts().sort_index().plot(kind="bar", ax=axes[1], color="steelblue")
axes[1].set_title("Distribution of Odor")
axes[1].set_xlabel("Odor Code")
axes[1].set_ylabel("Count")

df["cap_shape"].value_counts().sort_index().plot(kind="bar", ax=axes[2], color="orange")
axes[2].set_title("Distribution of Cap Shape")
axes[2].set_xlabel("Cap Shape Code")
axes[2].set_ylabel("Count")

plt.tight_layout()
plt.savefig("distributions.png", dpi=100)
plt.show()

# scatterplots with jitter so overlapping categorical points are visible
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

np.random.seed(42)
jitter_x = np.random.normal(0, 0.1, size=len(df))
jitter_y = np.random.normal(0, 0.05, size=len(df))

colors = df["poisonous"].map({0: "green", 1: "red"})

axes[0].scatter(df["odor"] + jitter_x, df["poisonous"] + jitter_y,
                c=colors, alpha=0.3, s=10)
axes[0].set_title("Poisonous vs Odor")
axes[0].set_xlabel("Odor (numeric code)")
axes[0].set_ylabel("0 = Edible, 1 = Poisonous")
axes[0].set_yticks([0, 1])

axes[1].scatter(df["cap_shape"] + jitter_x, df["poisonous"] + jitter_y,
                c=colors, alpha=0.3, s=10)
axes[1].set_title("Poisonous vs Cap Shape")
axes[1].set_xlabel("Cap Shape (numeric code)")
axes[1].set_ylabel("0 = Edible, 1 = Poisonous")
axes[1].set_yticks([0, 1])

plt.tight_layout()
plt.savefig("scatterplots.png", dpi=100)
plt.show()

# cross-tabulations
print("\n--- Cross-tab: Class vs Odor ---")
print(pd.crosstab(df_full["class"], df_full["odor"], margins=True))

print("\n--- Cross-tab: Class vs Cap Shape ---")
print(pd.crosstab(df_full["class"], df_full["cap-shape"], margins=True))
