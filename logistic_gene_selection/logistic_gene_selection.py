"""
Logistic Regression gene-selection experiment
Taylor Baril

Compares the full gene set with the top 5, 10, and 20 genes.
Uses the existing patient-level shared_cv_splits.csv.

Required files in the same folder:
- logistic_gene_selection.py
- GSE78220_PatientFPKM.xlsx
- sample_info.csv
- shared_cv_splits.csv

Run:
    python logistic_gene_selection.py
"""

from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.dummy import DummyClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score, confusion_matrix
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif, VarianceThreshold

# ------------------------------------------------------------
# 1. FILES AND SETTINGS
# ------------------------------------------------------------

FOLDER = Path(__file__).resolve().parent

EXPRESSION_FILE = FOLDER / "GSE78220_PatientFPKM.xlsx"
SAMPLE_INFO_FILE = FOLDER / "sample_info.csv"
SPLITS_FILE = FOLDER / "shared_cv_splits.csv"

OUTPUT_FOLDER = FOLDER / "logistic_gene_selection_results"
OUTPUT_FOLDER.mkdir(exist_ok=True)

FEATURE_SETTINGS = ["All genes", 5, 10, 20]

RESPONDERS = ["Complete Response", "Partial Response"]
NON_RESPONDERS = ["Progressive Disease"]


# ------------------------------------------------------------
# 2. LOAD AND PREPARE DATA
# ------------------------------------------------------------

print("Loading data...")

expression = pd.read_excel(EXPRESSION_FILE).set_index("Gene")
info = pd.read_csv(SAMPLE_INFO_FILE)

# Keep pretreatment samples with known response labels.
info = info[
    info["biopsy_time"].astype(str).str.lower().str.contains("pre")
].copy()

info = info[
    info["response_original"].isin(RESPONDERS + NON_RESPONDERS)
].copy()

# Pt27A and Pt27B have the same patient_id: Pt27.
info["patient_id"] = info["patient_id"].astype(str)
info["sample_title"] = info["sample_title"].astype(str)

# Responder = 1; non-responder = 0.
info["response"] = info["response_original"].isin(RESPONDERS).astype(int)

# Confirm that all selected expression columns exist.
missing = set(info["expression_column"]) - set(expression.columns)
if missing:
    raise ValueError(f"Missing expression columns: {missing}")

# Transpose so rows are samples and columns are genes.
X = np.log2(expression[info["expression_column"]].T.astype(float) + 1)
X.index = info["sample_title"].tolist()
X.columns = expression.index.astype(str)

# Align labels and patient IDs with the expression rows.
info = info.set_index("sample_title").loc[X.index]
y = info["response"].astype(int)
patient_id = info["patient_id"].astype(str)

print("Pretreatment samples:", len(X))
print("Unique patients:", patient_id.nunique())
print("Number of genes:", X.shape[1])
print("Pt16 excluded:", "Pt16" not in X.index)
print("Pt27A and Pt27B present:",
      {"Pt27A", "Pt27B"}.issubset(set(X.index)))

if len(X) != 27 or patient_id.nunique() != 26:
    raise ValueError("Expected 27 samples representing 26 patients.")

if "Pt16" in X.index:
    raise ValueError("Pt16 must not be included.")

if not {"Pt27A", "Pt27B"}.issubset(set(X.index)):
    raise ValueError("Pt27A and Pt27B must both be present.")

if patient_id.loc["Pt27A"] != patient_id.loc["Pt27B"]:
    raise ValueError("Pt27A and Pt27B do not share the same patient ID.")


# ------------------------------------------------------------
# 3. LOAD THE EXISTING SHARED SPLITS
# ------------------------------------------------------------

print("\nLoading shared cross-validation splits...")

splits = pd.read_csv(SPLITS_FILE)

# Your root-level CSV uses: repeat, fold, patient, set.
required = {"repeat", "fold", "patient", "set"}
if not required.issubset(splits.columns):
    raise ValueError(
        f"Expected columns {required}; found {set(splits.columns)}"
    )

splits["patient"] = splits["patient"].astype(str)
splits["set"] = splits["set"].astype(str)

# The split file contains patient IDs. Expand each assignment to
# every sample belonging to that patient (Pt27 -> Pt27A and Pt27B).
expected_patients = set(patient_id.unique())
split_patients = set(splits["patient"].unique())

if split_patients != expected_patients:
    raise ValueError(
        "Patient IDs in shared_cv_splits.csv do not match sample_info.csv.\n"
        f"Missing: {expected_patients - split_patients}\n"
        f"Unexpected: {split_patients - expected_patients}"
    )

cv_splits = []

for (repeat, fold), fold_rows in splits.groupby(["repeat", "fold"]):
    train_patients = set(
        fold_rows.loc[fold_rows["set"] == "train", "patient"]
    )
    test_patients = set(
        fold_rows.loc[fold_rows["set"] == "test", "patient"]
    )

    if train_patients & test_patients:
        raise ValueError(f"Patient appears in train and test: repeat {repeat}, fold {fold}")

    if train_patients | test_patients != expected_patients:
        raise ValueError(f"Patients missing from repeat {repeat}, fold {fold}")

    # Convert patient assignments into sample assignments.
    train_samples = X.index[patient_id.isin(train_patients)]
    test_samples = X.index[patient_id.isin(test_patients)]

    # Confirm no patient group crosses between train and test.
    train_groups = set(patient_id.loc[train_samples])
    test_groups = set(patient_id.loc[test_samples])

    if train_groups & test_groups:
        raise ValueError(f"Patient leakage in repeat {repeat}, fold {fold}")

    train_indices = X.index.get_indexer(train_samples)
    test_indices = X.index.get_indexer(test_samples)

    cv_splits.append((int(repeat), int(fold), train_indices, test_indices))

repeats = sorted(splits["repeat"].unique())
folds = sorted(splits["fold"].unique())

if len(repeats) != 10 or len(folds) != 5 or len(cv_splits) != 50:
    raise ValueError(
        f"Expected 10 repeats and 5 folds (50 splits); "
        f"found {len(repeats)} repeats, {len(folds)} folds, "
        f"and {len(cv_splits)} splits."
    )

print("Shared splits loaded:", len(cv_splits))
print("Pt27A and Pt27B stay together.")
print("No patient overlap between training and testing.")


# ------------------------------------------------------------
# 4. LOGISTIC REGRESSION PIPELINE
# ------------------------------------------------------------

def create_model(feature_setting):
    steps = [
        ("imputer", SimpleImputer(strategy="median"))
    ]

    # Select genes inside the pipeline, using training data only.
    if feature_setting != "All genes":
        steps.append(
    ("remove_constant_genes", VarianceThreshold(threshold=0)))

        steps.append(
    ("select_genes", SelectKBest(
        score_func=f_classif,
        k=feature_setting))
)

    steps.extend([
        ("scaler", StandardScaler()),
        ("logistic_regression", LogisticRegression(
             l1_ratio=0,
            C=0.1,
            class_weight="balanced",
            max_iter=5000
        ))
    ])

    return Pipeline(steps)


# ------------------------------------------------------------
# 5. RUN THE EXPERIMENT
# ------------------------------------------------------------

fold_results = []
selected_gene_records = []

print("\nRunning Logistic Regression...")

for repeat, fold, train_idx, test_idx in cv_splits:

    X_train = X.iloc[train_idx]
    X_test = X.iloc[test_idx]
    y_train = y.iloc[train_idx]
    y_test = y.iloc[test_idx]

    for setting in FEATURE_SETTINGS:

        model = create_model(setting)
        model.fit(X_train, y_train)

        predictions = model.predict(X_test)
        probabilities = model.predict_proba(X_test)[:, 1]

        tn, fp, fn, tp = confusion_matrix(
            y_test, predictions, labels=[0, 1]
        ).ravel()

        fold_results.append({
            "Model": "Logistic Regression",
            "Feature setting": str(setting),
            "Repeat": repeat,
            "Fold": fold,
            "Balanced Accuracy": balanced_accuracy_score(y_test, predictions),
            "ROC-AUC": roc_auc_score(y_test, probabilities),
            "Sensitivity": tp / (tp + fn) if tp + fn else np.nan,
            "Specificity": tn / (tn + fp) if tn + fp else np.nan,
            "TN": tn,
            "FP": fp,
            "FN": fn,
            "TP": tp
        })

        # Save selected gene names for each feature-selection run.
        if setting != "All genes":
            variance_selector = model.named_steps["remove_constant_genes"]
            remaining_genes = X.columns[variance_selector.get_support()]

# Get the genes selected by ANOVA
            selector = model.named_steps["select_genes"]
            genes = remaining_genes[selector.get_support()]

            for gene in genes:
                selected_gene_records.append({
                    "Feature setting": str(setting),
                    "Repeat": repeat,
                    "Fold": fold,
                    "Gene": gene
                })

    # Majority-class benchmark, evaluated once per split.
    benchmark = DummyClassifier(strategy="most_frequent")
    benchmark.fit(X_train, y_train)

    benchmark_predictions = benchmark.predict(X_test)
    benchmark_probabilities = benchmark.predict_proba(X_test)[:, 1]

    tn, fp, fn, tp = confusion_matrix(
        y_test, benchmark_predictions, labels=[0, 1]
    ).ravel()

    fold_results.append({
        "Model": "Majority Benchmark",
        "Feature setting": "Benchmark",
        "Repeat": repeat,
        "Fold": fold,
        "Balanced Accuracy": balanced_accuracy_score(
            y_test, benchmark_predictions
        ),
        "ROC-AUC": roc_auc_score(y_test, benchmark_probabilities),
        "Sensitivity": tp / (tp + fn) if tp + fn else np.nan,
        "Specificity": tn / (tn + fp) if tn + fp else np.nan,
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp
    })


# ------------------------------------------------------------
# 6. SAVE RESULTS
# ------------------------------------------------------------

results = pd.DataFrame(fold_results)
selected_genes = pd.DataFrame(selected_gene_records)

results.to_csv(
    OUTPUT_FOLDER / "lr_fold_results.csv", index=False
)
selected_genes.to_csv(
    OUTPUT_FOLDER / "lr_selected_genes_by_fold.csv", index=False
)

# Average the 5 folds within each repeat first.
metrics = [
    "Balanced Accuracy",
    "ROC-AUC",
    "Sensitivity",
    "Specificity"
]

repeat_results = (
    results.groupby(["Model", "Feature setting", "Repeat"])[metrics]
    .mean()
    .reset_index()
)

repeat_results.to_csv(
    OUTPUT_FOLDER / "lr_repeat_averages.csv", index=False
)

# Then calculate the mean and standard deviation across 10 repeats.
summary = (
    repeat_results.groupby(["Model", "Feature setting"])[metrics]
    .agg(["mean", "std"])
    .round(4)
)

summary.to_csv(
    OUTPUT_FOLDER / "lr_summary.csv"
)

# Sum confusion-matrix counts across all folds and repetitions.
confusion_totals = (
    results.groupby(["Model", "Feature setting"])[["TN", "FP", "FN", "TP"]]
    .sum()
)

confusion_totals["Total predictions"] = confusion_totals[
    ["TN", "FP", "FN", "TP"]
].sum(axis=1)

confusion_totals.to_csv(
    OUTPUT_FOLDER / "lr_confusion_matrices.csv"
)


# ------------------------------------------------------------
# 7. TOP-10 GENE SELECTION FREQUENCY
# ------------------------------------------------------------

top10 = selected_genes[selected_genes["Feature setting"] == "10"]

gene_frequency = (
    top10.groupby("Gene")
    .size()
    .reset_index(name="Selection count")
)

gene_frequency["Selection percentage"] = (
    gene_frequency["Selection count"] / len(cv_splits) * 100
)

gene_frequency = gene_frequency.sort_values(
    ["Selection count", "Gene"],
    ascending=[False, True]
)

gene_frequency.to_csv(
    OUTPUT_FOLDER / "lr_top10_gene_frequency.csv", index=False
)


# ------------------------------------------------------------
# 8. PRINT RESULTS
# ------------------------------------------------------------

print("\nPERFORMANCE SUMMARY")
print(summary)

print("\nPOOLED CONFUSION MATRIX TOTALS")
print(confusion_totals)

print("\nTOP 10 MOST FREQUENTLY SELECTED GENES")
print(gene_frequency.head(10).to_string(index=False))

print("\nCHECKS")
print("Pretreatment samples:", len(X))
print("Unique patients:", patient_id.nunique())
print("Repeats:", len(repeats))
print("Folds:", len(folds))
print("CV splits:", len(cv_splits))
print("Predictions per LR feature setting:", len(X) * len(repeats))
print("Top-10 selection runs:", len(cv_splits))

print("\nFinished. CSV files saved in:")
print(OUTPUT_FOLDER.resolve())
