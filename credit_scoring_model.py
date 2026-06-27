import os
import warnings
import joblib
import numpy  as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")          # non-interactive backend (safe for all environments)
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection  import train_test_split
from sklearn.preprocessing    import StandardScaler
from sklearn.linear_model     import LogisticRegression
from sklearn.tree             import DecisionTreeClassifier
from sklearn.ensemble         import RandomForestClassifier
from sklearn.metrics          import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix, roc_curve,
    classification_report,
)

warnings.filterwarnings("ignore")

PLOTS_DIR = "plots"
os.makedirs(PLOTS_DIR, exist_ok=True)


def load_data(filepath: str = "credit_data.csv") -> pd.DataFrame:
    """Load the credit dataset from a CSV file."""
    if not os.path.exists(filepath):
        raise FileNotFoundError(
            f"'{filepath}' not found.\n"
            "Please run  generate_dataset.py  first to create the dataset."
        )
    df = pd.read_csv(filepath)
    print("=" * 65)
    print("  STEP 1 ─ DATA LOADING")
    print("=" * 65)
    print(f"  File loaded : {filepath}")
    print(f"  Shape       : {df.shape[0]} rows × {df.shape[1]} columns")
    print(f"  Columns     : {list(df.columns)}")
    return df



def preprocess_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Perform data quality checks and preprocessing:
      • Identify & impute missing values
      • Encode any categorical columns
      • Display summary statistics
    """
    print("\n" + "=" * 65)
    print("  STEP 2 ─ DATA PREPROCESSING")
    print("=" * 65)

    missing = df.isnull().sum()
    print(f"\n  Missing values per column:\n{missing.to_string()}")

    if missing.any():
        print("\n  ⚠  Missing values detected — imputing medians for numeric cols …")
        for col in df.select_dtypes(include=[np.number]).columns:
            df[col].fillna(df[col].median(), inplace=True)
        print("  ✅  Imputation complete.")
    else:
        print("\n  ✅  No missing values found.")

    cat_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
    if cat_cols:
        print(f"\n  Categorical columns found: {cat_cols}")
        df = pd.get_dummies(df, columns=cat_cols, drop_first=True)
        print("  ✅  One-hot encoding applied.")
    else:
        print("\n  ✅  No categorical columns to encode.")

    print("\n  Dataset Statistics:")
    print(df.describe().round(2).to_string())

    return df



def perform_eda(df: pd.DataFrame) -> None:
    """
    Generate EDA outputs:
      • Dataset shape & class distribution (console)
      • Histograms for each feature
      • Correlation heatmap
      • Feature distribution box-plots split by Credit_Status
    """
    print("\n" + "=" * 65)
    print("  STEP 3 ─ EXPLORATORY DATA ANALYSIS")
    print("=" * 65)

    # Shape & class distribution
    print(f"\n  Dataset shape : {df.shape}")
    dist = df["Credit_Status"].value_counts()
    print(f"\n  Class distribution:\n"
          f"    Not Creditworthy (0) : {dist.get(0, 0)}\n"
          f"    Creditworthy     (1) : {dist.get(1, 0)}")

    feature_cols = [c for c in df.columns if c != "Credit_Status"]
    n_cols = 3
    n_rows = -(-len(feature_cols) // n_cols)  # ceiling division

    fig, axes = plt.subplots(n_rows, n_cols,
                             figsize=(15, 4 * n_rows))
    axes = axes.flatten()

    for idx, col in enumerate(feature_cols):
        axes[idx].hist(df[col], bins=25, color="#4C6EF5", edgecolor="white",
                       alpha=0.85)
        axes[idx].set_title(col, fontsize=11, fontweight="bold")
        axes[idx].set_xlabel(col)
        axes[idx].set_ylabel("Frequency")
        axes[idx].grid(axis="y", alpha=0.3)

    for j in range(len(feature_cols), len(axes)):
        axes[j].set_visible(False)

    fig.suptitle("Feature Histograms", fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "01_histograms.png")
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"\n  📊  Histograms saved  → {path}")

    fig, ax = plt.subplots(figsize=(10, 7))
    corr = df.select_dtypes(include=[np.number]).corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(
        corr, mask=mask, annot=True, fmt=".2f",
        cmap="coolwarm", center=0, linewidths=0.5,
        annot_kws={"size": 9}, ax=ax,
    )
    ax.set_title("Correlation Heatmap", fontsize=13, fontweight="bold")
    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "02_correlation_heatmap.png")
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"  📊  Correlation heatmap saved → {path}")

    
    df_plot = df.copy()
    df_plot["Credit_Status"] = df_plot["Credit_Status"].map(
        {0: "Not Creditworthy", 1: "Creditworthy"}
    )

    fig, axes = plt.subplots(n_rows, n_cols,
                             figsize=(15, 4 * n_rows))
    axes = axes.flatten()

    for idx, col in enumerate(feature_cols):
        sns.boxplot(
            data=df_plot, x="Credit_Status", y=col,
            hue="Credit_Status",
            palette={"Not Creditworthy": "#FF6B6B", "Creditworthy": "#51CF66"},
            legend=False,
            ax=axes[idx], linewidth=0.8,
        )
        axes[idx].set_title(f"{col} by Credit Status",
                            fontsize=11, fontweight="bold")
        axes[idx].set_xlabel("Credit Status")
        axes[idx].grid(axis="y", alpha=0.3)

    for j in range(len(feature_cols), len(axes)):
        axes[j].set_visible(False)

    fig.suptitle("Feature Distributions by Credit Status",
                 fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "03_feature_distributions.png")
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"  📊  Feature distributions saved → {path}")



def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create two derived ratio features:
      • Debt_Income_Ratio  = Debt  / Income
      • Loan_Income_Ratio  = LoanAmount / Income
    """
    print("\n" + "=" * 65)
    print("  STEP 4 ─ FEATURE ENGINEERING")
    print("=" * 65)

    df = df.copy()
    df["Debt_Income_Ratio"] = df["Debt"] / df["Income"]
    df["Loan_Income_Ratio"] = df["LoanAmount"] / df["Income"]

    print("  ✅  Debt_Income_Ratio  created  (Debt / Income)")
    print("  ✅  Loan_Income_Ratio  created  (LoanAmount / Income)")
    print(f"\n  Updated shape : {df.shape}")

    return df



def build_models():
    """
    Return a dictionary of untrained sklearn classifiers.
    All classifiers share the same random_state for reproducibility.
    """
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, random_state=42
        ),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=6, random_state=42
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_depth=8,
            random_state=42, n_jobs=-1,
        ),
    }



def evaluate_model(
    name: str,
    model,
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> dict:
    """
    Calculate and print:
      Accuracy | Precision | Recall | F1 | ROC-AUC
    Returns a result dictionary for later comparison.
    """
    y_pred  = model.predict(X_test)
    y_proba = (
        model.predict_proba(X_test)[:, 1]
        if hasattr(model, "predict_proba")
        else model.decision_function(X_test)
    )

    metrics = {
        "Model"    : name,
        "Accuracy" : accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred, zero_division=0),
        "Recall"   : recall_score(y_test, y_pred, zero_division=0),
        "F1 Score" : f1_score(y_test, y_pred, zero_division=0),
        "ROC-AUC"  : roc_auc_score(y_test, y_proba),
    }

    print(f"\n  ── {name} ──")
    for k, v in metrics.items():
        if k != "Model":
            print(f"    {k:<12}: {v:.4f}")
    print(f"\n  Classification Report:\n"
          f"{classification_report(y_test, y_pred, target_names=['Not Creditworthy','Creditworthy'])}")

    return metrics



def plot_confusion_matrix(
    name: str, model,
    X_test: np.ndarray, y_test: np.ndarray,
) -> None:
    """Save a styled confusion matrix plot for a given model."""
    y_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)

    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=["Not Creditworthy", "Creditworthy"],
        yticklabels=["Not Creditworthy", "Creditworthy"],
        linewidths=1, ax=ax,
    )
    ax.set_title(f"Confusion Matrix — {name}", fontsize=12, fontweight="bold")
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    plt.tight_layout()

    safe_name = name.lower().replace(" ", "_")
    path = os.path.join(PLOTS_DIR, f"04_cm_{safe_name}.png")
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"  📊  Confusion matrix ({name}) → {path}")


def plot_roc_curves(
    models: dict, X_test: np.ndarray, y_test: np.ndarray,
) -> None:
    """Overlay ROC curves for all models on a single figure."""
    colors = ["#4C6EF5", "#F76707", "#2F9E44"]

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Random Classifier")

    for (name, model), color in zip(models.items(), colors):
        proba = (
            model.predict_proba(X_test)[:, 1]
            if hasattr(model, "predict_proba")
            else model.decision_function(X_test)
        )
        fpr, tpr, _ = roc_curve(y_test, proba)
        auc_val      = roc_auc_score(y_test, proba)
        ax.plot(fpr, tpr, color=color, lw=2,
                label=f"{name}  (AUC = {auc_val:.3f})")

    ax.set_title("ROC Curves — All Models", fontsize=13, fontweight="bold")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend(loc="lower right", fontsize=10)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "05_roc_curves.png")
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"  📊  ROC curves saved  → {path}")


def plot_feature_importance(
    rf_model: RandomForestClassifier, feature_names: list,
) -> None:
    """Save a horizontal bar chart of Random Forest feature importances."""
    importances = pd.Series(
        rf_model.feature_importances_, index=feature_names
    ).sort_values(ascending=True)

    fig, ax = plt.subplots(figsize=(8, 6))
    colors = plt.cm.RdYlGn(np.linspace(0.2, 0.85, len(importances)))
    importances.plot(kind="barh", color=colors, edgecolor="white", ax=ax)
    ax.set_title("Feature Importance — Random Forest",
                 fontsize=13, fontweight="bold")
    ax.set_xlabel("Importance Score")
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "06_feature_importance.png")
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"  📊  Feature importance saved → {path}")


def plot_model_comparison(results: list) -> None:
    """Bar chart comparing all models across every metric."""
    results_df = pd.DataFrame(results).set_index("Model")
    metrics = ["Accuracy", "Precision", "Recall", "F1 Score", "ROC-AUC"]

    fig, ax = plt.subplots(figsize=(11, 6))
    x = np.arange(len(results_df))
    width = 0.15
    colors = ["#4C6EF5", "#F76707", "#2F9E44", "#E03131", "#AE3EC9"]

    for i, metric in enumerate(metrics):
        bars = ax.bar(
            x + i * width, results_df[metric],
            width, label=metric, color=colors[i], alpha=0.85,
        )
        for bar in bars:
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.005,
                f"{bar.get_height():.2f}",
                ha="center", va="bottom", fontsize=7.5,
            )

    ax.set_xticks(x + width * 2)
    ax.set_xticklabels(results_df.index, fontsize=11)
    ax.set_ylim(0, 1.12)
    ax.set_title("Model Comparison — All Metrics",
                 fontsize=13, fontweight="bold")
    ax.set_ylabel("Score")
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "07_model_comparison.png")
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"  📊  Model comparison chart saved → {path}")



def select_best_model(results: list, trained_models: dict) -> tuple:
    """
    Select the best model based on a combined score:
        combined = 0.5 * ROC-AUC + 0.5 * F1 Score

    Returns (best_model_name, best_model_object).
    """
    print("\n" + "=" * 65)
    print("  STEP 8 ─ MODEL SELECTION")
    print("=" * 65)

    results_df = pd.DataFrame(results)
    results_df["Combined"] = (
        0.5 * results_df["ROC-AUC"] + 0.5 * results_df["F1 Score"]
    )

    print("\n  Ranking by Combined Score (0.5×ROC-AUC + 0.5×F1):")
    ranked = results_df.sort_values("Combined", ascending=False)
    print(ranked[["Model", "ROC-AUC", "F1 Score", "Combined"]].to_string(index=False))

    best_name = ranked.iloc[0]["Model"]
    print(f"\n  🏆  Best model : {best_name}")

    return best_name, trained_models[best_name]


def save_model(model, scaler: StandardScaler) -> None:
    """Persist the best model and the fitted scaler to disk."""
    print("\n" + "=" * 65)
    print("  STEP 9 ─ MODEL SAVING")
    print("=" * 65)

    model_path  = "credit_scoring_model.pkl"
    scaler_path = "scaler.pkl"

    joblib.dump(model,  model_path)
    joblib.dump(scaler, scaler_path)

    print(f"  ✅  Best model saved → {model_path}")
    print(f"  ✅  Scaler saved     → {scaler_path}")



def predict_creditworthiness(
    Age: float,
    Income: float,
    Debt: float,
    LoanAmount: float,
    EmploymentYears: float,
    model_path:  str = "credit_scoring_model.pkl",
    scaler_path: str = "scaler.pkl",
) -> str:
    """
    Predict whether a customer is creditworthy.

    Parameters
    ----------
    Age             : Customer age (21–65)
    Income          : Annual income in USD (20,000–150,000)
    Debt            : Total existing debt in USD (1,000–80,000)
    LoanAmount      : Requested loan amount in USD (5,000–100,000)
    EmploymentYears : Years of continuous employment (0–30)
    model_path      : Path to the saved model .pkl file
    scaler_path     : Path to the saved scaler .pkl file

    Returns
    -------
    "Creditworthy" or "Not Creditworthy"
    """    

    model  = joblib.load(model_path)
    scaler = joblib.load(scaler_path)

    
    debt_income_ratio = Debt / Income
    loan_income_ratio = LoanAmount / Income

    
    features = np.array([[
        Age, Income, Debt, LoanAmount, EmploymentYears,
        debt_income_ratio, loan_income_ratio,
    ]])

    
    features_scaled = scaler.transform(features)
    prediction      = model.predict(features_scaled)[0]

    return "Creditworthy" if prediction == 1 else "Not Creditworthy"



def main() -> None:
    """Execute the full credit scoring ML pipeline."""

    
    df = load_data("credit_data.csv")

    
    df = preprocess_data(df)
    perform_eda(df)

    
    df = engineer_features(df)

    
    print("\n" + "=" * 65)
    print("  STEP 5 ─ MODEL BUILDING (Train / Test Split & Scaling)")
    print("=" * 65)

    feature_cols = [c for c in df.columns if c != "Credit_Status"]
    X = df[feature_cols].values
    y = df["Credit_Status"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    print(f"\n  Train samples : {X_train.shape[0]}")
    print(f"  Test  samples : {X_test.shape[0]}")

    scaler  = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test  = scaler.transform(X_test)
    print("  ✅  StandardScaler fitted and applied.")

    
    model_definitions = build_models()
    trained_models    = {}

    for name, clf in model_definitions.items():
        clf.fit(X_train, y_train)
        trained_models[name] = clf
        print(f"  ✅  {name} trained.")
        
        
    print("\n" + "=" * 65)
    print("  STEP 6 ─ MODEL EVALUATION")
    print("=" * 65)

    results = []
    for name, model in trained_models.items():
        metrics = evaluate_model(name, model, X_test, y_test)
        results.append(metrics)

    
    print("\n" + "=" * 65)
    print("  STEP 7 ─ VISUALIZATION")
    print("=" * 65)

    for name, model in trained_models.items():
        plot_confusion_matrix(name, model, X_test, y_test)

    plot_roc_curves(trained_models, X_test, y_test)
    plot_feature_importance(
        trained_models["Random Forest"], feature_cols
    )
    plot_model_comparison(results)

    
    best_name, best_model = select_best_model(results, trained_models)

    
    save_model(best_model, scaler)

    
    print("\n" + "=" * 65)
    print("  STEP 10 ─ PREDICTION MODULE DEMO")
    print("=" * 65)

    # Example customer A — likely creditworthy
    result_a = predict_creditworthiness(
        Age=35, Income=80_000, Debt=10_000,
        LoanAmount=25_000, EmploymentYears=8,
    )
    print(f"\n  Customer A  →  {result_a}")
    print("    (Age=35, Income=$80k, Debt=$10k, Loan=$25k, Emp=8 yrs)")

    # Example customer B — likely not creditworthy
    result_b = predict_creditworthiness(
        Age=28, Income=22_000, Debt=55_000,
        LoanAmount=90_000, EmploymentYears=1,
    )
    print(f"\n  Customer B  →  {result_b}")
    print("    (Age=28, Income=$22k, Debt=$55k, Loan=$90k, Emp=1 yr)")

    print("\n" + "=" * 65)
    print("  ✅  Pipeline complete!  All outputs saved.")
    print(f"  📁  Plots directory : {os.path.abspath(PLOTS_DIR)}")
    print("=" * 65)


if __name__ == "__main__":
    main()
