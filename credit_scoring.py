import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score
import warnings
warnings.filterwarnings("ignore")

# ── 1. Load Data ─────────────────────────────────────────────────────────────
df = pd.read_csv("application_record.csv")

# ── 2. Preprocessing ──────────────────────────────────────────────────────────
# Fix DAYS_EMPLOYED anomaly (365243 = unemployed/pensioner)
df["DAYS_EMPLOYED"] = df["DAYS_EMPLOYED"].replace(365243, 0)

# Fill missing OCCUPATION_TYPE
df["OCCUPATION_TYPE"] = df["OCCUPATION_TYPE"].fillna("Unknown")

# Convert DAYS_BIRTH to age in years (stored as negative days)
df["AGE_YEARS"] = (-df["DAYS_BIRTH"]) / 365

# Convert DAYS_EMPLOYED to employment years
df["EMPLOYMENT_YEARS"] = (-df["DAYS_EMPLOYED"]) / 365

# Encode binary categoricals
df["CODE_GENDER"]      = (df["CODE_GENDER"] == "M").astype(int)
df["FLAG_OWN_CAR"]     = (df["FLAG_OWN_CAR"] == "Y").astype(int)
df["FLAG_OWN_REALTY"]  = (df["FLAG_OWN_REALTY"] == "Y").astype(int)

# Label encode multi-class categoricals
for col in ["NAME_INCOME_TYPE", "NAME_EDUCATION_TYPE", "NAME_FAMILY_STATUS",
            "NAME_HOUSING_TYPE", "OCCUPATION_TYPE"]:
    df[col] = LabelEncoder().fit_transform(df[col])

# ── 3. Feature Engineering ────────────────────────────────────────────────────
df["INCOME_PER_PERSON"]    = df["AMT_INCOME_TOTAL"] / df["CNT_FAM_MEMBERS"].replace(0, 1)
df["CHILDREN_RATIO"]       = df["CNT_CHILDREN"] / df["CNT_FAM_MEMBERS"].replace(0, 1)
df["EMPLOYMENT_AGE_RATIO"] = df["EMPLOYMENT_YEARS"] / df["AGE_YEARS"].replace(0, 1)

# ── 4. Synthetic Target (no credit_record.csv present) ───────────────────────
# Creditworthy = stable income, older, employed longer, owns property/car
score = (
    0.35 * (df["AMT_INCOME_TOTAL"] / df["AMT_INCOME_TOTAL"].max()) +
    0.20 * (df["AGE_YEARS"] / df["AGE_YEARS"].max()) +
    0.20 * (df["EMPLOYMENT_YEARS"].clip(lower=0) / df["EMPLOYMENT_YEARS"].clip(lower=0).max()) +
    0.15 * df["FLAG_OWN_REALTY"] +
    0.10 * df["FLAG_OWN_CAR"]
)
np.random.seed(42)
df["CREDITWORTHY"] = (score + np.random.normal(0, 0.04, len(df)) > 0.35).astype(int)

print(f"Dataset shape : {df.shape}")
print(f"Class balance : {df['CREDITWORTHY'].value_counts().to_dict()}")

# ── 5. Train / Test Split ─────────────────────────────────────────────────────
features = [
    "CODE_GENDER", "FLAG_OWN_CAR", "FLAG_OWN_REALTY", "CNT_CHILDREN",
    "AMT_INCOME_TOTAL", "NAME_INCOME_TYPE", "NAME_EDUCATION_TYPE",
    "NAME_FAMILY_STATUS", "NAME_HOUSING_TYPE", "FLAG_WORK_PHONE",
    "FLAG_PHONE", "FLAG_EMAIL", "OCCUPATION_TYPE", "CNT_FAM_MEMBERS",
    "AGE_YEARS", "EMPLOYMENT_YEARS",
    "INCOME_PER_PERSON", "CHILDREN_RATIO", "EMPLOYMENT_AGE_RATIO",
]

X = df[features]
y = df["CREDITWORTHY"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

# ── 6. Models & Evaluation ────────────────────────────────────────────────────
models = {
    "Logistic Regression": (LogisticRegression(max_iter=1000), True),
    "Decision Tree":       (DecisionTreeClassifier(max_depth=6, random_state=42), False),
    "Random Forest":       (RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=42), False),
}

for name, (model, use_scaled) in models.items():
    X_tr = X_train_sc if use_scaled else X_train
    X_te = X_test_sc  if use_scaled else X_test

    model.fit(X_tr, y_train)
    y_pred = model.predict(X_te)
    y_prob = model.predict_proba(X_te)[:, 1]

    print(f"\n{'='*47}")
    print(f"  {name}")
    print(f"{'='*47}")
    print(classification_report(y_test, y_pred, target_names=["Not Creditworthy", "Creditworthy"]))
    print(f"  ROC-AUC : {roc_auc_score(y_test, y_prob):.4f}")

# ── 7. Feature Importance (Random Forest) ────────────────────────────────────
rf_model = models["Random Forest"][0]
importance = pd.Series(rf_model.feature_importances_, index=features).sort_values(ascending=False)
print("\n-- Random Forest Feature Importances --")
print(importance.round(4).to_string())
