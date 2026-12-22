import pandas as pd
from pathlib import Path
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score

# Load cleaned data
base_dir = Path(__file__).parent
df = pd.read_csv(base_dir / "data" / "clean_churn.csv")

# Separate inputs and target
X = df.drop(columns=["customerID", "Churn"])
y = df["Churn"].map({"No": 0, "Yes": 1})

# Identify numeric and categorical columns
numeric_cols = X.select_dtypes(include="number").columns.tolist()
category_cols = X.select_dtypes(exclude="number").columns.tolist()

# Prepare categorical data
preprocessor = ColumnTransformer(
    transformers=[
        ("category", OneHotEncoder(handle_unknown="ignore"), category_cols),
        ("numeric", "passthrough", numeric_cols)
    ]
)

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Build the model
model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        n_jobs=-1
    ))
])

# Train the model
model.fit(X_train, y_train)

# Evaluate predictions
predictions = model.predict(X_test)
probabilities = model.predict_proba(X_test)[:, 1]

print("Classification report:")
print(classification_report(y_test, predictions))
print("ROC AUC:", round(roc_auc_score(y_test, probabilities), 3))

# Save trained model
model_dir = base_dir / "models"
model_dir.mkdir(exist_ok=True)
joblib.dump(model, model_dir / "churn_model.pkl")

print("Model saved successfully!")