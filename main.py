import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA_URL = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/titanic.csv"
FEATURES = ["pclass", "sex", "age", "sibsp", "fare"]
TARGET = "survived"

df = pd.read_csv(DATA_URL)
print("Original dataset shape:", df.shape)
print("\\nMissing values before preprocessing:")
print(df[FEATURES + [TARGET]].isnull().sum())

df = df[FEATURES + [TARGET]].dropna(subset=[TARGET]).copy()
X = df[FEATURES]
y = df[TARGET].astype(int)

# Split before fitting preprocessing steps to avoid data leakage.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

numeric_features = ["pclass", "age", "sibsp", "fare"]
categorical_features = ["sex"]

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])
categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
])
preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_features),
    ("categorical", categorical_pipeline, categorical_features)
])

X_train_prepared = preprocessor.fit_transform(X_train)
X_test_prepared = preprocessor.transform(X_test)

feature_names = preprocessor.get_feature_names_out()
print("\\nTraining rows:", len(X_train), "Testing rows:", len(X_test))
print("Prepared train shape:", X_train_prepared.shape)
print("Prepared test shape:", X_test_prepared.shape)
print("Encoded/scaled feature names:", list(feature_names))

from pathlib import Path
out = Path("outputs")
out.mkdir(exist_ok=True)
pd.DataFrame(X_train_prepared, columns=feature_names).to_csv(out/"X_train_prepared.csv", index=False)
pd.DataFrame(X_test_prepared, columns=feature_names).to_csv(out/"X_test_prepared.csv", index=False)
y_train.to_csv(out/"y_train.csv", index=False)
y_test.to_csv(out/"y_test.csv", index=False)
print("Prepared files saved in outputs/.")
