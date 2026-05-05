import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

# ✅ Load dataset (MAKE SURE FILE IS IN SAME FOLDER)
df = pd.read_csv(r"C:\Users\248967\Downloads\student_academic_placement_performance_dataset (1).csv")

# ✅ Clean column names (removes spaces issues)
df.columns = df.columns.str.strip()

print("Columns in dataset:\n", df.columns)

# ✅ AUTO-DETECT TARGET COLUMN (no guessing)
target_col = None

for col in df.columns:
    if col.lower() in ["placed", "placement", "placement_status", "status"]:
        target_col = col
        break

# ❌ If not found → stop with clear error
if target_col is None:
    raise Exception("❌ Target column not found. Check printed columns above.")

print("✅ Target column detected:", target_col)

# ✅ Split features & target
X = df.drop(target_col, axis=1)
y = df[target_col]

# ✅ Convert categorical → numeric (IMPORTANT)
X = pd.get_dummies(X)

# ✅ Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# ✅ Pipeline
pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LogisticRegression())
])

# ✅ Train model
pipeline.fit(X_train, y_train)

# ✅ Save model
pickle.dump(pipeline, open("pipeline.pkl", "wb"))

print("🎉 Model trained and saved as pipeline.pkl")