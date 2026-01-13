import pandas as pd
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix

# -----------------------------
# Manual ARFF loader (avoids SciPy ARFF bug)
# -----------------------------
def load_arff_as_dataframe(path):
    data_started = False
    rows = []

    with open(path, "r") as file:
        for line in file:
            line = line.strip()
            if not line or line.startswith("%"):
                continue
            if line.lower().startswith("@data"):
                data_started = True
                continue
            if data_started:
                rows.append(line.split(","))

    return pd.DataFrame(rows)

# -----------------------------
# Load dataset
# -----------------------------
df = load_arff_as_dataframe("data/KDDTest+.arff")

# Assign column names
FEATURES = [
    "duration","protocol_type","service","flag","src_bytes","dst_bytes",
    "land","wrong_fragment","urgent","hot","num_failed_logins","logged_in",
    "num_compromised","root_shell","su_attempted","num_root",
    "num_file_creations","num_shells","num_access_files","num_outbound_cmds",
    "is_host_login","is_guest_login","count","srv_count","serror_rate",
    "srv_serror_rate","rerror_rate","srv_rerror_rate","same_srv_rate",
    "diff_srv_rate","srv_diff_host_rate","dst_host_count",
    "dst_host_srv_count","dst_host_same_srv_rate",
    "dst_host_diff_srv_rate","dst_host_same_src_port_rate",
    "dst_host_srv_diff_host_rate","dst_host_serror_rate",
    "dst_host_srv_serror_rate","dst_host_rerror_rate",
    "dst_host_srv_rerror_rate","class"
]

df.columns = FEATURES

# -----------------------------
# Binary classification: normal=0, attack=1
# -----------------------------
df["class"] = df["class"].apply(lambda x: 0 if x == "normal" else 1)

# -----------------------------
# Separate features and labels
# -----------------------------
X = df.drop("class", axis=1)
y = df["class"]

# Encode categorical features
categorical_cols = X.select_dtypes(include=["object"]).columns
encoder = LabelEncoder()
for col in categorical_cols:
    X[col] = encoder.fit_transform(X[col])

# Convert numeric columns properly
X = X.apply(pd.to_numeric)

# Scale features
scaler = MinMaxScaler()
X = scaler.fit_transform(X)

# -----------------------------
# Train/test split
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -----------------------------
# Random Forest classifier
# -----------------------------
rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
rf.fit(X_train, y_train)

predictions = rf.predict(X_test)

# -----------------------------
# Results
# -----------------------------
print("Random Forest Results")
print(confusion_matrix(y_test, predictions))
print(classification_report(y_test, predictions))
