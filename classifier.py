"""
Supply Chain Cyber Threat Classifier
=====================================
ML-based classifier to detect and categorise cyber threats
in agri-food supply chain network traffic data.

Author: Asad Raza
Research context: Preparing for PhD research on Semantic-Aware Cyber Digital Twins
                  for Agri-food Supply Chains — Maynooth University
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import classification_report, accuracy_score
import warnings
warnings.filterwarnings('ignore')

# ── 1. DATASET GENERATION ────────────────────────────────────────────────────

def generate_dataset(n=2000, seed=42):
    """
    Synthetic agri-food supply chain network traffic.
    Classes: NORMAL, DOS, PROBE, MITM, RANSOMWARE
    """
    np.random.seed(seed)
    rows = []

    def norm():
        return {
            "duration": np.random.uniform(0,5),
            "src_bytes": np.random.uniform(100,5000),
            "dst_bytes": np.random.uniform(50,2000),
            "land": 0,
            "wrong_fragment": np.random.randint(0,1),
            "urgent": 0,
            "hot": np.random.randint(0,3),
            "failed_logins": 0,
            "logged_in": 1,
            "num_compromised": 0,
            "num_root": 0,
            "num_file_creations": 0,
            "num_shells": 0,
            "rerror_rate": np.random.uniform(0,0.05),
            "srv_rerror_rate": np.random.uniform(0,0.05),
            "same_srv_rate": np.random.uniform(0.7,1),
            "diff_srv_rate": np.random.uniform(0,0.1),
            "flag": np.random.choice([0,1]),  # 0=SF, 1=S0
            "label": "NORMAL"
        }

    def dos():
        return {
            "duration": np.random.uniform(0,0.5),
            "src_bytes": np.random.uniform(0,200),
            "dst_bytes": np.random.uniform(0,50),
            "land": 0,
            "wrong_fragment": np.random.randint(0,3),
            "urgent": np.random.randint(0,2),
            "hot": 0,
            "failed_logins": 0,
            "logged_in": 0,
            "num_compromised": np.random.randint(0,2),
            "num_root": 0,
            "num_file_creations": 0,
            "num_shells": 0,
            "rerror_rate": np.random.uniform(0.5,1),
            "srv_rerror_rate": np.random.uniform(0.5,1),
            "same_srv_rate": np.random.uniform(0.8,1),
            "diff_srv_rate": np.random.uniform(0,0.1),
            "flag": np.random.choice([2,3]),  # REJ, S0
            "label": "DOS"
        }

    def probe():
        return {
            "duration": np.random.uniform(0,3),
            "src_bytes": np.random.uniform(0,1000),
            "dst_bytes": np.random.uniform(0,300),
            "land": 0,
            "wrong_fragment": np.random.randint(0,1),
            "urgent": 0,
            "hot": np.random.randint(0,2),
            "failed_logins": np.random.randint(0,3),
            "logged_in": 0,
            "num_compromised": np.random.randint(0,3),
            "num_root": np.random.randint(0,2),
            "num_file_creations": np.random.randint(0,2),
            "num_shells": 0,
            "rerror_rate": np.random.uniform(0.1,0.5),
            "srv_rerror_rate": np.random.uniform(0.1,0.5),
            "same_srv_rate": np.random.uniform(0.1,0.5),
            "diff_srv_rate": np.random.uniform(0.3,0.8),
            "flag": np.random.choice([0,4]),
            "label": "PROBE"
        }

    def mitm():
        return {
            "duration": np.random.uniform(5,60),
            "src_bytes": np.random.uniform(500,8000),
            "dst_bytes": np.random.uniform(500,8000),
            "land": 1,
            "wrong_fragment": np.random.randint(1,5),
            "urgent": np.random.randint(0,2),
            "hot": np.random.randint(3,10),
            "failed_logins": np.random.randint(1,5),
            "logged_in": 1,
            "num_compromised": np.random.randint(2,8),
            "num_root": np.random.randint(1,5),
            "num_file_creations": np.random.randint(1,5),
            "num_shells": np.random.randint(0,3),
            "rerror_rate": np.random.uniform(0.05,0.3),
            "srv_rerror_rate": np.random.uniform(0.05,0.3),
            "same_srv_rate": np.random.uniform(0.4,0.9),
            "diff_srv_rate": np.random.uniform(0.1,0.4),
            "flag": np.random.choice([0,5]),
            "label": "MITM"
        }

    def ransomware():
        return {
            "duration": np.random.uniform(10,300),
            "src_bytes": np.random.uniform(1000,50000),
            "dst_bytes": np.random.uniform(100,5000),
            "land": 0,
            "wrong_fragment": np.random.randint(0,2),
            "urgent": 0,
            "hot": np.random.randint(5,20),
            "failed_logins": np.random.randint(3,10),
            "logged_in": 1,
            "num_compromised": np.random.randint(5,20),
            "num_root": np.random.randint(3,15),
            "num_file_creations": np.random.randint(2,10),
            "num_shells": np.random.randint(1,5),
            "rerror_rate": np.random.uniform(0,0.2),
            "srv_rerror_rate": np.random.uniform(0,0.2),
            "same_srv_rate": np.random.uniform(0.2,0.7),
            "diff_srv_rate": np.random.uniform(0.2,0.6),
            "flag": np.random.choice([0,6]),
            "label": "RANSOMWARE"
        }

    generators = [
        (norm,       int(n*0.50)),
        (dos,        int(n*0.20)),
        (probe,      int(n*0.12)),
        (mitm,       int(n*0.10)),
        (ransomware, int(n*0.08)),
    ]

    for gen, count in generators:
        for _ in range(count):
            rows.append(gen())

    df = pd.DataFrame(rows).sample(frac=1, random_state=seed).reset_index(drop=True)
    return df


# ── 2. PREPROCESS ─────────────────────────────────────────────────────────────

def preprocess(df):
    feature_cols = [c for c in df.columns if c != "label"]
    X = df[feature_cols].values.astype(float)
    y = df["label"].values
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    return X_scaled, y, feature_cols, scaler


# ── 3. TRAIN & EVALUATE ───────────────────────────────────────────────────────

def train_and_evaluate(X, y):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y)

    models = {
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
        "Decision Tree": DecisionTreeClassifier(max_depth=10, random_state=42),
        "Naive Bayes":   GaussianNB(),
    }

    best_model, best_acc = None, 0
    print("\n" + "="*60)
    print("  CYBER THREAT CLASSIFIER — MODEL EVALUATION")
    print("="*60)

    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        print(f"\n{'─'*60}")
        print(f"  {name}  —  Accuracy: {acc*100:.2f}%")
        print(classification_report(y_test, y_pred, zero_division=0))
        if acc > best_acc:
            best_acc = acc
            best_model = (name, model)

    print("="*60)
    print(f"\n  ✅ Best: {best_model[0]} ({best_acc*100:.2f}%)")
    print("="*60)
    return best_model, X_test, y_test


# ── 4. LIVE DEMO ──────────────────────────────────────────────────────────────

def demo(model_name, model, scaler, feature_cols):
    print("\n" + "="*60)
    print("  LIVE THREAT CLASSIFICATION — DEMO")
    print("="*60)

    # Each row must have len(feature_cols) values
    # feature_cols = duration,src_bytes,dst_bytes,land,wrong_fragment,urgent,
    #                hot,failed_logins,logged_in,num_compromised,num_root,
    #                num_file_creations,num_shells,rerror_rate,srv_rerror_rate,
    #                same_srv_rate,diff_srv_rate,flag
    flows = [
        ("Normal cold-chain SCADA heartbeat",
         [2.1, 380, 210, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0.01, 0.01, 0.92, 0.03, 0]),
        ("DoS flood on warehouse controller",
         [0.1, 50, 10, 0, 2, 1, 0, 0, 0, 1, 0, 0, 0, 0.91, 0.87, 0.97, 0.02, 2]),
        ("Ransomware C2 callback",
         [150, 32000, 2000, 0, 1, 0, 14, 7, 1, 12, 9, 6, 3, 0.04, 0.03, 0.40, 0.38, 0]),
        ("MITM sensor manipulation",
         [35, 5500, 5300, 1, 3, 1, 8, 4, 1, 6, 4, 4, 2, 0.11, 0.10, 0.68, 0.25, 0]),
        ("Probe / port scan",
         [1.5, 400, 120, 0, 0, 0, 1, 2, 0, 2, 1, 1, 0, 0.32, 0.28, 0.22, 0.61, 4]),
    ]

    for desc, feat in flows:
        x = np.array(feat, dtype=float).reshape(1, -1)
        x_scaled = scaler.transform(x)
        pred  = model.predict(x_scaled)[0]
        proba = model.predict_proba(x_scaled)[0]
        conf  = f"{max(proba)*100:.1f}%"
        icon  = "✅ NORMAL" if pred == "NORMAL" else "🚨 THREAT"
        print(f"\n  Flow : {desc}")
        print(f"  Class: {pred:<12}  Confidence: {conf}   {icon}")

    print("\n" + "="*60 + "\n")


# ── MAIN ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("\n🌾 Generating agri-food supply chain traffic dataset...")
    df = generate_dataset(n=2000)
    print(f"   Samples : {len(df)}")
    print(f"   Classes : {df['label'].value_counts().to_dict()}\n")

    X, y, feature_cols, scaler = preprocess(df)
    (name, model), X_test, y_test = train_and_evaluate(X, y)
    demo(name, model, scaler, feature_cols)

    print("✅ Done. Best classifier ready for integration into CDT pipeline.\n")
