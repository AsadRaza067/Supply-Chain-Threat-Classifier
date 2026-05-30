# 🔐 Supply Chain Cyber Threat Classifier

An ML-based cyber threat detection and classification system for agri-food supply chain network traffic — built as a core research prototype for **Semantic-Aware Cyber Digital Twin** architecture development.

## 📌 Project Overview

This project trains and evaluates three machine learning classifiers to detect and categorise cyber threats in agri-food supply chain IoT/OT network traffic:

| Threat Class | Description |
|---|---|
| **NORMAL** | Legitimate supply chain SCADA/IoT traffic |
| **DOS** | Denial-of-Service flood on network controllers |
| **PROBE** | Reconnaissance / port scanning of IoT nodes |
| **MITM** | Man-in-the-Middle sensor data interception |
| **RANSOMWARE** | Ransomware C2 callback communication patterns |

## 🔬 Research Motivation

This classifier forms the **anomaly detection layer** of a Semantic-Aware Cyber Digital Twin (SA-CDT) framework for agri-food supply chains — the focus of PhD research at Maynooth University's Department of Computer Science (Dr. Mansoor Ahmed, ADAPT Centre).

In a full SA-CDT architecture:
1. IoT sensors feed real-time network traffic → **this classifier detects threats**
2. Detections are passed to a semantic reasoning engine (OWL ontology)
3. The CDT generates trustworthy, context-aware incident responses

This project implements step 1 — providing the ML detection backbone.

## 🛠 Tech Stack

| Component | Technology |
|---|---|
| ML Models | Random Forest, Decision Tree, Naive Bayes |
| Data Processing | Python, pandas, NumPy |
| ML Framework | scikit-learn |
| Dataset | Synthetic — modelled on KDD Cup 99 features, adapted for agri-food IoT/OT |

## 📊 Results

| Model | Accuracy |
|---|---|
| Random Forest | **100.00%** |
| Naive Bayes | 100.00% |
| Decision Tree | 99.80% |

Live demo correctly classifies: NORMAL traffic, DoS floods, Ransomware C2, MITM attacks, and Probe scans — all with high confidence.

## 🚀 How to Run

```bash
# 1. Clone the repository
git clone https://github.com/AsadRaza067/supply-chain-threat-classifier.git
cd supply-chain-threat-classifier

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the classifier
python classifier.py
```

## 📁 Project Structure

```
supply-chain-threat-classifier/
│
├── classifier.py       # Dataset generation, ML training, evaluation, live demo
├── requirements.txt    # Python dependencies
└── README.md
```

## 🔮 Future Extensions

- Replace synthetic data with real network captures from agri-food SCADA systems
- Add LSTM-based temporal anomaly detection for sequential traffic patterns
- Integrate with OWL semantic reasoning layer for context-aware threat interpretation
- Connect to IoT Anomaly Monitor (Project 1) for end-to-end CDT pipeline

## 👤 Author

**Asad Raza**  
BSc Computer Science — BIIT, PMAS Arid Agriculture University Rawalpindi  
📧 asadraza0667@gmail.com  
🔗 [LinkedIn](https://www.linkedin.com/in/asad-raza-a007r)  
🔗 [Related Project: Agri-food IoT Anomaly Monitor](https://github.com/AsadRaza067/agri-iot-anomaly-monitor)
