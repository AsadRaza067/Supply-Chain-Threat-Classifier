# Multi-Class Cyber Threat Detection in Agri-Food IoT Networks Using Ensemble Machine Learning

An ML-based cyber threat detection and classification system for agri-food supply chain IoT network traffic detecting DoS, MitM, Ransomware, and Probe attacks using ensemble machine learning.

## The Problem

Agri-food supply chains run on SCADA systems, IoT sensors, and OT networks that were never designed with security in mind. These networks are highly vulnerable to attacks that traditional IT security tools often fail to detect.

A DoS flood can disable a cold chain controller during shipment. A Man-in-the-Middle (MitM) attack can silently manipulate sensor readings, making a contaminated batch appear safe. Ransomware command-and-control communications may remain hidden inside OT traffic for days. Reconnaissance scans can map the entire network before a full scale attack is launched.

The challenge is not only detecting that something is wrong but identifying exactly what type of threat is occurring. A temperature anomaly and a MitM attack targeting a temperature sensor may appear similar at the operational level, but each requires a completely different response.

This project was developed to address that challenge through an ensemble machine learning pipeline capable of ingesting Agri-food IoT network traffic and accurately classifying cyber threats in real time.

---

## Project Overview

This project trains and evaluates multiple machine learning classifiers to detect and categorise cyber threats in Agri-food supply chain IoT/OT network traffic.

### Threat Categories

| Class | Description |
|---------|------------|
| NORMAL | Legitimate supply chain SCADA/IoT traffic |
| DoS | Denial-of-Service attack targeting network controllers |
| PROBE | Reconnaissance and port scanning of IoT nodes |
| MitM | Man-in-the-Middle sensor data interception |
| RANSOMWARE | Ransomware command-and-control communication patterns |

---

## Tech Stack

| Component | Technology |
|------------|------------|
| ML Models | Random Forest, Decision Tree, Naive Bayes |
| Data Processing | Python, Pandas, NumPy |
| ML Framework | Scikit-learn |
| Dataset | Synthetic dataset modelled on KDD Cup 99 features and adapted for agri-food IoT environments |

---

## Results

| Model | Accuracy |
|---------|---------|
| Random Forest | 100.00% |
| Naive Bayes | 100.00% |
| Decision Tree | 99.80% |

> **Note:** Results were evaluated using a synthetic dataset modelled on KDD Cup 99 features and adapted for agri-food IoT/OT traffic patterns. High accuracy reflects clean separation within synthetic feature distributions. Real-world deployment would require validation using live network captures from operational SCADA/ICS environments.

---

## Features

- Multi-class threat classification across five cyber threat categories
- Ensemble machine learning pipeline with multiple models trained and benchmarked
- Synthetic dataset generation based on KDD Cup 99-derived features adapted for agri-food IoT/OT environments
- Live inference interface for real-time threat classification
- Comparative evaluation including accuracy scores, confusion matrices, and classification reports
- Extensible architecture for future integration with digital twin and semantic reasoning systems

---

## How to Run

```bash
# 1. Clone the repository
git clone https://github.com/AsadRaza067/Multi-Class-Cyber-Threat-Detection-in-Agri-Food-IoT-Networks-Using-Ensemble-Machine-Learning

# 2. Enter the project directory
cd Multi-Class-Cyber-Threat-Detection-in-Agri-Food-IoT-Networks-Using-Ensemble-Machine-Learning

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the classifier
python classifier.py
```

---

## Project Structure

```text
Multi-Class-Cyber-Threat-Detection-in-Agri-Food-IoT-Networks-Using-Ensemble-Machine-Learning/
│
├── classifier.py       # Dataset generation, ML training, evaluation and live inference
├── requirements.txt    # Python dependencies
└── README.md
```

---

## Part of a Larger Pipeline

This project is **Part 2 of 3** in a connected **Semantic-Aware Cyber Digital Twin (SA-CDT)** research pipeline.

| Stage | Project | Role |
|---------|---------|------|
| 1 — Edge Detection | Decentralised Anomaly Detection in Heterogeneous Agri-IoT Networks Using Edge Computing | Real-time IoT ingestion and anomaly detection |
| 2 — Threat Classification | Multi-Class Cyber Threat Detection in Agri-Food IoT Networks Using Ensemble Machine Learning | ML-based multi-class cyber threat detection |
| 3 — Digital Twin Layer | Semantic-Aware Digital Twin Framework for Agri-Food Cyber Resilience | Real-time CDT state mirroring and visualisation |

---

## Future Extensions

- Replace synthetic data with real network captures from agri-food SCADA environments
- Add LSTM-based temporal threat detection for sequential traffic patterns
- Integrate OWL 2 DL semantic reasoning for context-aware threat interpretation
- Connect with Project 1 for end-to-end cyber digital twin monitoring
- Evaluate performance on public ICS/SCADA datasets such as BATADAL and SWaT
- Add explainable AI (XAI) modules for transparent threat classification

---

## Related Publication

**Real-Time Cyber-Physical Intrusion Detection at the Industrial IoT Edge: A Lightweight Temporal Causal Explainable AI (XAI) Framework**

Raza, A. (2026). Zenodo Preprint.

DOI: https://doi.org/10.5281/zenodo.20539991

---

## Author

**Asad Raza**

BSc Computer Science — BIIT, PMAS Arid Agriculture University, Rawalpindi

📧 asadraza0667@gmail.com

🔗 LinkedIn

🔗 GitHub
