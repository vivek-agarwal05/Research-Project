"""Organized, categorized research content extracted from IEEE_IoT_traffic_full_paper.tex."""

from __future__ import annotations

PAPER_META = {
    "title": "Auditing Synthetic Baseline Limitations and Optimizing Precision in IoT Traffic Classification: A Contrastive Study with UNSW TON_IoT",
    "short_title": "IoT Traffic Audit & TON_IoT Precision Suite",
    "status": "Contrastive Study · UNSW TON_IoT Verified",
    "authors": [
        "1st: Charu Matta",
        "2nd: Vivek Agarwal",
        "3rd: Ayush Sandhu",
        "4th: Suraj Pundhir",
        "5th: Arindham",
    ],
    "affiliation": (
        "Department of Computer Science and Engineering (Cyber Security and Forensics), "
        "University of Petroleum and Energy Studies, Dehradun, India"
    ),
    "keywords": [
        "Internet of Things",
        "smart-home",
        "traffic classification",
        "machine learning",
        "dataset auditing",
        "precision optimization",
        "TON_IoT",
        "cybersecurity",
    ],
    "abstract": (
        "Smart-home Internet of Things (IoT) devices produce heterogeneous network traffic that may "
        "be analysed to study traffic classification and security-monitoring tasks. This paper "
        "presents a reproducible baseline audit and evaluation using a supplied dataset of 10,000 "
        "records and 12 columns, contrasted against an external real-testbed sample from UNSW TON_IoT "
        "(20,000 stratified flows). Audits on the Kaggle CSV expose 4,553 rows (45.53%) where Payload "
        "> Packet_Size (r = -0.00418) and 3,972/4,968 UDP rows (79.95%) carrying TCP flags alongside "
        "0/8 predictors at p < 0.05 (near-chance ~0.50 even after feature engineering and F0.5 tuning). "
        "On UNSW TON_IoT (15/15 features p < 0.05, Spearman rho = +0.6869), domain flow engineering, "
        "HistGradientBoosting/MLP/Voting Ensemble, and OOF F0.5 threshold tuning lift Voting Ensemble "
        "Precision to 0.9993 (2 FP across 4,000 test flows) and No-Ports behavioral LR Precision by +7.09 pp."
    ),
}

PROVENANCE_DIFF = [
    {"line": 1, "kind": "ctx", "text": "Dataset: iot_traffic_data.csv (10,000 rows × 12 cols)"},
    {"line": 2, "kind": "add", "text": "+ Verified: 0 duplicate rows, 9,998 unique timestamps"},
    {"line": 3, "kind": "add", "text": "+ Verified: 10 devices × 1,000 each; 5,113 (0) vs 4,887 (1)"},
    {"line": 4, "kind": "add", "text": "+ Audited: 0/8 features p < 0.05; 7 ablations stay ~0.50"},
    {"line": 5, "kind": "del", "text": "- Anomaly: 3,972/4,968 UDP rows carry TCP flags; 4,553 Payload > Pkt_Size"},
    {"line": 6, "kind": "del", "text": "- [Information Required]: Binary Label (0/1) semantic mapping & source URL"},
    {"line": 7, "kind": "del", "text": "- [Information Required]: Capture setup, Payload units & license"},
    {"line": 8, "kind": "ctx", "text": "Audit Verdict: Baseline near chance (~0.50); synthetic/independent columns likely"},
]

PROBLEM_GAP = {
    "formulation": "f(x_i) -> y_hat_i,   where y_i in {0, 1}",
    "central_risk": (
        "A central risk in data-driven security research is over-interpreting a classifier's "
        "performance when binary labels may represent synthetic or predefined categories rather "
        "than confirmed malicious activity, or when IP/timestamp identifiers leak capture artifacts."
    ),
    "scope_assumptions": (
        "No raw packet captures, flow reconstruction, or external label enrichment are performed. "
        "The study treats the CSV as authoritative, assumes record-level independence for baseline "
        "splits, and uses chronological holdout as a partial temporal sensitivity check rather than "
        "a substitute for household- or device-level testing."
    ),
    "research_questions": [
        {
            "id": "RQ1",
            "title": "Pre-Model Descriptive Audit",
            "question": (
                "Does the supplied dataset have descriptive properties—label balance, device "
                "composition, protocol split, missingness, and duplicates—that must be considered "
                "before modelling?"
            ),
            "answer": (
                "Yes: 5,113 Label 0 vs 4,887 Label 1, exact 1,000-row balance across 10 devices, "
                "5,032 TCP vs 4,968 UDP, 0 duplicates, 2,017 missing Flags (20.17%), and 4,553 "
                "rows where Payload > Packet_Size."
            ),
            "status": "Verified",
        },
        {
            "id": "RQ2",
            "title": "Stratified Holdout & Cross-Validation Baseline",
            "question": (
                "How do five conventional classifiers perform under an 80/20 stratified holdout "
                "and 5-fold stratified CV when direct identifiers are excluded?"
            ),
            "answer": (
                "All five models perform near chance (~0.4875–0.5085 accuracy; ~0.4892–0.5052 "
                "ROC-AUC). Random Forest leads accuracy (0.5045 holdout; 0.5085 ± 0.0029 CV) "
                "while Decision Tree leads F1 (0.4915 holdout; 0.4829 ± 0.0155 CV)."
            ),
            "status": "Verified",
        },
        {
            "id": "RQ3",
            "title": "Chronological Sensitivity Check",
            "question": (
                "Are baseline results materially different under an 80/20 chronological split "
                "(earliest 80% train, latest 20% test)?"
            ),
            "answer": (
                "No material change: chronological holdout scores stay near chance (0.4895–0.5080 "
                "accuracy; 0.4897–0.5094 ROC-AUC across LR, DT, RF, Extra Trees)."
            ),
            "status": "Verified",
        },
        {
            "id": "RQ4",
            "title": "Statistical Independence & Controlled Ablations",
            "question": (
                "Do univariate independence tests or feature/encoding/split ablations reveal "
                "hidden predictive signal or spurious IP leakage?"
            ),
            "answer": (
                "No: 0/8 features reach p < 0.05 (max MI 0.00549), and all 7 ablations (subsets, "
                "port buckets, Flags indicator/drop, +IPs, GroupKFold) stay at 0.4948–0.5153 AUC."
            ),
            "status": "Verified",
        },
        {
            "id": "RQ5",
            "title": "Contrastive UNSW TON_IoT & F0.5 Precision Uplift",
            "question": (
                "Do domain flow feature engineering, boosted/neural/voting ensembles, and "
                "out-of-fold validation F0.5 thresholding raise Precision on verified testbed traffic?"
            ),
            "answer": (
                "Yes: on 20,000 UNSW TON_IoT flows (15/15 p < 0.05), Logistic Regression Precision "
                "rises 0.9418 -> 0.9897 (+7.09 pp no-ports) and Voting Ensemble hits 0.9993 (2 FP)."
            ),
            "status": "Verified",
        },
    ],
}

METHODOLOGY_CATALOG = {
    "models": [
        {
            "name": "Logistic Regression",
            "family": "Linear",
            "holdout_cv_cfg": "max_iter=1000",
            "temporal_cfg": "max_iter=2000",
            "role": "Linear baseline reference on scaled numeric + OHE categoricals",
        },
        {
            "name": "Decision Tree",
            "family": "Non-linear Tree",
            "holdout_cv_cfg": "random_state=42",
            "temporal_cfg": "random_state=42",
            "role": "Single axis-aligned tree sensitive to local feature splits",
        },
        {
            "name": "Random Forest",
            "family": "Bagged Ensemble",
            "holdout_cv_cfg": "n_estimators=50, random_state=42",
            "temporal_cfg": "n_estimators=100, random_state=42",
            "role": "Variance-reduced ensemble; highest observed accuracy (0.5045 / 0.5085)",
        },
        {
            "name": "Extra Trees",
            "family": "Randomized Ensemble",
            "holdout_cv_cfg": "n_estimators=50, random_state=42",
            "temporal_cfg": "n_estimators=100, random_state=42",
            "role": "Extremely randomized splits; highest temporal PR-AUC (0.5207)",
        },
        {
            "name": "RBF SVM",
            "family": "Kernel Margin",
            "holdout_cv_cfg": "kernel='rbf', decision_function",
            "temporal_cfg": "Not run in temporal script",
            "role": "Non-linear kernel boundary on standardized feature space",
        },
        {
            "name": "HistGradientBoosting",
            "family": "Gradient-Boosted Trees",
            "holdout_cv_cfg": "max_iter=150, lr=0.08, l2=1.0",
            "temporal_cfg": "max_iter=150, lr=0.08, l2=1.0",
            "role": "Histogram-binned boosting for tabular flow ratios and tail distributions",
        },
        {
            "name": "MLP Neural Net",
            "family": "Neural Network",
            "holdout_cv_cfg": "hidden=(64, 32), alpha=1e-3, early_stopping",
            "temporal_cfg": "hidden=(64, 32), alpha=1e-3",
            "role": "Two-layer perceptron benefited strongly by log/ratio feature engineering (+3.25 pp Prec)",
        },
        {
            "name": "Voting Ensemble",
            "family": "Soft Multi-Family Ensemble",
            "holdout_cv_cfg": "LR + RF + HistGB (weights 1:2:3)",
            "temporal_cfg": "LR + RF + HistGB (weights 1:2:3)",
            "role": "Combines linear, bagged, and boosted posteriors; 0.9993 Precision (tau=0.80) on UNSW TON_IoT",
        },
    ],
    "split_protocols": [
        {
            "id": "stratified",
            "name": "80/20 Stratified Holdout",
            "train_n": "8,000",
            "test_n": "2,000",
            "seed": "random_state=42",
            "notes": "Main single-split baseline across all 5 classifiers.",
        },
        {
            "id": "cv5",
            "name": "5-Fold Stratified Cross-Validation",
            "train_n": "8,000 / fold",
            "test_n": "2,000 / fold",
            "seed": "shuffle=True, random_state=42",
            "notes": "In-fold preprocessing refit inside each fold; reports Mean ± SD.",
        },
        {
            "id": "temporal",
            "name": "Chronological 80/20 Holdout",
            "train_n": "8,000 (early)",
            "test_n": "2,000 (late)",
            "seed": "Timestamp-sorted boundary",
            "notes": "Training ends 2024-05-27 19:17:40; evaluates LR, DT, RF, Extra Trees.",
        },
    ],
}

FINDINGS_AND_LIMITATIONS = {
    "preliminary_findings": [
        {
            "id": "F-01",
            "title": "Chance-Level Separation Across All 3 Splits",
            "severity": "Critical",
            "summary": (
                "Accuracy (0.4875–0.5085) and ROC-AUC (0.4892–0.5094) hover near 0.50 across "
                "linear, tree, ensemble, and RBF-SVM models, showing minimal predictive signal "
                "between the 8 retained predictors and encoded Label."
            ),
        },
        {
            "id": "F-02",
            "title": "Balanced Classes Rule Out Majority-Class Illusion",
            "severity": "Verified",
            "summary": (
                "With 5,113 Label-0 (51.13%) and 4,887 Label-1 (48.87%) rows, ~50% accuracy "
                "cannot be dismissed as class-imbalance skew; Decision Tree achieves higher F1 "
                "(0.4915) via higher Recall (0.5015) despite slightly lower accuracy."
            ),
        },
        {
            "id": "F-03",
            "title": "Bidirectional Errors in Random Forest Confusion Matrix",
            "severity": "Critical",
            "summary": (
                "On n=2,000 held-out rows, Random Forest predicts 584 TN, 439 FP, 552 FN, and "
                "425 TP—error counts comparable in magnitude to correct predictions."
            ),
        },
        {
            "id": "F-04",
            "title": "Classification vs. Security Detection Distinction",
            "severity": "Required",
            "summary": (
                "Because Kaggle Label=1 provenance is unverified, FP/FN on that CSV reflect raw "
                "encoded labels rather than confirmed cyberattacks."
            ),
        },
        {
            "id": "F-05",
            "title": "Verified UNSW TON_IoT Precision Uplift (0.9993) & LOAO Transfer",
            "severity": "Verified",
            "summary": (
                "On 20,000 UNSW TON_IoT flows (15/15 features p < 0.05), engineered flow ratios, "
                "HistGB/MLP/Voting ensembles, and OOF F0.5 tuning cut FPs to 2/948 benign test flows "
                "([0.9983, 1.0000] 95% bootstrap CI), sustain 0.9875 mean Precision (0.8895 Recall) across "
                "9 zero-day LOAO attack families, and replicate at 0.9698–1.0000 Precision across UNSW-NB15, Bot-IoT, and CICIoT2023."
            ),
        },
    ],
    "limitations": [
        {
            "id": "L-01",
            "dimension": "Construct Validity",
            "status": "Information Required",
            "detail": "Binary Label (0/1) semantics and Payload units are not documented in the CSV.",
        },
        {
            "id": "L-02",
            "dimension": "Data Provenance",
            "status": "Information Required",
            "detail": "Whether traffic is real-world capture, simulated, or synthetic is unverified.",
        },
        {
            "id": "L-03",
            "dimension": "Entity Generalization",
            "status": "Open",
            "detail": "Record-level splits do not isolate households, sessions, or unseen devices.",
        },
        {
            "id": "L-04",
            "dimension": "Port Representation",
            "status": "Verified",
            "detail": "Ablation tested IANA service-port buckets (0.4969 top ROC-AUC vs 0.4948 numeric).",
        },
        {
            "id": "L-05",
            "dimension": "Flags Missingness",
            "status": "Verified",
            "detail": "2,017 missing Flags (20.17%) tested with indicator and drop ablations (0.4969–0.5153 AUC).",
        },
        {
            "id": "L-06",
            "dimension": "Temporal Span",
            "status": "Open",
            "detail": "Dataset covers ~28 hours (2024-05-26 to 2024-05-28); short deployment horizon.",
        },
        {
            "id": "L-07",
            "dimension": "Baseline Hyperparameters",
            "status": "Intentional",
            "detail": "Untuned baseline settings; univariate independence (0/8 p < 0.05) shows tuning cannot create missing signal.",
        },
    ],
    "future_ablation_plan": [
        "1. [Completed] Numeric packet & payload fields only -> 0.5063 top ROC-AUC (DT)",
        "2. [Completed] Categorical Protocol, Device_Type, Flags, Activity -> 0.4969 top ROC-AUC (LR)",
        "3. [Completed] IANA service-port buckets + Flags indicator / drop -> 0.4969 / 0.5153 top ROC-AUC",
        "4. [Completed] Leakage stress test (+ Src_IP, Dst_IP) & Device GroupKFold -> 0.4953 / 0.5047 AUC",
        "5. [Completed] UNSW TON_IoT (20k) + Domain Engineering + OOF F0.5 Tuning -> 0.9993 Precision (Voting Ensemble, tau=0.80)",
        "6. [Completed] UNSW TON_IoT No-Ports behavioral ablation -> 0.9903 Precision (LR) / 0.9987 (Voting)",
        "7. [Completed] Multi-testbed replication (UNSW-NB15 0.9714, Bot-IoT 1.0000, CICIoT2023 0.9698) & 9-family UNSW TON_IoT LOAO (0.9875 mean Precision / 0.8895 Recall)",
    ],
    "transparency_checklist": [
        {"item": "Creator, original publication, or repository URL", "status": "Information Required"},
        {"item": "Collection date and capture duration (~28h observed)", "status": "Partial"},
        {"item": "Capture environment and network topology", "status": "Information Required"},
        {"item": "Device definitions and category assignment process", "status": "Information Required"},
        {"item": "Exact binary Label (0/1) mapping and assignment process", "status": "Information Required"},
        {"item": "Feature meanings and Payload measurement units", "status": "Information Required"},
        {"item": "Preprocessing or synthetic generation applied before release", "status": "Information Required"},
        {"item": "License and privacy/redistribution conditions for IP fields", "status": "Information Required"},
        {"item": "Known limitations and Flags missingness cause (20.17%)", "status": "Partial"},
    ],
}

REFERENCES = [
    {
        "key": "[1]",
        "citation": "Smart-home IoT traffic CSV dataset (iot_traffic_data.csv, 10,000 rows, 12 columns), Kaggle archived primary audit artifact (label provenance unavailable).",
        "type": "Dataset",
    },
    {
        "key": "[2]",
        "citation": "A. Sivanathan et al., 'Classifying IoT devices in smart environments using network traffic characteristics,' IEEE Trans. Mobile Computing, vol. 18, no. 8, pp. 1745–1759, 2019 (DOI: 10.1109/TMC.2018.2866249).",
        "type": "IoT Literature",
    },
    {
        "key": "[3]",
        "citation": "Y. Mirsky et al., 'Kitsune: An ensemble of autoencoders for online network intrusion detection,' NDSS, 2018 (DOI: 10.14722/ndss.2018.23204).",
        "type": "IoT Literature",
    },
    {
        "key": "[4]",
        "citation": "N. Koroniotis et al., 'Towards the development of realistic botnet dataset in the IoT: Bot-IoT dataset,' Future Generation Computer Systems, vol. 100, pp. 779–796, 2019 (DOI: 10.1016/j.future.2019.05.041).",
        "type": "IoT Benchmark",
    },
    {
        "key": "[5]",
        "citation": "E. C. P. Neto et al., 'CICIoT2023: A real-time dataset and benchmark for large-scale attacks in IoT environment,' Sensors, vol. 23, no. 13, p. 5941, 2023 (DOI: 10.3390/s23135941).",
        "type": "IoT Benchmark",
    },
    {
        "key": "[6]",
        "citation": "D. Arp et al., 'Dos and don'ts of machine learning in computer security,' Proc. 31st USENIX Security Symposium, pp. 3971–3988, 2022.",
        "type": "Security ML",
    },
    {
        "key": "[7]",
        "citation": "T. Hastie, R. Tibshirani, and J. Friedman, The Elements of Statistical Learning, 2nd ed., Springer, 2009.",
        "type": "Methodology",
    },
    {
        "key": "[8]",
        "citation": "F. Pedregosa et al., 'Scikit-learn: Machine learning in Python,' JMLR, vol. 12, pp. 2825–2830, 2011.",
        "type": "Software",
    },
    {
        "key": "[9]",
        "citation": "L. Breiman, 'Random forests,' Machine Learning, vol. 45, pp. 5–32, 2001.",
        "type": "Algorithm",
    },
    {
        "key": "[10]",
        "citation": "C. Cortes and V. Vapnik, 'Support-vector networks,' Machine Learning, vol. 20, pp. 273–297, 1995.",
        "type": "Algorithm",
    },
    {
        "key": "[11]",
        "citation": "N. Moustafa, 'A new distributed architecture for evaluating AI-based security systems at the edge: Network TON_IoT datasets,' Sustainable Cities and Society, vol. 72, p. 102994, 2021 (DOI: 10.1016/j.scs.2021.102994).",
        "type": "IoT Benchmark",
    },
    {
        "key": "[12]",
        "citation": "N. Moustafa and J. Slay, 'UNSW-NB15: A comprehensive data set for network intrusion detection systems,' Proc. MilCIS, pp. 1–6, 2015 (DOI: 10.1109/MilCIS.2015.7348942).",
        "type": "IoT Benchmark",
    },
]
