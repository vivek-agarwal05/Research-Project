"""Organized, categorized research content extracted from IEEE_IoT_traffic_full_paper.tex."""

from __future__ import annotations

PAPER_META = {
    "title": "Baseline Machine-Learning Evaluation of Labelled Smart-Home IoT Traffic",
    "short_title": "Smart-Home IoT Traffic Audit",
    "status": "WIP · Labels Unverified",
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
        "exploratory analysis",
        "cybersecurity",
    ],
    "abstract": (
        "Smart-home Internet of Things (IoT) devices produce heterogeneous network traffic that may "
        "be analysed to study traffic classification and security-monitoring tasks. This paper "
        "presents a reproducible baseline evaluation using a supplied dataset of 10,000 records "
        "and 12 columns. Exploratory analysis finds a nearly balanced binary label distribution, "
        "equal record counts across ten device categories, a near-even TCP/UDP split, and 2,017 "
        "missing entries in the Flags field. Five supervised classifiers are evaluated using an "
        "80/20 stratified train-test split and a preprocessing pipeline that excludes timestamp and "
        "IP-address identifiers, imputes missing categorical values, encodes categories, and scales "
        "numeric fields. Baseline performance is close to chance across the tested models, with the "
        "Random Forest obtaining the highest observed accuracy of 0.5045 and F1-score of 0.4617."
    ),
}

PROVENANCE_DIFF = [
    {"line": 1, "kind": "ctx", "text": "Dataset: iot_traffic_data.csv (10,000 rows × 12 cols)"},
    {"line": 2, "kind": "add", "text": "+ Verified: 0 duplicate rows, 9,998 unique timestamps"},
    {"line": 3, "kind": "add", "text": "+ Verified: 10 devices × 1,000 each; 5,113 (0) vs 4,887 (1)"},
    {"line": 4, "kind": "add", "text": "+ Verified: IP & Timestamp excluded from baseline features"},
    {"line": 5, "kind": "del", "text": "- [Information Required]: Binary Label (0/1) semantic mapping"},
    {"line": 6, "kind": "del", "text": "- [Information Required]: Source URL, license & capture setup"},
    {"line": 7, "kind": "del", "text": "- [Information Required]: Payload units & 20.17% Flags NaN cause"},
    {"line": 8, "kind": "ctx", "text": "Audit Verdict: Baseline near chance (~0.50); NOT an IDS"},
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
                "Because Label=1 provenance is unverified, FP/FN represent errors against the raw "
                "CSV target rather than false alarms or missed cyberattacks."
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
            "status": "Ablation Ready",
            "detail": "Src_Port and Dst_Port are scaled numerically rather than bucketed/categorical.",
        },
        {
            "id": "L-05",
            "dimension": "Flags Missingness",
            "status": "Ablation Ready",
            "detail": "2,017 missing Flags entries (20.17%) are mode-imputed without an indicator.",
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
            "detail": "Untuned baseline settings; no threshold optimization or adversarial testing.",
        },
    ],
    "future_ablation_plan": [
        "1. Numeric packet & payload fields only (Packet_Size, Payload, Ports)",
        "2. Add Protocol and Device_Type categories",
        "3. Add Activity and Flags (with explicit missingness indicator comparison)",
        "4. Encode Src_Port / Dst_Port categorically / by IANA service-port buckets",
        "5. Evaluate on independently documented external IoT traffic dataset",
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
        "citation": "Dataset provider, 'Smart-home IoT traffic dataset,' Kaggle (exact URL & access date [Information Required]).",
        "type": "Dataset",
    },
    {
        "key": "[2]",
        "citation": "T. Hastie, R. Tibshirani, and J. Friedman, The Elements of Statistical Learning, 2nd ed., Springer, 2009.",
        "type": "Methodology",
    },
    {
        "key": "[3]",
        "citation": "F. Pedregosa et al., 'Scikit-learn: Machine learning in Python,' JMLR, vol. 12, pp. 2825–2830, 2011.",
        "type": "Software",
    },
    {
        "key": "[4]",
        "citation": "L. Breiman, 'Random forests,' Machine Learning, vol. 45, pp. 5–32, 2001.",
        "type": "Algorithm",
    },
    {
        "key": "[5]",
        "citation": "C. Cortes and V. Vapnik, 'Support-vector networks,' Machine Learning, vol. 20, pp. 273–297, 1995.",
        "type": "Algorithm",
    },
]
