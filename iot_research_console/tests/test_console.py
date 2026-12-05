"""Automated unit and API tests for analysis_engine and FastAPI console endpoints."""

from __future__ import annotations

import asyncio
import io
import json
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import HTTPException, UploadFile

CONSOLE_DIR = Path(__file__).resolve().parents[1]
if str(CONSOLE_DIR) not in sys.path:
    sys.path.insert(0, str(CONSOLE_DIR))

import analysis_engine as ae  # noqa: E402
import server  # noqa: E402


def _make_synthetic_df(n: int = 160, with_signal: bool = True, include_ts: bool = True) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    y = np.array([0] * (n // 2) + [1] * (n - n // 2))
    rng.shuffle(y)
    pkt = np.where(y == 1, rng.integers(900, 1400, n), rng.integers(100, 500, n)) if with_signal else rng.integers(100, 1400, n)
    pay = pkt - 30
    proto = rng.choice(["TCP", "UDP"], n)
    flags = np.where(proto == "TCP", rng.choice(["SYN", "ACK", "FIN"], n), None)
    data = {
        "Device_Type": rng.choice(["Cam", "Plug", "Lock", "Speaker"], n),
        "Src_Port": rng.integers(1024, 65000, n),
        "Dst_Port": rng.integers(80, 9000, n),
        "Protocol": proto,
        "Packet_Size": pkt,
        "Flags": flags,
        "Payload": pay,
        "Activity": rng.choice(["idle", "sending data"], n),
        "Src_IP": [f"10.0.0.{i}" for i in range(n)],
        "Dst_IP": [f"192.168.1.{i}" for i in range(n)],
        "Label": y,
    }
    if include_ts:
        data["Timestamp"] = pd.date_range("2025-01-01", periods=n, freq="min").astype(str)
    return pd.DataFrame(data)


class AnalysisEngineTests(unittest.TestCase):
    def test_default_dataset_and_audit(self) -> None:
        df, results = ae.load_default_datasets()
        self.assertEqual(df.shape, (10000, 12))
        self.assertIn("stratified", results)
        self.assertIn("cv5", results)
        self.assertIn("temporal", results)

        audit = ae.compute_signal_and_protocol_audit(df)
        self.assertEqual(audit["udp_total"], 4968)
        self.assertEqual(audit["udp_with_tcp_flags"], 3972)
        self.assertEqual(audit["significant_count"], 0)
        self.assertEqual(audit["total_tested"], 8)

        checks = ae.run_verification_checks(df, signal_audit=audit)
        self.assertEqual(checks["summary"]["total"], 18)
        self.assertEqual(checks["summary"]["fail"], 0)

    def test_clean_signal_audit_passes_quality_and_signal(self) -> None:
        df = _make_synthetic_df(n=160, with_signal=True)
        audit = ae.compute_signal_and_protocol_audit(df)
        self.assertEqual(audit["udp_with_tcp_flags"], 0)
        self.assertGreater(audit["packet_payload_corr"], 0.99)
        self.assertGreaterEqual(audit["significant_count"], 2)

        checks = ae.run_verification_checks(df, signal_audit=audit)
        by_name = {c["criterion"]: c["status"] for c in checks["checks"]}
        self.assertEqual(by_name["Protocol vs TCP Flags Consistency"], "PASS")
        self.assertEqual(by_name["Packet_Size vs Payload Coupling"], "PASS")
        self.assertEqual(by_name["Feature-Label Statistical Signal"], "PASS")

    def test_column_mapping_and_binarization(self) -> None:
        raw = pd.DataFrame(
            {
                "ts": pd.date_range("2025-02-01", periods=40, freq="min").astype(str),
                "proto": ["TCP", "UDP"] * 20,
                "sport": np.arange(1000, 1040),
                "dport": np.arange(80, 120),
                "pkt_len": [200] * 20 + [1200] * 20,
                "attack_cat": ["BENIGN"] * 20 + ["DDoS"] * 10 + ["PortScan"] * 10,
            }
        )
        sug = ae.suggest_column_mapping(raw.columns.tolist())
        self.assertEqual(sug["Label"], "attack_cat")
        self.assertEqual(sug["Protocol"], "proto")
        self.assertEqual(sug["Packet_Size"], "pkt_len")

        mapped = ae.apply_column_mapping(raw, sug, benign_value="BENIGN")
        self.assertEqual(set(mapped["Label"].unique()), {0, 1})
        self.assertEqual(int((mapped["Label"] == 0).sum()), 20)

        with self.assertRaises(ValueError):
            ae.apply_column_mapping(raw, {"Protocol": "proto"})

    def test_ablation_variants(self) -> None:
        df = _make_synthetic_df(n=120, with_signal=True)
        res = ae.run_ablation(
            df,
            feature_subset="baseline",
            port_encoding="buckets",
            flags_strategy="indicator",
            split_strategy="device_group",
            include_svm=True,
        )
        models = [r["Model"] for r in res["results"]]
        self.assertIn("RBF SVM", models)
        self.assertIn("Src_Port_Bucket", res["config"]["active_cat_cols"])

        no_dev = df.drop(columns=["Device_Type"])
        with self.assertRaises(ValueError):
            ae.run_ablation(no_dev, split_strategy="device_group")

    def test_ton_iot_engineered_precision_and_no_ports(self) -> None:
        ton = ae.load_ton_iot_dataset()
        self.assertEqual(len(ton), 20000)

        audit = ae.compute_signal_and_protocol_audit(ton)
        self.assertEqual(audit["udp_with_tcp_flags"], 0)
        self.assertEqual(audit["significant_count"], 15)
        self.assertEqual(audit["total_tested"], 15)
        self.assertGreater(audit["packet_payload_spearman"], 0.60)

        checks = ae.run_verification_checks(ton, signal_audit=audit)
        by_name = {c["criterion"]: c["status"] for c in checks["checks"]}
        self.assertEqual(by_name["Feature-Label Statistical Signal"], "PASS")
        self.assertEqual(by_name["Packet_Size vs Payload Coupling"], "PASS")
        self.assertEqual(by_name["Label Semantics & Capture Provenance"], "PASS")

        res = ae.run_ablation(
            ton,
            feature_subset="no_ports",
            engineer_features=True,
            precision_mode="f05_precision",
            include_advanced=True,
        )
        self.assertNotIn("Src_Port", res["config"]["active_num_cols"])
        self.assertNotIn("Dst_Port", res["config"]["active_num_cols"])
        self.assertNotIn("Dst_Port_Bucket", res["config"]["active_cat_cols"])
        by_model = {r["Model"]: r for r in res["results"]}
        self.assertIn("HistGradientBoosting", by_model)
        self.assertIn("MLP Neural Net", by_model)
        self.assertIn("Voting Ensemble", by_model)
        self.assertGreater(by_model["Voting Ensemble"]["Precision"], 0.995)
        self.assertGreater(by_model["Voting Ensemble"]["Threshold"], 0.50)
        self.assertGreater(by_model["Logistic Regression"]["Precision"], 0.985)


class ServerEndpointTests(unittest.TestCase):
    def tearDown(self) -> None:
        server.select_dataset(server.SelectDatasetRequest(dataset_key="ton_iot"))

    def test_bootstrap_eda_and_confusion_matrix(self) -> None:
        ton_init = server.get_bootstrap()
        self.assertEqual(ton_init["dataset_meta"]["dataset_key"], "ton_iot")
        self.assertEqual(ton_init["dataset_meta"]["rows"], 20000)
        self.assertEqual(len(ton_init["signal_audit"]["feature_tests"]), 15)
        self.assertIn("contrast_summary", ton_init)
        self.assertEqual(
            (ton_init["confusion_matrix"]["tn"], ton_init["confusion_matrix"]["fp"], ton_init["confusion_matrix"]["fn"], ton_init["confusion_matrix"]["tp"]),
            (946, 2, 12, 3040),
        )

        boot = server.reset_dataset()
        self.assertEqual(boot["dataset_meta"]["rows"], 10000)
        self.assertEqual(boot["verification"]["summary"]["total"], 18)
        self.assertEqual(len(boot["signal_audit"]["feature_tests"]), 8)

        eda = server.get_filtered_eda(device="Smart Camera", protocol="TCP")
        self.assertGreater(eda["filtered_rows"], 0)
        self.assertLess(eda["filtered_rows"], 1000)

        cm = server.get_confusion_matrix(model="Random Forest", split="stratified")
        self.assertEqual((cm["tn"], cm["fp"], cm["fn"], cm["tp"]), (584, 439, 552, 425))

    def test_upload_recompute_mapping_and_reset(self) -> None:
        df = _make_synthetic_df(n=160, with_signal=True, include_ts=False)
        raw = df.rename(columns={"Protocol": "proto", "Packet_Size": "pkt_len", "Label": "attack"})
        raw["attack"] = np.where(raw["attack"] == 0, "BENIGN", "Attack")

        buf = io.BytesIO()
        raw.to_csv(buf, index=False)
        buf.seek(0)
        prev = asyncio.run(server.preview_columns(UploadFile(filename="ext.csv", file=buf)))
        self.assertFalse(prev["exact_schema_ready"])
        self.assertEqual(prev["suggested_mapping"]["Protocol"], "proto")

        buf.seek(0)
        up = asyncio.run(
            server.upload_dataset(
                UploadFile(filename="ext.csv", file=buf),
                mapping_json=json.dumps(prev["suggested_mapping"]),
                benign_value="BENIGN",
            )
        )
        self.assertTrue(up["dataset_meta"]["is_custom"])
        self.assertFalse(up["dataset_meta"]["split_summary"]["has_temporal"])
        self.assertEqual(up["results"]["temporal"], [])
        rf = next(r for r in up["results"]["stratified"] if r["Model"] == "Random Forest")
        self.assertGreater(rf["ROC_AUC"], 0.90)

        rst = server.reset_dataset()
        self.assertFalse(rst["dataset_meta"]["is_custom"])
        self.assertEqual(rst["dataset_meta"]["rows"], 10000)

    def test_upload_rejects_non_binary_target(self) -> None:
        df = _make_synthetic_df(n=60)
        df.loc[0, "Label"] = 7
        buf = io.BytesIO()
        df.to_csv(buf, index=False)
        buf.seek(0)
        with self.assertRaises(HTTPException) as ctx:
            asyncio.run(server.upload_dataset(UploadFile(filename="bad.csv", file=buf)))
        self.assertEqual(ctx.exception.status_code, 400)

    def test_select_ton_iot_confusion_and_export(self) -> None:
        ton_boot = server.select_dataset(server.SelectDatasetRequest(dataset_key="ton_iot"))
        self.assertEqual(ton_boot["dataset_meta"]["dataset_key"], "ton_iot")
        self.assertEqual(ton_boot["dataset_meta"]["rows"], 20000)
        self.assertGreater(ton_boot["confusion_matrix"]["metrics"]["Precision"], 0.995)

        csv_resp = server.export_best_results(format="csv")
        self.assertIn("Voting Ensemble", csv_resp.body.decode("utf-8"))
        json_resp = server.export_best_results(format="json")
        self.assertEqual(json.loads(json_resp.body.decode("utf-8"))["dataset_key"], "ton_iot")

        rst = server.select_dataset(server.SelectDatasetRequest(dataset_key="default_kaggle"))
        self.assertEqual(rst["dataset_meta"]["dataset_key"], "default_kaggle")
        self.assertEqual(rst["dataset_meta"]["rows"], 10000)

    def test_live_predict_sample_and_export(self) -> None:
        server.select_dataset(server.SelectDatasetRequest(dataset_key="ton_iot"))
        pred = server.predict_sample(
            server.PredictSampleRequest(
                model_name="Voting Ensemble",
                filter_mode="errors",
                limit=20,
            )
        )
        self.assertEqual(pred["n_test"], 4000)
        self.assertEqual((pred["tn"], pred["fp"], pred["fn"], pred["tp"]), (946, 2, 12, 3040))
        self.assertEqual(len(pred["sample_rows"]), 14)
        self.assertTrue(all(r["Verdict"] in {"FP", "FN"} for r in pred["sample_rows"]))

        exp = server.export_predictions()
        lines = exp.body.decode("utf-8").strip().splitlines()
        self.assertEqual(len(lines), 4001)

    def test_suggest_mapping_excludes_attack_category_leakage(self) -> None:
        df = _make_synthetic_df(n=80)
        df = df.rename(columns={"Device_Type": "category", "Label": "attack"})
        mapping = ae.suggest_column_mapping(list(df.columns))
        self.assertIsNone(mapping["Device_Type"])
        self.assertEqual(mapping["Label"], "attack")
        mapped = ae.apply_column_mapping(df, mapping)
        self.assertNotIn("Device_Type", mapped.columns)
        self.assertIn("Attack_Type", mapped.columns)
        feats, cats, _ = ae._active_columns(mapped)
        self.assertNotIn("Attack_Type", feats)
        self.assertNotIn("Attack_Type", cats)

    def test_safe_extra_numeric_features_and_id_denylist(self) -> None:
        df = _make_synthetic_df(n=80)
        df["id"] = np.arange(len(df))
        df["pkSeqID"] = np.arange(len(df)) + 100
        df["Flow_Rate"] = np.linspace(1.5, 99.5, len(df))
        df["IAT_Mean"] = np.linspace(0.01, 0.99, len(df))
        mapping = ae.suggest_column_mapping(list(df.columns))
        mapped = ae.apply_column_mapping(df, mapping)
        feats, _, nums = ae._active_columns(mapped)
        self.assertIn("Flow_Rate", nums)
        self.assertIn("IAT_Mean", nums)
        self.assertIn("Flow_Rate", feats)
        self.assertNotIn("id", mapped.columns)
        self.assertNotIn("pkSeqID", mapped.columns)


if __name__ == "__main__":
    unittest.main()
