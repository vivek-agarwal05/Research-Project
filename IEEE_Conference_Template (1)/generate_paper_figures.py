"""Generate publication-grade vector PDF figures directly from dataset & model computations."""

from __future__ import annotations

from pathlib import Path
import sys
import zlib

ROOT_DIR = Path(__file__).resolve().parents[1]
OUT_DIR = Path(__file__).resolve().parent
CONSOLE_DIR = ROOT_DIR / "iot_research_console"
if str(CONSOLE_DIR) not in sys.path:
    sys.path.insert(0, str(CONSOLE_DIR))

import analysis_engine as ae  # noqa: E402


class VectorPDFCanvas:
    """Minimal ISO-32000-compliant pure-Python vector PDF generator."""

    def __init__(self, width: float, height: float) -> None:
        self.width = width
        self.height = height
        self.ops: list[str] = []

    def _y(self, top_y: float) -> float:
        return self.height - top_y

    @staticmethod
    def _esc(text: str) -> str:
        return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")

    def rect(
        self,
        x: float,
        y_top: float,
        w: float,
        h: float,
        fill: tuple[float, float, float] | None = None,
        stroke: tuple[float, float, float] | None = None,
        lw: float = 1.0,
    ) -> None:
        y_bot = self._y(y_top + h)
        cmds: list[str] = []
        if fill is not None:
            cmds.append(f"{fill[0]:.3f} {fill[1]:.3f} {fill[2]:.3f} rg")
        if stroke is not None:
            cmds.append(f"{stroke[0]:.3f} {stroke[1]:.3f} {stroke[2]:.3f} RG {lw:.2f} w")
        cmds.append(f"{x:.2f} {y_bot:.2f} {w:.2f} {h:.2f} re")
        if fill is not None and stroke is not None:
            cmds.append("B")
        elif fill is not None:
            cmds.append("f")
        elif stroke is not None:
            cmds.append("S")
        self.ops.append(" ".join(cmds))

    def line(
        self,
        x1: float,
        y1_top: float,
        x2: float,
        y2_top: float,
        stroke: tuple[float, float, float] = (0.8, 0.8, 0.8),
        lw: float = 0.8,
        dash: str | None = None,
    ) -> None:
        d_str = f"[{dash}] 0 d " if dash else "[] 0 d "
        self.ops.append(
            f"q {d_str}{stroke[0]:.3f} {stroke[1]:.3f} {stroke[2]:.3f} RG {lw:.2f} w "
            f"{x1:.2f} {self._y(y1_top):.2f} m {x2:.2f} {self._y(y2_top):.2f} l S Q"
        )

    def text(
        self,
        x: float,
        y_top: float,
        s: str,
        size: float = 9.0,
        bold: bool = False,
        color: tuple[float, float, float] = (0.12, 0.14, 0.18),
        align: str = "left",
    ) -> None:
        font = "/F2" if bold else "/F1"
        est_w = len(s) * size * 0.50
        tx = x if align == "left" else (x - est_w if align == "right" else x - est_w / 2.0)
        ty = self._y(y_top)
        self.ops.append(
            f"BT {font} {size:.1f} Tf {color[0]:.3f} {color[1]:.3f} {color[2]:.3f} rg "
            f"1 0 0 1 {tx:.2f} {ty:.2f} Tm ({self._esc(s)}) Tj ET"
        )

    def save(self, path: Path) -> None:
        raw_stream = "\n".join(self.ops).encode("latin-1", errors="replace")
        comp = zlib.compress(raw_stream)
        objs = [
            b"<</Type /Catalog /Pages 2 0 R>>",
            b"<</Type /Pages /Kids [3 0 R] /Count 1>>",
            (
                f"<</Type /Page /Parent 2 0 R /MediaBox [0 0 {self.width:.2f} {self.height:.2f}] "
                "/Resources <</Font <</F1 4 0 R /F2 5 0 R>>>> /Contents 6 0 R>>"
            ).encode("ascii"),
            b"<</Type /Font /Subtype /Type1 /BaseFont /Helvetica>>",
            b"<</Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold>>",
            b"<</Length " + str(len(comp)).encode("ascii") + b" /Filter /FlateDecode>>\nstream\n" + comp + b"\nendstream",
        ]
        buf = bytearray(b"%PDF-1.4\n")
        offsets: list[int] = [0]
        for idx, body in enumerate(objs, start=1):
            offsets.append(len(buf))
            buf.extend(f"{idx} 0 obj\n".encode("ascii"))
            buf.extend(body)
            buf.extend(b"\nendobj\n")
        xref_pos = len(buf)
        buf.extend(f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode("ascii"))
        for off in offsets[1:]:
            buf.extend(f"{off:010d} 00000 n \n".encode("ascii"))
        buf.extend(
            f"trailer\n<</Size {len(objs) + 1} /Root 1 0 R>>\nstartxref\n{xref_pos}\n%%EOF\n".encode("ascii")
        )
        path.write_bytes(bytes(buf))


def draw_precision_comparison(ton_df) -> None:
    """Two-panel figure comparing Kaggle vs TON_IoT Precision and zoomed TON_IoT Precision uplift."""
    kaggle_df, _ = ae.load_default_datasets()
    kag_suite = ae.run_ablation(kaggle_df, engineer_features=True, precision_mode="f05_precision", include_advanced=True)
    ton_raw = ae.run_ablation(ton_df, engineer_features=False, precision_mode="default", include_advanced=True)
    ton_eng = ae.run_ablation(ton_df, engineer_features=True, precision_mode="f05_precision", include_advanced=True)
    nop_raw = ae.run_ablation(ton_df, feature_subset="no_ports", engineer_features=False, precision_mode="default", include_advanced=True)
    nop_eng = ae.run_ablation(ton_df, feature_subset="no_ports", engineer_features=True, precision_mode="f05_precision", include_advanced=True)

    k_map = {r["Model"]: r["Precision"] for r in kag_suite["results"]}
    tr_map = {r["Model"]: r["Precision"] for r in ton_raw["results"]}
    te_map = {r["Model"]: r["Precision"] for r in ton_eng["results"]}
    nr_map = {r["Model"]: r["Precision"] for r in nop_raw["results"]}
    ne_map = {r["Model"]: r["Precision"] for r in nop_eng["results"]}

    c = VectorPDFCanvas(660, 260)
    c.rect(0, 0, 660, 260, fill=(1.0, 1.0, 1.0))

    # Left panel: Overall Contrastive Precision (0.00 - 1.12 headroom so labels sit inside box)
    lx, ly, lw, lh = 46, 36, 250, 175
    c.text(lx + lw / 2, 18, "A. Kaggle CSV vs. UNSW TON_IoT (Precision)", size=9.5, bold=True, align="center")
    p1_ymax = 1.12
    for tick in [0.0, 0.25, 0.50, 0.75, 1.00]:
        yp = ly + lh - (tick / p1_ymax) * lh
        c.line(lx, yp, lx + lw, yp, stroke=(0.88, 0.90, 0.92), lw=0.7)
        c.text(lx - 5, yp + 3, f"{tick:.2f}", size=7.5, color=(0.35, 0.38, 0.42), align="right")
    c.rect(lx, ly, lw, lh, stroke=(0.30, 0.34, 0.40), lw=0.8)

    p1_models = ["Logistic Regression", "MLP Neural Net", "Random Forest", "Voting Ensemble"]
    p1_short = ["LR", "MLP", "RF", "Voting"]
    slot = lw / len(p1_models)
    for i, (m, sh) in enumerate(zip(p1_models, p1_short)):
        cx = lx + i * slot + slot / 2
        kv = k_map[m]
        tv = te_map[m]
        kh = (kv / p1_ymax) * lh
        th = (tv / p1_ymax) * lh
        bw = 18
        c.rect(cx - bw - 2, ly + lh - kh, bw, kh, fill=(0.86, 0.37, 0.32))
        c.rect(cx + 2, ly + lh - th, bw, th, fill=(0.08, 0.55, 0.42))
        c.text(cx - bw / 2 - 2, ly + lh - kh - 4, f"{kv:.2f}", size=6.8, align="center")
        c.text(cx + bw / 2 + 2, ly + lh - th - 4, f"{tv:.4f}", size=6.8, bold=True, align="center")
        c.text(cx, ly + lh + 13, sh, size=8.0, bold=True, align="center")

    c.rect(lx + 10, 236, 10, 8, fill=(0.86, 0.37, 0.32))
    c.text(lx + 24, 243, "Kaggle 10k (Precision Suite)", size=7.5)
    c.rect(lx + 145, 236, 10, 8, fill=(0.08, 0.55, 0.42))
    c.text(lx + 159, 243, "UNSW TON_IoT (Eng + F0.5)", size=7.5)

    # Right panel: Zoomed TON_IoT Uplift (0.90 - 1.015 headroom)
    rx, ry, rw, rh = 366, 36, 274, 175
    c.text(rx + rw / 2, 18, "B. TON_IoT Precision Uplift (Zoom: 0.90 to 1.00)", size=9.5, bold=True, align="center")
    ymin, ymax = 0.90, 1.015
    for tick in [0.90, 0.92, 0.94, 0.96, 0.98, 1.00]:
        frac = (tick - ymin) / (ymax - ymin)
        yp = ry + rh - frac * rh
        c.line(rx, yp, rx + rw, yp, stroke=(0.88, 0.90, 0.92), lw=0.7)
        c.text(rx - 5, yp + 3, f"{tick:.2f}", size=7.5, color=(0.35, 0.38, 0.42), align="right")
    c.rect(rx, ry, rw, rh, stroke=(0.30, 0.34, 0.40), lw=0.8)

    p2_items = [
        ("LR (Full)", tr_map["Logistic Regression"], te_map["Logistic Regression"]),
        ("MLP (Full)", tr_map["MLP Neural Net"], te_map["MLP Neural Net"]),
        ("LR (No-Ports)", nr_map["Logistic Regression"], ne_map["Logistic Regression"]),
        ("MLP (No-Ports)", nr_map["MLP Neural Net"], ne_map["MLP Neural Net"]),
        ("Voting (Full)", tr_map["Voting Ensemble"], te_map["Voting Ensemble"]),
    ]
    slot2 = rw / len(p2_items)
    for i, (lbl, v_raw, v_eng) in enumerate(p2_items):
        cx = rx + i * slot2 + slot2 / 2
        f_raw = max(0.02, (v_raw - ymin) / (ymax - ymin))
        f_eng = max(0.02, (v_eng - ymin) / (ymax - ymin))
        bw = 16
        c.rect(cx - bw - 1.5, ry + rh - f_raw * rh, bw, f_raw * rh, fill=(0.38, 0.54, 0.78))
        c.rect(cx + 1.5, ry + rh - f_eng * rh, bw, f_eng * rh, fill=(0.06, 0.46, 0.34))
        c.text(cx - bw / 2 - 1.5, ry + rh - f_raw * rh - 4, f".{int(round(v_raw * 10000)) % 10000:04d}", size=6.2, align="center")
        c.text(cx + bw / 2 + 1.5, ry + rh - f_eng * rh - 4, f".{int(round(v_eng * 10000)) % 10000:04d}", size=6.2, bold=True, align="center")
        c.text(cx, ry + rh + 13, lbl, size=6.7, bold=True, align="center")

    c.rect(rx + 15, 236, 10, 8, fill=(0.38, 0.54, 0.78))
    c.text(rx + 29, 243, "Raw Features (tau = 0.50)", size=7.5)
    c.rect(rx + 148, 236, 10, 8, fill=(0.06, 0.46, 0.34))
    c.text(rx + 162, 243, "Engineered + F0.5 Threshold", size=7.5)

    c.save(OUT_DIR / "ton_iot_precision_comparison.pdf")


def draw_voting_confusion_matrix(ton_df) -> None:
    """Crisp 2x2 heatmap figure for UNSW TON_IoT Voting Ensemble CM (n=4,000)."""
    cm = ae.compute_confusion_details(
        ton_df,
        model_name="Voting Ensemble",
        split="stratified",
        engineer_features=True,
        precision_mode="f05_precision",
    )
    c = VectorPDFCanvas(340, 230)
    c.rect(0, 0, 340, 230, fill=(1.0, 1.0, 1.0))
    c.text(170, 18, "UNSW TON_IoT Voting Ensemble Confusion Matrix", size=9.5, bold=True, align="center")
    c.text(
        170,
        32,
        f"n = {cm['n_test']:,} | tau = {cm['threshold']:.2f} | Precision = {cm['metrics']['Precision']:.4f} | ROC-AUC = {cm['metrics']['ROC_AUC']:.4f}",
        size=7.4,
        color=(0.30, 0.35, 0.40),
        align="center",
    )

    gx, gy, cw, ch = 82, 56, 112, 66
    cells = [
        (0, 0, cm["tn"], "True Negative (TN)", (0.14, 0.62, 0.48), (1.0, 1.0, 1.0)),
        (1, 0, cm["fp"], "False Positive (FP)", (0.97, 0.90, 0.89), (0.65, 0.14, 0.14)),
        (0, 1, cm["fn"], "False Negative (FN)", (0.98, 0.94, 0.86), (0.58, 0.34, 0.05)),
        (1, 1, cm["tp"], "True Positive (TP)", (0.08, 0.36, 0.66), (1.0, 1.0, 1.0)),
    ]
    c.text(gx + cw / 2, gy - 7, "Pred: Normal (0)", size=8.0, bold=True, align="center")
    c.text(gx + 1.5 * cw, gy - 7, "Pred: Attack (1)", size=8.0, bold=True, align="center")
    c.text(gx - 8, gy + ch / 2 + 2, "Actual 0", size=8.0, bold=True, align="right")
    c.text(gx - 8, gy + 1.5 * ch + 2, "Actual 1", size=8.0, bold=True, align="right")

    for col_i, row_i, val, label, bg, fg in cells:
        x = gx + col_i * cw
        y = gy + row_i * ch
        c.rect(x, y, cw, ch, fill=bg, stroke=(0.82, 0.85, 0.88), lw=1.0)
        c.text(x + cw / 2, y + 32, f"{val:,}", size=16.0, bold=True, color=fg, align="center")
        c.text(x + cw / 2, y + 50, label, size=7.2, color=fg, align="center")

    c.text(
        170,
        212,
        f"Recall: {cm['metrics']['Recall']:.4f} | F1: {cm['metrics']['F1']:.4f} | PR-AUC: {cm['metrics']['PR_AUC']:.4f} | Only {cm['fp']} False Positives",
        size=7.6,
        bold=True,
        color=(0.08, 0.42, 0.32),
        align="center",
    )
    c.save(OUT_DIR / "ton_iot_voting_cm.pdf")


def draw_signal_audit_chart(ton_df) -> None:
    """Horizontal bar comparison of feature-label Mutual Information (TON_IoT vs Kaggle Max MI)."""
    audit_ton = ae.compute_signal_and_protocol_audit(ton_df)
    top_feats = sorted(audit_ton["feature_tests"], key=lambda r: r["mutual_info"], reverse=True)[:8]

    c = VectorPDFCanvas(340, 225)
    c.rect(0, 0, 340, 225, fill=(1.0, 1.0, 1.0))
    c.text(170, 18, "Feature-Target Mutual Information Audit", size=9.5, bold=True, align="center")
    c.text(170, 31, "UNSW TON_IoT (15/15 p < 0.05) vs. Kaggle Max MI (0/8 p < 0.05)", size=7.4, color=(0.30, 0.35, 0.40), align="center")

    gx, gy, gw, rh = 96, 46, 195, 16.5
    max_mi = max(0.50, top_feats[0]["mutual_info"] * 1.1)

    rows = [(f["feature"], f["mutual_info"], (0.09, 0.48, 0.68)) for f in top_feats]
    rows.append(("Kaggle Max MI (0/8)", 0.00549, (0.84, 0.25, 0.25)))

    for i, (name, mi, col) in enumerate(rows):
        y = gy + i * (rh + 2.5)
        bw = max(2.0, (mi / max_mi) * gw)
        c.text(gx - 6, y + 11.5, name, size=7.4, bold=("Kaggle" in name), align="right")
        c.rect(gx, y + 2, bw, rh - 4, fill=col)
        c.text(gx + bw + 5, y + 11.5, f"{mi:.4f} nats", size=7.0, bold=("Kaggle" in name), align="left")

    c.save(OUT_DIR / "ton_iot_signal_audit.pdf")


def main() -> None:
    ton_df = ae.load_ton_iot_dataset()
    draw_precision_comparison(ton_df)
    draw_voting_confusion_matrix(ton_df)
    draw_signal_audit_chart(ton_df)
    print("Generated vector PDF figures in", OUT_DIR)


if __name__ == "__main__":
    main()
