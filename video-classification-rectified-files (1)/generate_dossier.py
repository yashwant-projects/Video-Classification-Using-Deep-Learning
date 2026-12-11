import os
import json
from fpdf import FPDF
from datetime import datetime

PROJECT_ROOT = os.getcwd()
CM_PATH = os.path.join(PROJECT_ROOT, "confusion_matrix.png")
EVAL_PATH = os.path.join(PROJECT_ROOT, "models", "evaluation_metrics.json")
OUTPUT_PDF = os.path.join(PROJECT_ROOT, "SIH_Civilian_Safety_Dossier.pdf")

STUDENT_NAME = "Yashwant Sushil"
INSTITUTION = "Shri Shankaracharya Institute of Professional Management and Technology"


class PDF(FPDF):
    def header(self):
        self.set_font("Arial", "B", 15)
        self.cell(0, 10, "Video Classification & Safety AI Dossier", 0, 1, "C")
        self.set_font("Arial", "I", 10)
        self.cell(0, 5, f"Prepared by: {STUDENT_NAME} | {INSTITUTION}", 0, 1, "C")
        self.cell(0, 5, f"Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M')}", 0, 1, "C")
        self.ln(8)

    def chapter_title(self, title):
        self.set_font("Arial", "B", 12)
        self.set_fill_color(220, 232, 248)
        self.cell(0, 8, title, 0, 1, "L", 1)
        self.ln(3)

    def chapter_body(self, text):
        self.set_font("Arial", "", 11)
        self.multi_cell(0, 6, text)
        self.ln(4)


def generate_report():
    if not os.path.exists(EVAL_PATH):
        raise FileNotFoundError(
            f"Missing {EVAL_PATH}. Run 'python evaluate_model.py' before generating the PDF dossier."
        )

    with open(EVAL_PATH, "r", encoding="utf-8") as f:
        m = json.load(f)

    pdf = PDF()
    pdf.add_page()

    pdf.chapter_title("1. Rectified Hybrid Architecture & Methodology")
    pdf.chapter_body(
        "The production pipeline fuses three complementary signals to prevent domain-shift false alarms:\n"
        "- Semantic Stream: OpenAI CLIP ViT-B/32 multi-prompt zero-shot text-image ensemble on clean center-cropped 224x224 RGB frames (0% black letterbox bars).\n"
        "- Temporal Stream: Compact calibrated 1-layer Bidirectional LSTM with Temporal Attention + Mean/Max Pooling on L2-normalized CLIP sequences.\n"
        "- Spatial Stream: Cached Ultralytics YOLOv8 object gating, multi-frame edged-weapon verification, and virtual-fence tracking."
    )

    pdf.chapter_title("2. Leak-Free Group Split & Domain Integrity")
    pdf.chapter_body(
        f"Dataset splits enforce strict UCF101 gXX source-video grouping across Train / Val / Test (70/15/15), "
        f"eliminating clip-level data leakage. Holdout evaluation was executed strictly on {m['total_test_samples']} "
        f"unseen test videos that were never touched during training or early stopping."
    )

    pdf.chapter_title("3. Verified Holdout Test Metrics")
    pdf.chapter_body(
        f"- Holdout Test Accuracy: {m['test_accuracy_pct']:.2f}% ({m['correct_samples']}/{m['total_test_samples']})\n"
        f"- Macro ROC-AUC: {m['macro_auc']:.4f}\n"
        f"- Macro Recall (Sensitivity): {m['macro_recall']:.4f}\n"
        f"- Expected Calibration Error (ECE): {m['ece']:.4f} (Temperature T={m['temperature']})\n"
        f"- False-Violence Rate (FVR): {m['false_violence_rate_pct']:.2f}% on non-violent holdout clips"
    )

    pdf.chapter_title("4. Diagnostic Confusion Matrix")
    if os.path.exists(CM_PATH):
        pdf.image(CM_PATH, x=15, w=175)
    else:
        pdf.chapter_body("[Warning] confusion_matrix.png not found. Run evaluate_model.py first.")

    pdf.output(OUTPUT_PDF, "F")
    print(f"[SUCCESS] Verified PDF Dossier saved -> {OUTPUT_PDF}")


if __name__ == "__main__":
    generate_report()
