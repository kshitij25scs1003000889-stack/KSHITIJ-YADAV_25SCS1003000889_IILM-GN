# ============================================================
# TumorSense - AI Tumor Detection System
# Student   : Kshitij Yadav | Roll No: 1003000889 | 1CSE22
# College   : IILM University, Greater Noida
# Supervisor: Mr. Shantanu Bindewari
# Course    : Intro to AI & ML | B.Tech CSE (AI & ML) | 2025-26
# ============================================================

# tkinter    : builds the GUI window, buttons, labels, dropdowns
# pandas     : creates a DataFrame (table) from user input
# joblib     : loads saved model.pkl and scaler.pkl
# matplotlib : draws graphs
# seaborn    : better-looking heatmaps
# sklearn    : confusion matrix, ROC curve, metrics, scaler

import tkinter as tk
from tkinter import messagebox
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import numpy as np
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, roc_curve, auc

# ============================================================
# LOAD MODEL FILES
# model.pkl  = trained Logistic Regression model
# scaler.pkl = MinMaxScaler that normalizes input to 0-1 range
# ============================================================
model  = joblib.load("model.pkl")
scaler = joblib.load("scaler.pkl")

# Student info used in graph titles
STUDENT_NAME = "Kshitij Yadav"
ROLL_NO      = "1003000889"
CLASS        = "1CSE22"
UNIVERSITY   = "IILM University, Greater Noida"
SUPERVISOR   = "Mr. Shantanu Bindewari"

# Reported metrics from the project report (Logistic Regression)
ACC  = 86.39
PREC = 88.66
REC  = 94.16
F1   = 91.33
AUC_SCORE = 0.934

# ============================================================
# COLORS  (UI chrome)
# ============================================================
BG    = "#0d1117"
CARD  = "#161b22"
CYAN  = "#00c6ff"
GREEN = "#23d18b"
RED   = "#ff4f4f"
WHITE = "#e6edf3"
GRAY  = "#8b949e"
BLUE  = "#0d2035"

# ============================================================
# REPORT-STYLE GRAPH THEME
# Matches the white-background, bold-title style in the Word doc
# ============================================================
def apply_report_theme():
    plt.rcParams.update({
        "figure.facecolor":  "white",
        "axes.facecolor":    "white",
        "axes.edgecolor":    "black",
        "axes.titlecolor":   "black",
        "axes.labelcolor":   "black",
        "axes.titlesize":    14,
        "axes.titleweight":  "bold",
        "axes.labelsize":    12,
        "axes.labelweight":  "bold",
        "xtick.color":       "black",
        "ytick.color":       "black",
        "xtick.labelsize":   11,
        "ytick.labelsize":   11,
        "text.color":        "black",
        "font.family":       "DejaVu Sans",
        "axes.grid":         True,
        "grid.color":        "#cccccc",
        "grid.linewidth":    0.8,
        "grid.linestyle":    "--",
        "legend.facecolor":  "white",
        "legend.edgecolor":  "black",
        "legend.fontsize":   11,
        "figure.dpi":        110,
    })

# Report colours — match the Word doc exactly
COL_MALIGNANT = "#e05c4e"   # salmon-red  (Malignant)
COL_BENIGN    = "#3cb96a"   # green       (Benign)

# ============================================================
# HELPER: load & encode the dataset
# ============================================================
def load_data():
    df = pd.read_csv("TumorSense.csv")
    le = LabelEncoder()
    for col in ['Gender', 'City', 'Family_History',
                'Smoking_Habit', 'Alcohol_Consumption', 'Tumor_Type']:
        df[col] = le.fit_transform(df[col])
    return df

# ============================================================
# HELPER: prepare model evaluation data
# ============================================================
def get_test_predictions():
    df = load_data()
    if 'Patient_ID' in df.columns:
        df.drop('Patient_ID', axis=1, inplace=True)

    sc = MinMaxScaler()
    nc = ['Age', 'BMI', 'Blood_Pressure', 'Tumor_Size_mm',
          'Tumor_Area', 'MRI_Result_Score', 'CT_Result_Score']
    df[nc] = sc.fit_transform(df[nc])

    X = df.drop('Tumor_Type', axis=1)
    y = df['Tumor_Type']

    _, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    return y_test, y_pred, y_prob

# ============================================================
# GRAPH 1 — Class Distribution  (matches Figure 1 in report)
# Red bar for Malignant (1369), green bar for Benign (431)
# White background, bold black title, count labels on top
# ============================================================
def graph_class_distribution():
    apply_report_theme()
    df = load_data()

    fig, ax = plt.subplots(figsize=(7, 5))
    fig.canvas.manager.set_window_title("Graph 1 - Class Distribution")

    # Report order: Malignant first, Benign second
    labels = ["Malignant", "Benign"]
    # Tumor_Type encoding: 1=Malignant, 0=Benign (after LabelEncoder)
    malignant_count = (df['Tumor_Type'] == 1).sum()
    benign_count    = (df['Tumor_Type'] == 0).sum()
    counts = [malignant_count, benign_count]
    colors = [COL_MALIGNANT, COL_BENIGN]

    bars = ax.bar(labels, counts, color=colors, width=0.45,
                  edgecolor="black", linewidth=0.8)

    for bar, v in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 10,
                str(v), ha='center', fontsize=13,
                color="black", fontweight="bold")

    ax.set_title("Figure 1: Class Distribution of Tumor Types")
    ax.set_ylabel("Number of Records")
    ax.set_xlabel("Tumor Type")
    ax.set_ylim(0, max(counts) * 1.15)
    fig.tight_layout(pad=2.0)
    plt.show()


# ============================================================
# GRAPH 2 — Correlation Heatmap  (matches Figure 2 in report)
# Lower-triangle heatmap, blue-white-red diverging palette
# ============================================================
def graph_age_distribution():
    apply_report_theme()
    df = load_data()

    # Use the same numeric columns shown in the report heatmap
    num_cols = ['Age', 'BMI', 'Blood_Pressure', 'Tumor_Size_mm',
                'Tumor_Area', 'MRI_Result_Score', 'CT_Result_Score',
                'Smoothness_Score', 'Compactness_Score']

    # Keep only columns that exist
    num_cols = [c for c in num_cols if c in df.columns]
    corr = df[num_cols].corr()

    # Lower triangle mask (hide upper triangle)
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)

    fig, ax = plt.subplots(figsize=(9, 7))
    fig.canvas.manager.set_window_title("Graph 2 - Correlation Heatmap")

    sns.heatmap(corr,
                mask=mask,
                annot=True, fmt=".2f",
                cmap="RdBu_r",
                center=0,
                linewidths=0.5,
                linecolor="white",
                ax=ax,
                annot_kws={"size": 9})

    ax.set_title("Figure 2: Correlation Heatmap of Numerical Features")
    fig.tight_layout(pad=2.0)
    plt.show()


# ============================================================
# GRAPH 3 — Age Distribution by Tumor Type  (matches Figure 3)
# Stacked histogram, salmon-red + green, white background
# ============================================================
def graph_tumor_size():
    apply_report_theme()
    df = load_data()

    fig, ax = plt.subplots(figsize=(9, 5))
    fig.canvas.manager.set_window_title("Graph 3 - Age Distribution by Tumor Type")

    bins = range(18, 90, 5)

    ax.hist(df[df['Tumor_Type'] == 1]['Age'],
            bins=bins, color=COL_MALIGNANT, alpha=0.85,
            label="Malignant", edgecolor="black", linewidth=0.5)
    ax.hist(df[df['Tumor_Type'] == 0]['Age'],
            bins=bins, color=COL_BENIGN, alpha=0.85,
            label="Benign", edgecolor="black", linewidth=0.5)

    ax.set_title("Figure 3: Age Distribution by Tumor Type")
    ax.set_xlabel("Age (Years)")
    ax.set_ylabel("Frequency")
    ax.legend()
    fig.tight_layout(pad=2.0)
    plt.show()


# ============================================================
# GRAPH 4 — Tumor Size Boxplot  (matches Figure 4 in report)
# Green box = Benign, red box = Malignant, white background
# ============================================================
def graph_confusion_matrix():
    apply_report_theme()
    df = load_data()

    fig, ax = plt.subplots(figsize=(7, 5))
    fig.canvas.manager.set_window_title("Graph 4 - Tumor Size Boxplot")

    bp = ax.boxplot(
        [df[df['Tumor_Type'] == 0]['Tumor_Size_mm'],
         df[df['Tumor_Type'] == 1]['Tumor_Size_mm']],
        patch_artist=True,
        tick_labels=["Benign", "Malignant"],
        medianprops=dict(color="black", linewidth=2.5),
        whiskerprops=dict(color="black", linewidth=1.2),
        capprops=dict(color="black", linewidth=1.5),
        flierprops=dict(marker='o', color="black",
                        markersize=4, alpha=0.5, markerfacecolor="gray")
    )
    bp['boxes'][0].set_facecolor(COL_BENIGN)
    bp['boxes'][0].set_alpha(0.85)
    bp['boxes'][1].set_facecolor(COL_MALIGNANT)
    bp['boxes'][1].set_alpha(0.85)

    ax.set_title("Figure 4: Tumor Size (mm) vs. Tumor Type")
    ax.set_ylabel("Tumor Size (mm)")
    ax.set_xlabel("Tumor Type")
    fig.tight_layout(pad=2.0)
    plt.show()


# ============================================================
# GRAPH 5 — Confusion Matrix  (matches Figure 5 in report)
# Blues colormap, white background, bold numbers only (no TN/FP labels)
# ============================================================
def graph_roc_curve():
    apply_report_theme()
    y_test, y_pred, _ = get_test_predictions()

    fig, ax = plt.subplots(figsize=(6, 5))
    fig.canvas.manager.set_window_title("Graph 5 - Confusion Matrix")

    cm = confusion_matrix(y_test, y_pred)
    acc = (cm[0, 0] + cm[1, 1]) / cm.sum() * 100

    sns.heatmap(cm,
                annot=True, fmt="d",
                cmap="Blues",
                linewidths=1, linecolor="white",
                xticklabels=["Predicted\nBenign", "Predicted\nMalignant"],
                yticklabels=["Actual\nBenign", "Actual\nMalignant"],
                ax=ax,
                annot_kws={"size": 16, "weight": "bold", "color": "black"})

    ax.set_title(f"Figure 5: Confusion Matrix - Logistic Regression\n(Accuracy: {acc:.1f}%)")
    fig.tight_layout(pad=2.0)
    plt.show()


# ============================================================
# GRAPH 6 — ROC Curve  (matches Figure 6 in report)
# Navy-blue curve, light-blue fill, dashed grey random classifier
# ============================================================
def graph_model_metrics():
    apply_report_theme()
    y_test, _, y_prob = get_test_predictions()

    fig, ax = plt.subplots(figsize=(7, 5))
    fig.canvas.manager.set_window_title("Graph 6 - ROC Curve")

    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_auc = auc(fpr, tpr)

    ax.plot(fpr, tpr, color="#1f6fbf", lw=2.5,
            label=f"Logistic Regression (AUC = {roc_auc:.3f})")
    ax.fill_between(fpr, tpr, alpha=0.12, color="#1f6fbf")
    ax.plot([0, 1], [0, 1], '--', color="#888888", lw=1.8,
            label="Random Classifier")

    ax.set_title("Figure 6: ROC Curve - Logistic Regression")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend(loc="lower right", framealpha=1)
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    fig.tight_layout(pad=2.0)
    plt.show()


# ============================================================
# GRAPH PICKER WINDOW
# ============================================================
def open_graph_picker():
    picker = tk.Toplevel(window)
    picker.title("TumorSense — Select a Graph")
    picker.geometry("440x480")
    picker.configure(bg=BG)
    picker.resizable(False, False)

    tk.Frame(picker, bg=CYAN, height=2).pack(fill="x")
    hdr = tk.Frame(picker, bg=CARD, pady=10)
    hdr.pack(fill="x")
    tk.Label(hdr, text="Analytics Dashboard",
             font=("Courier New", 13, "bold"),
             bg=CARD, fg=CYAN).pack()
    tk.Label(hdr, text="Graphs match the project report style",
             font=("Courier New", 9),
             bg=CARD, fg=GRAY).pack()
    tk.Frame(picker, bg=CYAN, height=2).pack(fill="x")

    graphs = [
        ("📊  Graph 1 — Class Distribution",       graph_class_distribution),
        ("🔥  Graph 2 — Correlation Heatmap",       graph_age_distribution),
        ("📈  Graph 3 — Age Distribution",          graph_tumor_size),
        ("📦  Graph 4 — Tumor Size Boxplot",        graph_confusion_matrix),
        ("🔲  Graph 5 — Confusion Matrix",          graph_roc_curve),
        ("📉  Graph 6 — ROC Curve",                 graph_model_metrics),
    ]

    btn_area = tk.Frame(picker, bg=BG, padx=24, pady=14)
    btn_area.pack(fill="both", expand=True)

    for label, func in graphs:
        row = tk.Frame(btn_area, bg="#161b22", pady=1)
        row.pack(fill="x", pady=4)

        btn = tk.Button(row, text=label,
                        command=func,
                        font=("Courier New", 10),
                        bg="#161b22", fg=WHITE,
                        activebackground=BLUE,
                        activeforeground=CYAN,
                        relief="flat", bd=0,
                        padx=14, pady=9,
                        anchor="w", cursor="hand2")
        btn.pack(fill="x")

        btn.bind("<Enter>", lambda e, b=btn: b.config(bg=BLUE, fg=CYAN))
        btn.bind("<Leave>", lambda e, b=btn: b.config(bg="#161b22", fg=WHITE))

    tk.Label(picker,
             text=f"{STUDENT_NAME}  |  {ROLL_NO}  |  {UNIVERSITY}",
             font=("Courier New", 8),
             bg=BG, fg=GRAY).pack(pady=(0, 8))


# ============================================================
# PREDICT FUNCTION
# ============================================================
def predict():
    try:
        age  = float(entries["Age"].get())
        bmi  = float(entries["BMI"].get())
        bp   = float(entries["Blood Pressure"].get())
        size = float(entries["Tumor Size"].get())
        area = float(entries["Tumor Area"].get())
        mri  = float(entries["MRI Score"].get())
        ct   = float(entries["CT Score"].get())
    except ValueError:
        messagebox.showerror("Input Error", "All fields must be numbers.")
        return

    if age <= 0 or bmi <= 0 or bp <= 0 or size <= 0 or area <= 0:
        messagebox.showerror("Error", "Values must be greater than 0.")
        return
    if not (0 <= mri <= 1 and 0 <= ct <= 1):
        messagebox.showerror("Error", "MRI Score and CT Score must be between 0 and 1.")
        return

    family = 1 if family_var.get() == "Yes" else 0

    data = pd.DataFrame([[
        age, 0, 0, family, 0, 0,
        bmi, bp, size, 0, 0, area,
        0, 0, 0, 0, mri, ct
    ]], columns=[
        'Age', 'Gender', 'City', 'Family_History', 'Smoking_Habit',
        'Alcohol_Consumption', 'BMI', 'Blood_Pressure',
        'Tumor_Size_mm', 'Tumor_Texture', 'Tumor_Perimeter',
        'Tumor_Area', 'Smoothness_Score', 'Compactness_Score',
        'Symmetry_Score', 'Fractal_Dimension',
        'MRI_Result_Score', 'CT_Result_Score'
    ])

    scale_cols = ['Age', 'BMI', 'Blood_Pressure', 'Tumor_Size_mm',
                  'Tumor_Area', 'MRI_Result_Score', 'CT_Result_Score']
    data[scale_cols] = scaler.transform(data[scale_cols])

    prob   = model.predict_proba(data)[0]
    result = model.predict(data)[0]

    if result == 1:
        verdict_label.config(text="⚠  MALIGNANT TUMOR DETECTED", fg=RED)
    else:
        verdict_label.config(text="✔  BENIGN TUMOR — Low Risk", fg=GREEN)

    prob_label.config(
        text=f"Malignant: {prob[1]*100:.1f}%   |   Benign: {prob[0]*100:.1f}%"
    )


# ============================================================
# CLEAR FUNCTION
# ============================================================
def clear_all():
    for box in entries.values():
        box.delete(0, tk.END)
    family_var.set("No")
    verdict_label.config(text="—  Enter values and click Predict", fg=GRAY)
    prob_label.config(text="")


# ============================================================
# MAIN WINDOW
# ============================================================
window = tk.Tk()
window.title("TumorSense AI | Kshitij Yadav | IILM University")
window.resizable(True, True)
window.configure(bg=BG)
window.state('zoomed')

# --- Header ---
header = tk.Frame(window, bg=CARD, pady=8)
header.pack(fill="x")
tk.Label(header, text="TumorSense AI",
         font=("Courier New", 17, "bold"),
         bg=CARD, fg=CYAN).pack()
tk.Label(header,
         text=f"{STUDENT_NAME}  |  {ROLL_NO}  |  {CLASS}  |  {UNIVERSITY}",
         font=("Courier New", 8), bg=CARD, fg=GRAY).pack()
tk.Label(header,
         text=f"Supervisor: {SUPERVISOR}  |  Intro to AI & ML  |  2025-26",
         font=("Courier New", 8), bg=CARD, fg=GRAY).pack()
tk.Frame(window, height=2, bg=CYAN).pack(fill="x")

# --- Input Form ---
form = tk.Frame(window, bg=CARD, padx=18, pady=10)
form.pack(padx=18, pady=10, fill="x")

# Inner frame centered horizontally so fields stay centered in fullscreen
form_inner = tk.Frame(form, bg=CARD)
form_inner.pack(anchor="center")

tk.Label(form_inner, text="Patient & Clinical Parameters",
         font=("Courier New", 9, "bold"),
         bg=CARD, fg=CYAN).grid(row=0, column=0, columnspan=4,
                                 pady=(0, 6), sticky="w")

entries = {}

FIELDS = [
    ("Age (years)",      "Age",            0),
    ("BMI (kg/m²)",      "BMI",            2),
    ("Blood Pressure",   "Blood Pressure", 0),
    ("Tumor Size (mm)",  "Tumor Size",     2),
    ("Tumor Area (mm²)", "Tumor Area",     0),
    ("MRI Score (0-1)",  "MRI Score",      2),
    ("CT Score (0-1)",   "CT Score",       0),
]

for i, (label_text, key, col) in enumerate(FIELDS):
    row = (i // 2) + 1
    tk.Label(form_inner, text=label_text,
             font=("Courier New", 9), bg=CARD, fg=WHITE,
             width=17, anchor="w").grid(row=row, column=col,
                                        padx=(0, 3), pady=3)
    box = tk.Entry(form_inner, font=("Courier New", 9),
                   bg=BG, fg=WHITE, insertbackground=CYAN,
                   relief="flat", bd=4, width=10)
    box.grid(row=row, column=col + 1, padx=(0, 14), pady=3)
    entries[key] = box

tk.Label(form_inner, text="Family History",
         font=("Courier New", 9), bg=CARD, fg=WHITE,
         width=17, anchor="w").grid(row=5, column=2, padx=(0, 3), pady=3)
family_var = tk.StringVar(value="No")
tk.OptionMenu(form_inner, family_var, "Yes", "No").grid(row=5, column=3, pady=3)

# --- Result Display ---
result_frame = tk.Frame(window, bg=CARD, padx=18, pady=10)
result_frame.pack(padx=18, pady=(0, 8), fill="x")
tk.Label(result_frame, text="Prediction Output",
         font=("Courier New", 9, "bold"),
         bg=CARD, fg=CYAN).pack(anchor="w")
verdict_label = tk.Label(result_frame,
                          text="—  Enter values and click Predict",
                          font=("Courier New", 12, "bold"),
                          bg=CARD, fg=GRAY)
verdict_label.pack(pady=5)
prob_label = tk.Label(result_frame, text="",
                       font=("Courier New", 9), bg=CARD, fg=WHITE)
prob_label.pack()

# --- Metrics Strip ---
metrics_frame = tk.Frame(window, bg=CARD, padx=18, pady=8)
metrics_frame.pack(padx=18, pady=(0, 8), fill="x")
tk.Label(metrics_frame, text="Reported Metrics — Logistic Regression",
         font=("Courier New", 9, "bold"),
         bg=CARD, fg=CYAN).pack(anchor="w", pady=(0, 6))
metric_row = tk.Frame(metrics_frame, bg=CARD)
metric_row.pack(fill="x")
for name, value in [("Accuracy","86.39%"),("Precision","88.66%"),
                     ("Recall","94.16%"),("F1-Score","91.33%"),("AUC","0.934")]:
    box = tk.Frame(metric_row, bg=BLUE, padx=8, pady=6)
    box.pack(side="left", expand=True, fill="x", padx=3)
    tk.Label(box, text=value, font=("Courier New", 11, "bold"),
             bg=BLUE, fg=CYAN).pack()
    tk.Label(box, text=name, font=("Courier New", 8),
             bg=BLUE, fg=GRAY).pack()

# --- Buttons ---
btn_frame = tk.Frame(window, bg=BG)
btn_frame.pack(pady=8)

for text, cmd, color, hover in [
    ("  Run Prediction  ", predict,           "#0072ff", "#0058cc"),
    ("  Show Graphs  ",    open_graph_picker, "#238636", "#196c2e"),
    ("  Clear  ",          clear_all,         "#444c56", "#2d333b"),
]:
    b = tk.Button(btn_frame, text=text, command=cmd,
                  font=("Courier New", 10, "bold"),
                  bg=color, fg="white",
                  activebackground=hover, activeforeground="white",
                  relief="flat", padx=12, pady=7, cursor="hand2")
    b.pack(side="left", padx=7)
    b.bind("<Enter>", lambda e, btn=b, h=hover: btn.config(bg=h))
    b.bind("<Leave>", lambda e, btn=b, c=color: btn.config(bg=c))

# Footer
tk.Label(window,
         text="For academic purposes only — not a clinical diagnostic tool.",
         font=("Courier New", 8), bg=BG, fg=GRAY).pack(pady=(4, 6))

# ============================================================
# START THE APP
# ============================================================
window.mainloop()