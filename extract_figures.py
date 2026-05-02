import json
import base64
import os

os.makedirs("figures", exist_ok=True)

# Must match the exact order that plt.show() / PNG outputs appear in the notebook
fig_names = [
    "fig_01_target_distribution",       # cell-10
    "fig_02_age_analysis",              # cell-12
    "fig_03_gender_analysis",           # cell-14  <-- was missing, caused all offsets
    "fig_04_blood_pressure",            # cell-16
    "fig_05_categorical_features",      # cell-18
    "fig_06_correlation_raw",           # cell-20
    "fig_07_engineered_features",       # cell-26
    "fig_08_correlation_all_features",  # cell-27
    "fig_09_confusion_matrices",        # cell-43
    "fig_10_roc_curves",               # cell-e4f151db
    "fig_11_precision_recall_curves",   # cell-655561e1
    "fig_12_performance_comparison",    # cell-47
    "fig_13_feature_importance",        # cell-51
    "fig_14_pca_analysis",             # cell-53
]

nb = json.load(open("cardiovascular_disease_prediction.ipynb", encoding="utf-8"))

idx = 0
for cell in nb["cells"]:
    for output in cell.get("outputs", []):
        data = output.get("data", {})
        if "image/png" in data and idx < len(fig_names):
            img = data["image/png"]
            if isinstance(img, list):
                img = "".join(img)
            with open(f"figures/{fig_names[idx]}.png", "wb") as f:
                f.write(base64.b64decode(img))
            print(f"Saved: figures/{fig_names[idx]}.png")
            idx += 1

print(f"\nDone: {idx} of {len(fig_names)} figures extracted.")
