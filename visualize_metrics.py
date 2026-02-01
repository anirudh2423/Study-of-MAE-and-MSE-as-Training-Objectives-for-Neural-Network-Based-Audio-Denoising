import json
import matplotlib.pyplot as plt
import numpy as np
import os

# ------------------------------------------------------------
# Helper: load JSON safely
# ------------------------------------------------------------
def load_json(path):
    if not os.path.exists(path):
        print(f"[WARN] {path} not found.")
        return None
    with open(path, "r") as f:
        return json.load(f)

# ------------------------------------------------------------
# Plot training curves from trainer.history
# ------------------------------------------------------------
def plot_training_history():
    print("\n=== Searching for training history in results_summary.json ===")

    results = load_json("results_summary.json")
    if results is None:
        print("No summary found — skip training curve plot.")
        return

    # Check if history file exists
    if not os.path.exists("history.npy"):
        print("[WARN] No history.npy found. You must save history manually.")
        return

    history = np.load("history.npy", allow_pickle=True).item()

    train = history["train"]
    val = history["val"]
    lrs = history["lr"]

    # ---- Plot loss curves ----
    plt.figure(figsize=(10, 5))
    plt.plot(train, label="Train Loss")
    plt.plot(val, label="Val Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training vs Validation Loss")
    plt.legend()
    plt.grid(True)
    plt.savefig("loss_curve.png", dpi=300)
    print("Saved -> loss_curve.png")
    plt.close()

    # ---- Plot Learning Rate ----
    plt.figure(figsize=(10, 5))
    plt.plot(lrs, label="Learning Rate")
    plt.xlabel("Epoch")
    plt.ylabel("LR")
    plt.title("Learning Rate Schedule")
    plt.grid(True)
    plt.savefig("lr_curve.png", dpi=300)
    print("Saved -> lr_curve.png")
    plt.close()

# ------------------------------------------------------------
# Plot MAE vs MSE comparison
# ------------------------------------------------------------
def plot_mae_vs_mse():
    print("\n=== Searching for mae_vs_mse_summary.json ===")

    data = load_json("mae_vs_mse_summary.json")
    if data is None:
        print("Skipping MAE vs MSE comparison plot.")
        return

    mae = data["mae_model"]
    mse = data["mse_model"]

    metrics = ["mae_noisy", "mae_denoised", "mse_noisy", "mse_denoised"]
    mae_vals = [mae[m] for m in metrics]
    mse_vals = [mse[m] for m in metrics]

    x = np.arange(len(metrics))

    plt.figure(figsize=(12, 6))
    plt.bar(x - 0.2, mae_vals, width=0.4, label="MAE Model")
    plt.bar(x + 0.2, mse_vals, width=0.4, label="MSE Model")

    plt.xticks(x, metrics, rotation=30)
    plt.ylabel("Value")
    plt.title("MAE vs MSE Model Comparison")
    plt.legend()
    plt.grid(True, axis='y')
    plt.savefig("mae_vs_mse_comparison.png", dpi=300)
    print("Saved -> mae_vs_mse_comparison.png")
    plt.close()

# ------------------------------------------------------------
# Main
# ------------------------------------------------------------
def main():
    print("\n========== PLOTTING METRICS ==========\n")
    plot_training_history()
    plot_mae_vs_mse()
    print("\nAll plots generated.\n")

if __name__ == "__main__":
    main()
