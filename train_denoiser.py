import os
import json
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset, random_split
from tqdm import tqdm
import matplotlib.pyplot as plt

# ======================================
# CONFIG
# ======================================
CONFIG = {
    "dataset_path": "./dataset",
    "batch_size": 1024,
    "epochs": 100,
    "learning_rate": 1e-3,
    "weight_decay": 1e-5,
    "frame_length": 512,
    "patience": 20,
}

# ======================================
# MODEL
# ======================================
class AudioDenoiser(nn.Module):
    def __init__(self, input_dim=512, hidden_dims=(1024, 512, 256), dropout_rate=0.2,
                 activation='relu', norm_type='layer'):
        super().__init__()
        layers = []
        prev_dim = input_dim

        # Encoder
        for dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, dim))
            layers.append(nn.LayerNorm(dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout_rate))
            prev_dim = dim

        # Bottleneck
        mid = hidden_dims[-1] // 2
        layers.append(nn.Linear(prev_dim, mid))
        layers.append(nn.LayerNorm(mid))
        layers.append(nn.ReLU())
        prev_dim = mid

        # Decoder
        for dim in reversed(hidden_dims):
            layers.append(nn.Linear(prev_dim, dim))
            layers.append(nn.LayerNorm(dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout_rate))
            prev_dim = dim

        # Output
        layers.append(nn.Linear(prev_dim, input_dim))

        self.net = nn.Sequential(*layers)

        # init
        for m in self.net:
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.net(x)

# ======================================
# TRAINER
# ======================================
class AudioDenoiserTrainer:
    def __init__(self, model, device, lr, wd):
        self.device = device
        self.model = model.to(device)
        self.opt = optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
        self.sched = optim.lr_scheduler.ReduceLROnPlateau(self.opt, patience=5)
        self.loss_fn = nn.L1Loss()

        self.history = {"train": [], "val": [], "test": [], "lr": []}

        # checkpoint folder
        os.makedirs("checkpoints", exist_ok=True)

    # ------------------------------------
    def save_backup(self, epoch):
        path = f"checkpoints/backup_epoch_{epoch}.pt"
        torch.save({
            "epoch": epoch,
            "model": self.model.state_dict(),
            "opt": self.opt.state_dict()
        }, path)
        print(f"✓ Saved backup checkpoint: {path}")

    # ------------------------------------
    def load_latest_checkpoint(self):
        files = [f for f in os.listdir("checkpoints") if f.startswith("backup_epoch_")]
        if not files:
            return 0  # start at epoch 0

        latest = max(files, key=lambda x: int(x.split("_")[2].split(".")[0]))
        path = os.path.join("checkpoints", latest)
        ckpt = torch.load(path, map_location=self.device)

        self.model.load_state_dict(ckpt["model"])
        self.opt.load_state_dict(ckpt["opt"])

        start_epoch = ckpt["epoch"] + 1
        print(f"Resuming from {path}, starting at epoch {start_epoch}")
        return start_epoch

    # ------------------------------------
    def train_epoch(self, loader):
        self.model.train()
        total = 0
        for noisy, clean in loader:
            noisy, clean = noisy.to(self.device), clean.to(self.device)
            pred = self.model(noisy)
            loss = self.loss_fn(pred, clean)

            self.opt.zero_grad()
            loss.backward()
            self.opt.step()
            total += loss.item()
        return total / len(loader)

    # ------------------------------------
    def eval_epoch(self, loader):
        self.model.eval()
        total = 0
        with torch.no_grad():
            for noisy, clean in loader:
                noisy, clean = noisy.to(self.device), clean.to(self.device)
                pred = self.model(noisy)
                total += self.loss_fn(pred, clean).item()
        return total / len(loader)

    # ------------------------------------
    def train(self, train_loader, val_loader, test_loader, epochs, patience):
        best_loss = float("inf")
        wait = 0

        start_epoch = 0 # won't train from pre-loaded runs

        for epoch in range(start_epoch, epochs):
            train_loss = self.train_epoch(train_loader)
            val_loss = self.eval_epoch(val_loader)
            self.sched.step(val_loss)

            lr = self.opt.param_groups[0]["lr"]

            self.history["train"].append(train_loss)
            self.history["val"].append(val_loss)
            self.history["lr"].append(lr)

            print(f"\nEpoch {epoch} | Train {train_loss:.4f} | Val {val_loss:.4f} | LR {lr:.2e}")

            # backup every epoch
            self.save_backup(epoch)

            # best checkpoint
            if val_loss < best_loss:
                best_loss = val_loss
                wait = 0
                torch.save(self.model.state_dict(), "best_model.pt")
                print("✓ Saved best model")
            else:
                wait += 1

            if wait >= patience:
                print("Early stopping!")
                break

        # Load best model for final test
        self.model.load_state_dict(torch.load("best_model.pt"))
        # --------------------------
        # FINAL TEST LOSS
        # --------------------------
        test_loss = self.eval_epoch(test_loader)
        self.history["test"].append(test_loss)

        print(f"\nFINAL TEST LOSS = {test_loss:.6f}")

        # ======================================================
        # CORRECT FRAMEWISE TEST-SET MAE IMPROVEMENT EVALUATION
        # ======================================================
        print("\nRunning correct framewise test-set evaluation...")

        all_mae_noisy = []
        all_mae_denoised = []

        self.model.eval()
        with torch.no_grad():
            for noisy_batch, clean_batch in tqdm(test_loader, desc="Evaluating test-set"):
                noisy = noisy_batch.to(self.device)
                clean = clean_batch.to(self.device)

                den = self.model(noisy)

                mae_noisy = torch.mean(torch.abs(noisy - clean), dim=1)
                mae_denoised = torch.mean(torch.abs(den - clean), dim=1)

                all_mae_noisy.extend(mae_noisy.cpu().numpy())
                all_mae_denoised.extend(mae_denoised.cpu().numpy())

        all_mae_noisy = np.array(all_mae_noisy, dtype=np.float32)
        all_mae_denoised = np.array(all_mae_denoised, dtype=np.float32)

        mean_noisy = float(np.mean(all_mae_noisy))
        mean_denoised = float(np.mean(all_mae_denoised))

        improvement = ((mean_noisy - mean_denoised) / mean_noisy) * 100

        print("\nCorrect Framewise Evaluation:")
        print(f"  MAE noisy:      {mean_noisy}")
        print(f"  MAE denoised:   {mean_denoised}")
        print(f"  Improvement:    {improvement:.2f}%")

        # Save to JSON
        results = {
            "test_loss": float(test_loss),
            "mae_noisy": mean_noisy,
            "mae_denoised": mean_denoised,
            "improvement_percent": float(improvement)
        }
        with open("results_summary.json", "w") as f:
            json.dump(results, f, indent=4)

        print("\n✓ Saved results_summary.json")
        np.save("history.npy", self.history)
        return self.history



# ======================================
# MAIN PIPELINE
# ======================================
def main():

    base = CONFIG["dataset_path"]

    # memmap loads
    clean_train = np.memmap(os.path.join(base, "processed_clean.npy"), dtype="float32", mode="r")
    noisy_train = np.memmap(os.path.join(base, "processed_noisy.npy"), dtype="float32", mode="r")

    clean_test = np.memmap(os.path.join(base, "processed_clean_test.npy"), dtype="float32", mode="r")
    noisy_test = np.memmap(os.path.join(base, "processed_noisy_test.npy"), dtype="float32", mode="r")

    frame_length = CONFIG["frame_length"]

    clean_train = clean_train.reshape(-1, frame_length)
    noisy_train = noisy_train.reshape(-1, frame_length)
    clean_test = clean_test.reshape(-1, frame_length)
    noisy_test = noisy_test.reshape(-1, frame_length)

    # Torch tensors
    train_dataset = TensorDataset(
    torch.from_numpy(np.array(noisy_train, copy=True)),
    torch.from_numpy(np.array(clean_train, copy=True))
    )
    test_dataset = TensorDataset(
        torch.from_numpy(np.array(noisy_test, copy=True)),
        torch.from_numpy(np.array(clean_test, copy=True))
    )


    # train/val split
    val_size = int(0.1 * len(train_dataset))
    train_size = len(train_dataset) - val_size
    train_set, val_set = random_split(train_dataset, [train_size, val_size])

    # loaders
    train_loader = DataLoader(train_set, batch_size=CONFIG["batch_size"], shuffle=True, num_workers=0)
    val_loader = DataLoader(val_set, batch_size=CONFIG["batch_size"], shuffle=False, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=CONFIG["batch_size"], shuffle=False, num_workers=0)

    # model
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AudioDenoiser(input_dim=frame_length, hidden_dims=(1024, 512, 256))
    trainer = AudioDenoiserTrainer(model, device, CONFIG["learning_rate"], CONFIG["weight_decay"])

    # train
    history = trainer.train(
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        epochs=CONFIG["epochs"],
        patience=CONFIG["patience"]
    )

    print("Training completed.")


# ======================================
if __name__ == "__main__":
    main()
