"""
src/cnn_model.py  –  MobileNetV2 transfer-learning regression (PyTorch)
"""

import os, math
import numpy as np
from src.data_loader import WEIGHT_MIN_KG, WEIGHT_MAX_KG

_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _norm(X):
    """NHWC float32 [0,1]  →  NCHW ImageNet-normalised"""
    return ((X - _MEAN) / _STD).transpose(0, 3, 1, 2)


def _loader(X, y, bs, shuffle):
    import torch
    ds = torch.utils.data.TensorDataset(
        torch.from_numpy(_norm(X)),
        torch.from_numpy(y.astype(np.float32)).unsqueeze(1),
    )
    return torch.utils.data.DataLoader(ds, batch_size=bs, shuffle=shuffle, num_workers=0)


def _build(w_min, w_max):
    import torch.nn as nn
    import torchvision
    mv2   = torchvision.models.mobilenet_v2(
        weights=torchvision.models.MobileNet_V2_Weights.IMAGENET1K_V1)
    w_rng = float(w_max - w_min)

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.bb   = mv2.features
            self.pool = nn.AdaptiveAvgPool2d(1)
            self.head = nn.Sequential(
                nn.Linear(1280, 256), nn.ReLU(True), nn.Dropout(0.4),
                nn.Linear(256,  128), nn.ReLU(True), nn.Dropout(0.3),
                nn.Linear(128,    1), nn.Sigmoid(),
            )
            self._wmin, self._wrng = w_min, w_rng

        def forward(self, x):
            return self.head(self.pool(self.bb(x)).flatten(1)) * self._wrng + self._wmin

    return Net()


class CNNModel:
    MODEL_FILE = "cnn_model.pt"

    def __init__(self, output_dir="outputs/", batch_size=16,
                 epochs_frozen=20, epochs_finetune=10,
                 weight_min=WEIGHT_MIN_KG, weight_max=WEIGHT_MAX_KG, **_):
        self.output_dir      = output_dir
        self.batch_size      = batch_size
        self.epochs_frozen   = epochs_frozen
        self.epochs_finetune = epochs_finetune
        self.weight_min      = weight_min
        self.weight_max      = weight_max
        self.model_          = None
        self.history_        = {}
        os.makedirs(output_dir, exist_ok=True)

    def fit(self, X_train, y_train, X_val=None, y_val=None):
        import torch
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"  Device: {device}")
        self.weight_min, self.weight_max = float(y_train.min()), float(y_train.max())
        self.model_ = _build(self.weight_min, self.weight_max).to(device)
        tl = _loader(X_train, y_train, self.batch_size, True)
        vl = _loader(X_val, y_val, self.batch_size, False) if X_val is not None else None

        # Phase 1 – frozen backbone
        print(f"\n  Phase 1 – frozen ({self.epochs_frozen} epochs)")
        for p in self.model_.bb.parameters():
            p.requires_grad = False
        h1 = self._phase(tl, vl, self.epochs_frozen, 1e-3, "frozen", device)

        # Phase 2 – unfreeze top layers
        print(f"\n  Phase 2 – fine-tune ({self.epochs_finetune} epochs)")
        layers = list(self.model_.bb.children())
        for layer in layers[max(0, len(layers)-5):]:
            for p in layer.parameters():
                p.requires_grad = True
        h2 = self._phase(tl, vl, self.epochs_finetune, 1e-5, "finetune", device)

        self.history_ = {k: h1[k] + h2.get(k, []) for k in h1}
        self.save()
        return self

    def _phase(self, tl, vl, epochs, lr, tag, device):
        import torch, torch.nn as nn
        opt  = torch.optim.Adam(filter(lambda p: p.requires_grad,
                                       self.model_.parameters()), lr=lr)
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
            opt, mode="min", factor=0.5, patience=3, min_lr=1e-7)
        crit  = nn.L1Loss()
        best_val, patience_c, best_state = math.inf, 0, None
        hist  = {"loss": [], "val_loss": []}

        for ep in range(1, epochs+1):
            self.model_.train()
            run = 0.0
            for Xb, yb in tl:
                Xb, yb = Xb.to(device), yb.to(device)
                opt.zero_grad(); loss = crit(self.model_(Xb), yb)
                loss.backward(); opt.step()
                run += loss.item() * len(Xb)
            t_mae = run / len(tl.dataset)
            v_mae = self._eval(vl, crit, device)
            sched.step(v_mae if vl else t_mae)
            hist["loss"].append(t_mae); hist["val_loss"].append(v_mae)

            mon  = v_mae if vl else t_mae
            flag = ""
            if mon < best_val:
                best_val, patience_c = mon, 0
                best_state = {k: v.cpu().clone()
                              for k, v in self.model_.state_dict().items()}
                flag = "  ✓"
            else:
                patience_c += 1
                if patience_c >= 5:
                    print(f"    Early stop @ epoch {ep}"); break
            print(f"    {ep:>3}/{epochs}  train={t_mae:.2f}  val={v_mae:.2f} kg{flag}")

        if best_state:
            self.model_.load_state_dict(best_state)
        return hist

    def _eval(self, loader, crit, device):
        if loader is None:
            return float("inf")
        import torch
        self.model_.eval()
        total = 0.0
        with torch.no_grad():
            for Xb, yb in loader:
                Xb, yb = Xb.to(device), yb.to(device)
                total += crit(self.model_(Xb), yb).item() * len(Xb)
        return total / len(loader.dataset)

    def predict(self, X):
        import torch
        self._require_fitted()
        device = next(self.model_.parameters()).device
        self.model_.eval()
        with torch.no_grad():
            out = self.model_(torch.from_numpy(_norm(X)).to(device))
        return np.clip(out.cpu().numpy().flatten(), WEIGHT_MIN_KG, WEIGHT_MAX_KG)

    def save(self):
        import torch
        path = os.path.join(self.output_dir, self.MODEL_FILE)
        torch.save({"state_dict": self.model_.state_dict(),
                    "weight_min": self.weight_min,
                    "weight_max": self.weight_max}, path)
        print(f"  Saved CNN → {path}")

    def load(self):
        import torch
        path = os.path.join(self.output_dir, self.MODEL_FILE)
        if not os.path.exists(path):
            raise FileNotFoundError(path)
        ck = torch.load(path, map_location="cpu", weights_only=False)
        self.weight_min, self.weight_max = ck["weight_min"], ck["weight_max"]
        self.model_ = _build(self.weight_min, self.weight_max)
        self.model_.load_state_dict(ck["state_dict"])
        self.model_.eval()
        return self

    def _require_fitted(self):
        if self.model_ is None:
            raise RuntimeError("CNN not fitted. Call fit() or load() first.")