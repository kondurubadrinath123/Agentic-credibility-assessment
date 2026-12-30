"""
PyTorch Deep Learning Models Module.
Implements 6 distinct architectures:
ANN (MLP), 1D-CNN, LSTM, GRU, CNN-LSTM, and Bidirectional LSTM.
"""

from typing import Dict, List, Tuple
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class ANNClassifier(nn.Module):
    def __init__(self, input_dim: int, num_classes: int, hidden_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim // 2, num_classes),
        )

    def forward(self, x):
        return self.net(x)


class CNN1DClassifier(nn.Module):
    def __init__(self, input_dim: int, num_classes: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.fc = nn.Sequential(
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, num_classes),
        )

    def forward(self, x):
        x = x.unsqueeze(1)
        x = self.conv(x).squeeze(-1)
        return self.fc(x)


class LSTMClassifier(nn.Module):
    def __init__(self, input_dim: int, num_classes: int, hidden_dim: int = 32):
        super().__init__()
        self.lstm = nn.LSTM(input_size=1, hidden_size=hidden_dim, num_layers=1, batch_first=True)
        self.fc = nn.Linear(hidden_dim, num_classes)

    def forward(self, x):
        x = x.unsqueeze(-1)
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])


class GRUClassifier(nn.Module):
    def __init__(self, input_dim: int, num_classes: int, hidden_dim: int = 32):
        super().__init__()
        self.gru = nn.GRU(input_size=1, hidden_size=hidden_dim, num_layers=1, batch_first=True)
        self.fc = nn.Linear(hidden_dim, num_classes)

    def forward(self, x):
        x = x.unsqueeze(-1)
        out, _ = self.gru(x)
        return self.fc(out[:, -1, :])


class CNNLSTMClassifier(nn.Module):
    def __init__(self, input_dim: int, num_classes: int, hidden_dim: int = 32):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv1d(1, 16, kernel_size=3, padding=1), nn.ReLU())
        self.lstm = nn.LSTM(input_size=16, hidden_size=hidden_dim, num_layers=1, batch_first=True)
        self.fc = nn.Linear(hidden_dim, num_classes)

    def forward(self, x):
        x = x.unsqueeze(1)
        x = self.conv(x)
        x = x.permute(0, 2, 1)
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])


class BiLSTMClassifier(nn.Module):
    def __init__(self, input_dim: int, num_classes: int, hidden_dim: int = 32):
        super().__init__()
        self.bilstm = nn.LSTM(
            input_size=1, hidden_size=hidden_dim, num_layers=1, batch_first=True, bidirectional=True
        )
        self.fc = nn.Linear(hidden_dim * 2, num_classes)

    def forward(self, x):
        x = x.unsqueeze(-1)
        out, _ = self.bilstm(x)
        return self.fc(out[:, -1, :])


def build_dl_model(model_name: str, input_dim: int, num_classes: int) -> nn.Module:
    registry = {
        "ANN": ANNClassifier,
        "CNN": CNN1DClassifier,
        "LSTM": LSTMClassifier,
        "GRU": GRUClassifier,
        "CNN-LSTM": CNNLSTMClassifier,
        "Bidirectional LSTM": BiLSTMClassifier,
    }
    if model_name not in registry:
        raise ValueError(f"Unsupported DL model: {model_name}")
    return registry[model_name](input_dim=input_dim, num_classes=num_classes)


class PyTorchModelWrapper:
    def __init__(self, model: nn.Module, num_classes: int, device: torch.device):
        self.model = model
        self.num_classes = num_classes
        self.device = device
        self.history: Dict[str, List[float]] = {"loss": [], "accuracy": []}

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        self.model.eval()
        X_t = torch.tensor(np.asarray(X, dtype=np.float32), device=self.device)
        with torch.no_grad():
            logits = self.model(X_t)
            probs = torch.softmax(logits, dim=1).cpu().numpy()
        return probs

    def predict(self, X: np.ndarray) -> np.ndarray:
        probs = self.predict_proba(X)
        return np.argmax(probs, axis=1)


def train_dl_model(
    model_name: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    num_classes: int,
    epochs: int = 20,
    batch_size: int = 32,
    lr: float = 1e-3,
    optimizer_name: str = "Adam",
    class_weights: Dict[int, float] | None = None,
    random_state: int = 42,
) -> Tuple[PyTorchModelWrapper, Dict[str, List[float]]]:
    torch.manual_seed(random_state)
    np.random.seed(random_state)
    device = get_device()

    X_arr = np.asarray(X_train, dtype=np.float32)
    y_arr = np.asarray(y_train, dtype=np.int64)

    dataset = TensorDataset(torch.tensor(X_arr), torch.tensor(y_arr))
    loader = DataLoader(dataset, batch_size=max(2, batch_size), shuffle=True, drop_last=False)

    model = build_dl_model(model_name, input_dim=X_arr.shape[1], num_classes=num_classes).to(device)

    weight_tensor = None
    if class_weights is not None:
        w_list = [class_weights.get(i, 1.0) for i in range(num_classes)]
        weight_tensor = torch.tensor(w_list, dtype=torch.float32, device=device)

    criterion = nn.CrossEntropyLoss(weight=weight_tensor)

    if optimizer_name == "SGD":
        optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9)
    elif optimizer_name == "RMSprop":
        optimizer = torch.optim.RMSprop(model.parameters(), lr=lr)
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    history: Dict[str, List[float]] = {"loss": [], "accuracy": []}

    for _ in range(epochs):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            if xb.size(0) == 1:
                continue
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

            running_loss += float(loss.item()) * xb.size(0)
            preds = torch.argmax(logits, dim=1)
            correct += int((preds == yb).sum().item())
            total += int(yb.size(0))

        history["loss"].append(round(running_loss / max(1, total), 4))
        history["accuracy"].append(round(correct / max(1, total), 4))

    wrapper = PyTorchModelWrapper(model, num_classes=num_classes, device=device)
    wrapper.history = history
    return wrapper, history
