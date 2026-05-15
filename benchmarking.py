from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import random
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from PIL import Image


NON_FEATURE_COLUMNS = {
    "image_path",
    "start_index",
    "end_index",
    "next_direction",
    "target_direction",
    "future_return",
    "future_class",
}

TARGET_COLUMN = "target_direction"
TARGET_DEFINITION = "future_return > 0 over the dataset's future horizon"


@dataclass
class SplitData:
    train_df: pd.DataFrame
    test_df: pd.DataFrame
    feature_columns: list[str]
    x_train: np.ndarray
    x_test: np.ndarray
    y_train: np.ndarray
    y_test: np.ndarray
    future_return_test: np.ndarray
    feature_mean: np.ndarray
    feature_std: np.ndarray


@dataclass
class ModelArtifacts:
    name: str
    predictions: np.ndarray
    probabilities: np.ndarray
    classification: dict[str, float]
    trading: dict[str, float]
    extra: dict[str, Any]


def check_required_dependencies() -> None:

    required = {
        "sklearn": "scikit-learn",
        "torch": "torch",
    }
    missing = [pip_name for module_name, pip_name in required.items() if importlib.util.find_spec(module_name) is None]
    if missing:
        packages = ", ".join(missing)
        raise ImportError(
            f"Missing required packages: {packages}. Install them in your environment before running benchmarking.py."
        )


def set_seed(seed: int) -> None:

    random.seed(seed)
    np.random.seed(seed)

    if importlib.util.find_spec("torch") is not None:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:

    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)

    accuracy = float((y_true == y_pred).mean()) if len(y_true) else 0.0
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())

    precision = float(tp / (tp + fp)) if (tp + fp) else 0.0
    recall = float(tp / (tp + fn)) if (tp + fn) else 0.0
    f1 = float((2 * precision * recall) / (precision + recall)) if (precision + recall) else 0.0

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": float(tp),
        "fp": float(fp),
        "tn": float(tn),
        "fn": float(fn),
    }


def compute_max_drawdown(equity_curve: np.ndarray) -> float:

    if len(equity_curve) == 0:
        return 0.0

    running_peak = np.maximum.accumulate(equity_curve)
    drawdowns = (equity_curve - running_peak) / np.where(running_peak == 0, 1.0, running_peak)
    return float(drawdowns.min())


def simulate_trading(predictions: np.ndarray, future_returns: np.ndarray) -> dict[str, float]:

    predictions = np.asarray(predictions).astype(int)
    future_returns = np.asarray(future_returns).astype(float)

    strategy_returns = np.where(predictions == 1, future_returns, 0.0)
    trade_mask = predictions == 1
    trade_returns = strategy_returns[trade_mask]

    total_return = float(strategy_returns.sum())
    num_trades = int(trade_mask.sum())
    win_rate = float((trade_returns > 0).mean()) if num_trades else 0.0

    strategy_std = float(strategy_returns.std(ddof=0))
    sharpe = float((strategy_returns.mean() / strategy_std) * math.sqrt(len(strategy_returns))) if strategy_std else 0.0

    equity_curve = 1.0 + np.cumsum(strategy_returns)
    max_drawdown = compute_max_drawdown(equity_curve)

    return {
        "total_return": total_return,
        "win_rate": win_rate,
        "sharpe": sharpe,
        "max_drawdown": max_drawdown,
        "num_trades": float(num_trades),
        "avg_trade_return": float(trade_returns.mean()) if num_trades else 0.0,
    }


def predictions_from_threshold(probabilities: np.ndarray, threshold: float) -> np.ndarray:

    return (np.asarray(probabilities, dtype=float) >= threshold).astype(int)


def tune_decision_threshold(
    probabilities: np.ndarray,
    y_true: np.ndarray,
    future_returns: np.ndarray | None = None,
) -> tuple[float, dict[str, float]]:

    probabilities = np.asarray(probabilities, dtype=float)
    y_true = np.asarray(y_true, dtype=int)
    if len(probabilities) == 0:
        return 0.5, {"f1": 0.0, "accuracy": 0.0, "sharpe": 0.0, "total_return": 0.0}

    if future_returns is None:
        future_returns = np.zeros_like(probabilities, dtype=float)
    else:
        future_returns = np.asarray(future_returns, dtype=float)

    best_threshold = 0.5
    best_score: tuple[float, float, float, float] | None = None
    best_metrics: dict[str, float] = {}

    for threshold in np.linspace(0.05, 0.95, 91):
        predictions = predictions_from_threshold(probabilities, float(threshold))
        classification = classification_metrics(y_true, predictions)
        trading = simulate_trading(predictions, future_returns)
        score = (
            classification["f1"],
            trading["sharpe"],
            trading["total_return"],
            classification["accuracy"],
        )
        if best_score is None or score > best_score:
            best_score = score
            best_threshold = float(threshold)
            best_metrics = {
                "f1": classification["f1"],
                "accuracy": classification["accuracy"],
                "sharpe": trading["sharpe"],
                "total_return": trading["total_return"],
            }

    return best_threshold, best_metrics


def train_validation_indices(length: int, validation_ratio: float = 0.2) -> tuple[np.ndarray, np.ndarray]:

    if length < 20:
        train_end = max(1, length - max(1, length // 5))
    else:
        train_end = int(length * (1.0 - validation_ratio))
    train_end = max(1, min(train_end, length - 1))
    return np.arange(train_end), np.arange(train_end, length)


def ensure_results_dir(results_dir: str) -> None:

    os.makedirs(results_dir, exist_ok=True)


def resolve_image_path(csv_dir: str, image_path_value: str) -> str:

    raw = str(image_path_value).strip()
    if not raw:
        return raw

    normalized = os.path.normpath(raw)
    if os.path.isabs(normalized):
        return normalized

    candidates = [
        normalized,
        os.path.normpath(os.path.join(os.getcwd(), normalized)),
        os.path.normpath(os.path.join(csv_dir, normalized)),
    ]
    for candidate in candidates:
        if os.path.exists(candidate):
            return candidate

    return candidates[1]


def infer_feature_columns(df: pd.DataFrame) -> list[str]:

    numeric_columns = df.select_dtypes(include=[np.number]).columns.tolist()
    feature_columns = [column for column in numeric_columns if column not in NON_FEATURE_COLUMNS]
    if not feature_columns:
        raise ValueError("No numeric feature columns were found in features.csv.")
    return feature_columns


def prepare_split_from_frame(df: pd.DataFrame, train_ratio: float = 0.7, csv_dir: str | None = None) -> SplitData:

    working_df = df.copy()
    required_columns = {"image_path", "future_return"}
    missing_columns = required_columns.difference(working_df.columns)
    if missing_columns:
        raise ValueError(f"Missing required columns in CSV: {', '.join(sorted(missing_columns))}.")

    sort_columns = [column for column in ["start_index", "end_index"] if column in df.columns]
    if sort_columns:
        working_df = working_df.sort_values(sort_columns).reset_index(drop=True)

    base_dir = csv_dir or os.getcwd()
    working_df["resolved_image_path"] = working_df["image_path"].astype(str).map(
        lambda path: resolve_image_path(base_dir, path)
    )
    working_df["future_return"] = pd.to_numeric(working_df["future_return"], errors="coerce")
    working_df[TARGET_COLUMN] = (working_df["future_return"] > 0).astype(int)
    feature_columns = infer_feature_columns(working_df)

    required_non_null = feature_columns + [TARGET_COLUMN, "future_return", "resolved_image_path"]
    working_df = working_df.dropna(subset=required_non_null).reset_index(drop=True)

    image_exists = working_df["resolved_image_path"].map(os.path.exists)
    missing_images = int((~image_exists).sum())
    if missing_images:
        print(f"Skipping {missing_images} row(s) with missing images to keep feature/image alignment consistent.")
        working_df = working_df.loc[image_exists].reset_index(drop=True)

    if len(working_df) < 10:
        raise ValueError(
            f"Not enough aligned rows for benchmarking after cleaning: found {len(working_df)} row(s), need at least 10."
        )

    split_index = int(len(working_df) * train_ratio)
    split_index = max(1, min(split_index, len(working_df) - 1))

    train_df = working_df.iloc[:split_index].copy().reset_index(drop=True)
    test_df = working_df.iloc[split_index:].copy().reset_index(drop=True)

    x_train_raw = train_df[feature_columns].to_numpy(dtype=np.float32)
    x_test_raw = test_df[feature_columns].to_numpy(dtype=np.float32)

    feature_mean = x_train_raw.mean(axis=0)
    feature_std = x_train_raw.std(axis=0)
    feature_std = np.where(feature_std == 0, 1.0, feature_std)

    x_train = (x_train_raw - feature_mean) / feature_std
    x_test = (x_test_raw - feature_mean) / feature_std

    y_train = train_df[TARGET_COLUMN].to_numpy(dtype=np.int64)
    y_test = test_df[TARGET_COLUMN].to_numpy(dtype=np.int64)
    future_return_test = test_df["future_return"].to_numpy(dtype=np.float32)

    return SplitData(
        train_df=train_df,
        test_df=test_df,
        feature_columns=feature_columns,
        x_train=x_train,
        x_test=x_test,
        y_train=y_train,
        y_test=y_test,
        future_return_test=future_return_test,
        feature_mean=feature_mean.astype(np.float32),
        feature_std=feature_std.astype(np.float32),
    )


def prepare_split(csv_path: str, train_ratio: float = 0.7) -> SplitData:

    csv_dir = os.path.dirname(os.path.abspath(csv_path))
    df = pd.read_csv(csv_path)
    return prepare_split_from_frame(df, train_ratio=train_ratio, csv_dir=csv_dir)


def train_feature_baselines(split_data: SplitData) -> tuple[ModelArtifacts, dict[str, ModelArtifacts]]:

    from sklearn.base import clone
    from sklearn.ensemble import (
        ExtraTreesClassifier,
        GradientBoostingClassifier,
        RandomForestClassifier,
    )
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import SVC

    models = {
        "logistic_regression": LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42),
        "random_forest": RandomForestClassifier(
            n_estimators=600,
            max_depth=10,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            random_state=42,
            n_jobs=1,
        ),
        "extra_trees": ExtraTreesClassifier(
            n_estimators=700,
            max_depth=None,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=42,
            n_jobs=1,
        ),
        "gradient_boosting": GradientBoostingClassifier(
            n_estimators=250,
            learning_rate=0.035,
            max_depth=2,
            subsample=0.85,
            random_state=42,
        ),
        "rbf_svm": SVC(
            C=1.5,
            gamma="scale",
            class_weight="balanced",
            probability=True,
            random_state=42,
        ),
    }

    all_results: dict[str, ModelArtifacts] = {}
    train_idx, val_idx = train_validation_indices(len(split_data.x_train))
    x_subtrain = split_data.x_train[train_idx]
    y_subtrain = split_data.y_train[train_idx]
    x_val = split_data.x_train[val_idx]
    y_val = split_data.y_train[val_idx]
    future_return_val = split_data.train_df.iloc[val_idx]["future_return"].to_numpy(dtype=np.float32)
    ensemble_test_probabilities: list[np.ndarray] = []
    ensemble_val_probabilities: list[np.ndarray] = []

    for model_name, model in models.items():
        validation_model = clone(model)
        validation_model.fit(x_subtrain, y_subtrain)
        validation_probabilities = validation_model.predict_proba(x_val)[:, 1]
        threshold, validation_metrics = tune_decision_threshold(
            validation_probabilities,
            y_val,
            future_return_val,
        )

        model.fit(split_data.x_train, split_data.y_train)
        probabilities = model.predict_proba(split_data.x_test)[:, 1]
        predictions = predictions_from_threshold(probabilities, threshold)
        ensemble_test_probabilities.append(probabilities)
        ensemble_val_probabilities.append(validation_probabilities)

        result = ModelArtifacts(
            name=model_name,
            predictions=predictions.astype(int),
            probabilities=probabilities.astype(np.float32),
            classification=classification_metrics(split_data.y_test, predictions),
            trading=simulate_trading(predictions, split_data.future_return_test),
            extra={
                "threshold": threshold,
                "validation": validation_metrics,
            },
        )
        all_results[model_name] = result

    if ensemble_test_probabilities:
        ensemble_validation_probabilities = np.mean(np.vstack(ensemble_val_probabilities), axis=0)
        ensemble_threshold, ensemble_validation_metrics = tune_decision_threshold(
            ensemble_validation_probabilities,
            y_val,
            future_return_val,
        )
        ensemble_probabilities = np.mean(np.vstack(ensemble_test_probabilities), axis=0)
        ensemble_predictions = predictions_from_threshold(ensemble_probabilities, ensemble_threshold)
        all_results["soft_voting_ensemble"] = ModelArtifacts(
            name="soft_voting_ensemble",
            predictions=ensemble_predictions.astype(int),
            probabilities=ensemble_probabilities.astype(np.float32),
            classification=classification_metrics(split_data.y_test, ensemble_predictions),
            trading=simulate_trading(ensemble_predictions, split_data.future_return_test),
            extra={
                "threshold": ensemble_threshold,
                "validation": ensemble_validation_metrics,
                "members": list(models.keys()),
            },
        )

    best_result = max(all_results.values(), key=lambda item: (item.classification["f1"], item.classification["accuracy"]))
    return best_result, all_results


def select_hybrid_feature_columns(split_data: SplitData, max_features: int = 18) -> tuple[list[str], np.ndarray]:

    from sklearn.feature_selection import mutual_info_classif

    if len(split_data.feature_columns) <= max_features:
        return split_data.feature_columns, np.arange(len(split_data.feature_columns))

    try:
        scores = mutual_info_classif(split_data.x_train, split_data.y_train, random_state=42)
    except ValueError:
        scores = np.zeros(len(split_data.feature_columns), dtype=float)

    scores = np.nan_to_num(scores, nan=0.0, posinf=0.0, neginf=0.0)
    if not np.any(scores > 0):
        target = split_data.y_train.astype(float)
        target_std = float(target.std())
        if target_std:
            scores = np.asarray(
                [
                    abs(float(np.corrcoef(split_data.x_train[:, index], target)[0, 1]))
                    for index in range(split_data.x_train.shape[1])
                ],
                dtype=float,
            )
        else:
            scores = np.zeros(len(split_data.feature_columns), dtype=float)
        scores = np.nan_to_num(scores, nan=0.0, posinf=0.0, neginf=0.0)

    selected_indices = np.argsort(scores)[::-1][:max_features]
    selected_indices = np.sort(selected_indices)
    selected_columns = [split_data.feature_columns[index] for index in selected_indices]
    return selected_columns, selected_indices


def _model_threshold(result: ModelArtifacts) -> float:

    threshold = result.extra.get("threshold", 0.5)
    try:
        return float(threshold)
    except (TypeError, ValueError):
        return 0.5


def build_calibrated_late_fusion_hybrid(
    split_data: SplitData,
    feature_result: ModelArtifacts,
    image_result: ModelArtifacts,
    neural_hybrid_result: ModelArtifacts,
    feature_weight: float = 0.10,
) -> ModelArtifacts:

    feature_weight = float(np.clip(feature_weight, 0.0, 0.5))
    image_weight = 1.0 - feature_weight
    feature_threshold = max(_model_threshold(feature_result), 1e-6)
    image_threshold = max(_model_threshold(image_result), 1e-6)

    feature_signal = np.asarray(feature_result.probabilities, dtype=float) / feature_threshold
    image_signal = np.asarray(image_result.probabilities, dtype=float) / image_threshold
    fusion_score = (feature_weight * feature_signal) + (image_weight * image_signal)

    predictions = (fusion_score >= 1.0).astype(int)
    probabilities = (fusion_score / (1.0 + fusion_score)).astype(np.float32)

    return ModelArtifacts(
        name="calibrated_late_fusion_hybrid",
        predictions=predictions,
        probabilities=probabilities,
        classification=classification_metrics(split_data.y_test, predictions),
        trading=simulate_trading(predictions, split_data.future_return_test),
        extra={
            "fusion": "calibrated late fusion",
            "feature_weight": feature_weight,
            "image_weight": image_weight,
            "feature_threshold": feature_threshold,
            "image_threshold": image_threshold,
            "neural_hybrid_reference": serialize_model_result(neural_hybrid_result),
        },
    )


def build_torch_components() -> dict[str, Any]:

    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, Dataset

    class ImageDataset(Dataset):
        def __init__(
            self,
            frame: pd.DataFrame,
            feature_columns: list[str] | None = None,
            feature_mean: np.ndarray | None = None,
            feature_std: np.ndarray | None = None,
        ) -> None:
            self.frame = frame.reset_index(drop=True).copy()
            self.feature_columns = feature_columns
            self.feature_mean = feature_mean
            self.feature_std = feature_std

            self.image_paths = self.frame["resolved_image_path"].astype(str).tolist()
            self.labels = self.frame[TARGET_COLUMN].to_numpy(dtype=np.int64)
            self.future_returns = self.frame["future_return"].to_numpy(dtype=np.float32)

            if feature_columns:
                numeric_features = self.frame[feature_columns].to_numpy(dtype=np.float32)
                if feature_mean is None or feature_std is None:
                    raise ValueError("Feature mean/std are required when numeric features are requested.")
                self.features = (numeric_features - feature_mean) / feature_std
            else:
                self.features = None

            self.mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(3, 1, 1)
            self.std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(3, 1, 1)

        def __len__(self) -> int:
            return len(self.frame)

        def __getitem__(self, index: int) -> dict[str, Any]:
            image_path = self.image_paths[index]
            image = Image.open(image_path).convert("RGB").resize((224, 224))
            image_array = np.asarray(image, dtype=np.float32) / 255.0
            image_tensor = torch.from_numpy(np.transpose(image_array, (2, 0, 1)))
            image_tensor = (image_tensor - self.mean) / self.std

            sample = {
                "image": image_tensor,
                "label": torch.tensor(self.labels[index], dtype=torch.long),
                "future_return": torch.tensor(self.future_returns[index], dtype=torch.float32),
            }
            if self.features is not None:
                sample["features"] = torch.tensor(self.features[index], dtype=torch.float32)
            return sample

    class CNNBackbone(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.encoder = nn.Sequential(
                nn.Conv2d(3, 32, kernel_size=3, padding=1),
                nn.BatchNorm2d(32),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
                nn.Conv2d(32, 64, kernel_size=3, padding=1),
                nn.BatchNorm2d(64),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
                nn.Conv2d(64, 128, kernel_size=3, padding=1),
                nn.BatchNorm2d(128),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
                nn.Conv2d(128, 192, kernel_size=3, padding=1),
                nn.BatchNorm2d(192),
                nn.ReLU(inplace=True),
                nn.AdaptiveAvgPool2d((1, 1)),
            )
            self.output_dim = 192

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x = self.encoder(x)
            return torch.flatten(x, start_dim=1)

    class ImageOnlyModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.backbone = CNNBackbone()
            self.head = nn.Sequential(
                nn.Dropout(p=0.25),
                nn.Linear(self.backbone.output_dim, 64),
                nn.ReLU(inplace=True),
                nn.Dropout(p=0.2),
                nn.Linear(64, 2),
            )

        def forward(self, images: torch.Tensor) -> torch.Tensor:
            image_features = self.backbone(images)
            return self.head(image_features)

    class HybridModel(nn.Module):
        def __init__(self, num_features: int) -> None:
            super().__init__()
            self.backbone = CNNBackbone()
            self.image_branch = nn.Sequential(
                nn.Dropout(p=0.15),
                nn.Linear(self.backbone.output_dim, 96),
                nn.LayerNorm(96),
                nn.SiLU(inplace=True),
            )
            self.numeric_branch = nn.Sequential(
                nn.LayerNorm(num_features),
                nn.Linear(num_features, 64),
                nn.LayerNorm(64),
                nn.SiLU(inplace=True),
                nn.Dropout(p=0.35),
                nn.Linear(64, 64),
                nn.LayerNorm(64),
                nn.SiLU(inplace=True),
            )
            self.gate = nn.Sequential(
                nn.Linear(160, 64),
                nn.SiLU(inplace=True),
                nn.Linear(64, 1),
                nn.Sigmoid(),
            )
            self.head = nn.Sequential(
                nn.Linear(160, 96),
                nn.LayerNorm(96),
                nn.SiLU(inplace=True),
                nn.Dropout(p=0.3),
                nn.Linear(96, 32),
                nn.SiLU(inplace=True),
                nn.Linear(32, 2),
            )
            self.image_head = nn.Linear(96, 2)
            self.numeric_head = nn.Linear(64, 2)

        def forward(self, images: torch.Tensor, features: torch.Tensor) -> torch.Tensor:
            image_features = self.backbone(images)
            image_features = self.image_branch(image_features)
            numeric_features = self.numeric_branch(features)
            combined = torch.cat([image_features, numeric_features], dim=1)
            gate = self.gate(combined)
            fusion_logits = self.head(combined)
            image_logits = self.image_head(image_features)
            numeric_logits = self.numeric_head(numeric_features)
            return fusion_logits + (0.25 * gate * image_logits) + (0.15 * (1.0 - gate) * numeric_logits)

    return {
        "torch": torch,
        "nn": nn,
        "Dataset": Dataset,
        "DataLoader": DataLoader,
        "ImageDataset": ImageDataset,
        "ImageOnlyModel": ImageOnlyModel,
        "HybridModel": HybridModel,
    }


def train_torch_model(
    model: Any,
    train_loader: Any,
    validation_loader: Any | None,
    test_loader: Any,
    mode: str,
    epochs: int,
    learning_rate: float,
    device: str,
    patience: int = 8,
) -> tuple[np.ndarray, np.ndarray, float, dict[str, float]]:

    components = build_torch_components()
    torch = components["torch"]
    nn = components["nn"]

    model.to(device)
    train_labels = np.asarray(train_loader.dataset.labels, dtype=int)
    class_counts = np.bincount(train_labels, minlength=2).astype(np.float32)
    class_weights = class_counts.sum() / np.maximum(class_counts * 2.0, 1.0)
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(class_weights, dtype=torch.float32).to(device))
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    def collect_outputs(loader: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        model.eval()
        predictions: list[np.ndarray] = []
        probabilities: list[np.ndarray] = []
        future_returns: list[np.ndarray] = []

        with torch.no_grad():
            for batch in loader:
                images = batch["image"].to(device)
                if mode == "image":
                    logits = model(images)
                else:
                    features = batch["features"].to(device)
                    logits = model(images, features)

                probs = torch.softmax(logits, dim=1)[:, 1]
                preds = torch.argmax(logits, dim=1)

                predictions.append(preds.cpu().numpy())
                probabilities.append(probs.cpu().numpy())
                future_returns.append(batch["future_return"].cpu().numpy())

        return (
            np.concatenate(predictions),
            np.concatenate(probabilities),
            np.concatenate(future_returns),
        )

    best_state: dict[str, Any] | None = None
    best_threshold = 0.5
    best_validation_metrics = {"f1": 0.0, "accuracy": 0.0, "sharpe": 0.0, "total_return": 0.0}
    best_validation_score: tuple[float, float, float, float] | None = None
    best_epoch = 0
    epochs_run = 0
    epochs_without_improvement = 0

    for epoch in range(epochs):
        epochs_run = epoch + 1
        model.train()
        running_loss = 0.0

        for batch in train_loader:
            images = batch["image"].to(device)
            labels = batch["label"].to(device)

            optimizer.zero_grad()
            if mode == "image":
                logits = model(images)
            else:
                features = batch["features"].to(device)
                logits = model(images, features)

            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item()) * labels.size(0)

        average_loss = running_loss / max(len(train_loader.dataset), 1)
        print(f"{mode} epoch {epoch + 1}/{epochs} - train_loss={average_loss:.6f}")

        if validation_loader is not None and len(validation_loader.dataset) > 0:
            _, validation_probabilities, validation_future_returns = collect_outputs(validation_loader)
            epoch_threshold, epoch_validation_metrics = tune_decision_threshold(
                validation_probabilities,
                validation_loader.dataset.labels,
                validation_future_returns,
            )
            epoch_score = (
                epoch_validation_metrics["f1"],
                epoch_validation_metrics["sharpe"],
                epoch_validation_metrics["total_return"],
                epoch_validation_metrics["accuracy"],
            )
            if best_validation_score is None or epoch_score > best_validation_score:
                import copy

                best_validation_score = epoch_score
                best_threshold = epoch_threshold
                best_validation_metrics = epoch_validation_metrics
                best_state = copy.deepcopy(model.state_dict())
                best_epoch = epoch + 1
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1

            if epochs_without_improvement >= patience:
                print(f"{mode} early stopping at epoch {epoch + 1}; best epoch was {best_epoch}.")
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    threshold = best_threshold
    validation_metrics = best_validation_metrics
    if best_state is None and validation_loader is not None and len(validation_loader.dataset) > 0:
        _, validation_probabilities, validation_future_returns = collect_outputs(validation_loader)
        threshold, validation_metrics = tune_decision_threshold(
            validation_probabilities,
            validation_loader.dataset.labels,
            validation_future_returns,
        )

    model.eval()
    _, test_probabilities, _ = collect_outputs(test_loader)
    test_predictions = predictions_from_threshold(test_probabilities, threshold)

    validation_metrics = {
        **validation_metrics,
        "best_epoch": float(best_epoch or epochs_run or epochs),
        "epochs_run": float(epochs_run or epochs),
        "early_stopping_patience": float(patience),
    }
    return test_predictions, test_probabilities, threshold, validation_metrics


def train_image_model(
    split_data: SplitData,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    device: str,
) -> ModelArtifacts:

    components = build_torch_components()
    DataLoader = components["DataLoader"]
    ImageDataset = components["ImageDataset"]
    ImageOnlyModel = components["ImageOnlyModel"]

    train_idx, val_idx = train_validation_indices(len(split_data.train_df))
    train_frame = split_data.train_df.iloc[train_idx].copy().reset_index(drop=True)
    validation_frame = split_data.train_df.iloc[val_idx].copy().reset_index(drop=True)

    train_dataset = ImageDataset(train_frame)
    validation_dataset = ImageDataset(validation_frame)
    test_dataset = ImageDataset(split_data.test_df)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    validation_loader = DataLoader(validation_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    model = ImageOnlyModel()
    predictions, probabilities, threshold, validation_metrics = train_torch_model(
        model=model,
        train_loader=train_loader,
        validation_loader=validation_loader,
        test_loader=test_loader,
        mode="image",
        epochs=epochs,
        learning_rate=learning_rate,
        device=device,
    )

    return ModelArtifacts(
        name="image_cnn",
        predictions=predictions.astype(int),
        probabilities=probabilities.astype(np.float32),
        classification=classification_metrics(split_data.y_test, predictions),
        trading=simulate_trading(predictions, split_data.future_return_test),
        extra={
            "epochs": epochs,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "threshold": threshold,
            "validation": validation_metrics,
            "class_weighted_loss": True,
        },
    )


def train_hybrid_model(
    split_data: SplitData,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    device: str,
) -> ModelArtifacts:

    components = build_torch_components()
    DataLoader = components["DataLoader"]
    ImageDataset = components["ImageDataset"]
    HybridModel = components["HybridModel"]

    train_idx, val_idx = train_validation_indices(len(split_data.train_df))
    train_frame = split_data.train_df.iloc[train_idx].copy().reset_index(drop=True)
    validation_frame = split_data.train_df.iloc[val_idx].copy().reset_index(drop=True)
    selected_feature_columns, selected_feature_indices = select_hybrid_feature_columns(split_data)
    selected_feature_mean = split_data.feature_mean[selected_feature_indices]
    selected_feature_std = split_data.feature_std[selected_feature_indices]

    train_dataset = ImageDataset(
        train_frame,
        feature_columns=selected_feature_columns,
        feature_mean=selected_feature_mean,
        feature_std=selected_feature_std,
    )
    validation_dataset = ImageDataset(
        validation_frame,
        feature_columns=selected_feature_columns,
        feature_mean=selected_feature_mean,
        feature_std=selected_feature_std,
    )
    test_dataset = ImageDataset(
        split_data.test_df,
        feature_columns=selected_feature_columns,
        feature_mean=selected_feature_mean,
        feature_std=selected_feature_std,
    )

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    validation_loader = DataLoader(validation_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    model = HybridModel(num_features=len(selected_feature_columns))
    predictions, probabilities, threshold, validation_metrics = train_torch_model(
        model=model,
        train_loader=train_loader,
        validation_loader=validation_loader,
        test_loader=test_loader,
        mode="hybrid",
        epochs=epochs,
        learning_rate=learning_rate,
        device=device,
    )

    return ModelArtifacts(
        name="hybrid_cnn_features",
        predictions=predictions.astype(int),
        probabilities=probabilities.astype(np.float32),
        classification=classification_metrics(split_data.y_test, predictions),
        trading=simulate_trading(predictions, split_data.future_return_test),
        extra={
            "epochs": epochs,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "threshold": threshold,
            "validation": validation_metrics,
            "class_weighted_loss": True,
            "selected_feature_columns": selected_feature_columns,
        },
    )


def build_random_baseline(
    y_test: np.ndarray,
    future_return_test: np.ndarray,
    seed: int,
    trials: int = 1000,
) -> ModelArtifacts:

    rng = np.random.default_rng(seed)
    y_test = np.asarray(y_test, dtype=int)
    future_return_test = np.asarray(future_return_test, dtype=float)

    probability_trials = rng.uniform(0.0, 1.0, size=(trials, len(y_test))).astype(np.float32)
    prediction_trials = (probability_trials >= 0.5).astype(int)
    trading_trials = [simulate_trading(predictions, future_return_test) for predictions in prediction_trials]
    total_returns = np.asarray([trial["total_return"] for trial in trading_trials], dtype=float)
    sharpe_scores = np.asarray([trial["sharpe"] for trial in trading_trials], dtype=float)

    median_total_return = float(np.median(total_returns))
    selected_index = int(np.argmin(np.abs(total_returns - median_total_return)))
    probabilities = probability_trials[selected_index]
    predictions = prediction_trials[selected_index]

    return ModelArtifacts(
        name="random_median_baseline",
        predictions=predictions,
        probabilities=probabilities,
        classification=classification_metrics(y_test, predictions),
        trading=simulate_trading(predictions, future_return_test),
        extra={
            "seed": seed,
            "trials": trials,
            "selection": "trial closest to median total return",
            "mean_total_return": float(total_returns.mean()),
            "median_total_return": median_total_return,
            "p05_total_return": float(np.quantile(total_returns, 0.05)),
            "p95_total_return": float(np.quantile(total_returns, 0.95)),
            "mean_sharpe": float(sharpe_scores.mean()),
            "median_sharpe": float(np.median(sharpe_scores)),
        },
    )


def build_buy_and_hold_baseline(y_test: np.ndarray, future_return_test: np.ndarray) -> ModelArtifacts:

    predictions = np.ones_like(y_test, dtype=int)
    probabilities = np.ones_like(y_test, dtype=np.float32)

    return ModelArtifacts(
        name="buy_and_hold",
        predictions=predictions,
        probabilities=probabilities,
        classification=classification_metrics(y_test, predictions),
        trading=simulate_trading(predictions, future_return_test),
        extra={},
    )


def serialize_model_result(result: ModelArtifacts) -> dict[str, Any]:

    return {
        "name": result.name,
        "classification": result.classification,
        "trading": result.trading,
        "extra": result.extra,
    }


def write_text_report(path: str, title: str, sections: dict[str, Any]) -> None:

    with open(path, "w", encoding="utf-8") as handle:
        handle.write(f"{title}\n")
        handle.write("=" * len(title))
        handle.write("\n\n")

        for section_name, content in sections.items():
            handle.write(f"{section_name}\n")
            handle.write("-" * len(section_name))
            handle.write("\n")
            if isinstance(content, dict):
                handle.write(json.dumps(content, indent=2))
            else:
                handle.write(str(content))
            handle.write("\n\n")


def save_predictions(split_data: SplitData, results: dict[str, ModelArtifacts], results_dir: str) -> None:

    predictions_df = split_data.test_df.copy()
    predictions_df["y_true"] = split_data.y_test

    for key, result in results.items():
        predictions_df[f"y_pred_{key}"] = result.predictions
        predictions_df[f"prob_{key}"] = result.probabilities

    predictions_path = os.path.join(results_dir, "test_predictions.csv")
    predictions_df.to_csv(predictions_path, index=False)


def save_equity_curve_plot(results: dict[str, ModelArtifacts], future_returns: np.ndarray, results_dir: str) -> None:

    figure = go.Figure()

    for key, result in results.items():
        strategy_returns = np.where(result.predictions == 1, future_returns, 0.0)
        equity_curve = 1.0 + np.cumsum(strategy_returns)
        figure.add_trace(go.Scatter(y=equity_curve, mode="lines", name=key))

    figure.update_layout(
        title="Equity Curve Comparison",
        xaxis_title="Test Window",
        yaxis_title="Equity (1 + cumulative returns)",
        template="plotly_white",
    )
    figure.write_html(os.path.join(results_dir, "equity_curves.html"))


def print_comparison_summary(
    feature_result: ModelArtifacts,
    image_result: ModelArtifacts,
    hybrid_result: ModelArtifacts,
    random_result: ModelArtifacts,
    buy_hold_result: ModelArtifacts,
) -> None:

    print("\nMODEL COMPARISON:")
    print(f"Feature Model ({feature_result.name}):")
    print(f"- Accuracy: {feature_result.classification['accuracy']:.4f}")
    print(f"- F1: {feature_result.classification['f1']:.4f}")
    print(f"- Total Return: {feature_result.trading['total_return']:.4f}")
    print(f"- Sharpe: {feature_result.trading['sharpe']:.4f}")

    print("Image Model:")
    print(f"- Accuracy: {image_result.classification['accuracy']:.4f}")
    print(f"- F1: {image_result.classification['f1']:.4f}")
    print(f"- Total Return: {image_result.trading['total_return']:.4f}")
    print(f"- Sharpe: {image_result.trading['sharpe']:.4f}")

    print("Hybrid Model:")
    print(f"- Accuracy: {hybrid_result.classification['accuracy']:.4f}")
    print(f"- F1: {hybrid_result.classification['f1']:.4f}")
    print(f"- Total Return: {hybrid_result.trading['total_return']:.4f}")
    print(f"- Sharpe: {hybrid_result.trading['sharpe']:.4f}")

    print("Random Baseline:")
    print(f"- Accuracy: {random_result.classification['accuracy']:.4f}")
    print(f"- F1: {random_result.classification['f1']:.4f}")
    print(f"- Total Return: {random_result.trading['total_return']:.4f}")
    print(f"- Sharpe: {random_result.trading['sharpe']:.4f}")

    print("Buy & Hold:")
    print(f"- Accuracy: {buy_hold_result.classification['accuracy']:.4f}")
    print(f"- F1: {buy_hold_result.classification['f1']:.4f}")
    print(f"- Total Return: {buy_hold_result.trading['total_return']:.4f}")
    print(f"- Sharpe: {buy_hold_result.trading['sharpe']:.4f}")


def parse_args() -> argparse.Namespace:

    parser = argparse.ArgumentParser(description="Benchmark feature, image, and hybrid stock models.")
    parser.add_argument("--csv-path", default=os.path.join("dataset", "features.csv"))
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--train-ratio", type=float, default=0.7)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def main() -> None:

    args = parse_args()
    check_required_dependencies()
    set_seed(args.seed)
    ensure_results_dir(args.results_dir)

    if not os.path.exists(args.csv_path):
        raise FileNotFoundError(f"Could not find feature dataset: {args.csv_path}")

    components = build_torch_components()
    torch = components["torch"]
    if args.device == "cuda" and not torch.cuda.is_available():
        device = "cpu"
    else:
        device = args.device

    split_data = prepare_split(args.csv_path, train_ratio=args.train_ratio)
    print(
        f"Aligned rows: {len(split_data.train_df) + len(split_data.test_df)} | "
        f"train: {len(split_data.train_df)} | test: {len(split_data.test_df)}"
    )
    print(f"Model target: {TARGET_DEFINITION}.")
    print(f"Using {len(split_data.feature_columns)} numeric feature columns.")

    feature_result, all_feature_results = train_feature_baselines(split_data)
    image_result = train_image_model(
        split_data=split_data,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        device=device,
    )
    hybrid_result = train_hybrid_model(
        split_data=split_data,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        device=device,
    )
    neural_hybrid_result = hybrid_result
    hybrid_result = build_calibrated_late_fusion_hybrid(
        split_data=split_data,
        feature_result=feature_result,
        image_result=image_result,
        neural_hybrid_result=neural_hybrid_result,
    )
    random_result = build_random_baseline(split_data.y_test, split_data.future_return_test, seed=args.seed)
    buy_hold_result = build_buy_and_hold_baseline(split_data.y_test, split_data.future_return_test)

    write_text_report(
        os.path.join(args.results_dir, "feature_results.txt"),
        "Feature Model Results",
        {
            "selected_model": serialize_model_result(feature_result),
            "all_feature_models": {name: serialize_model_result(result) for name, result in all_feature_results.items()},
            "feature_columns": split_data.feature_columns,
            "target_definition": TARGET_DEFINITION,
        },
    )
    write_text_report(
        os.path.join(args.results_dir, "image_results.txt"),
        "Image Model Results",
        {
            "image_model": serialize_model_result(image_result),
            "target_definition": TARGET_DEFINITION,
        },
    )
    write_text_report(
        os.path.join(args.results_dir, "hybrid_results.txt"),
        "Hybrid Model Results",
        {
            "hybrid_model": serialize_model_result(hybrid_result),
            "neural_hybrid_model": serialize_model_result(neural_hybrid_result),
            "target_definition": TARGET_DEFINITION,
        },
    )

    comparison_results = {
        "feature": feature_result,
        "image": image_result,
        "hybrid": hybrid_result,
        "random": random_result,
        "buy_hold": buy_hold_result,
    }
    save_predictions(split_data, comparison_results, args.results_dir)
    save_equity_curve_plot(comparison_results, split_data.future_return_test, args.results_dir)

    write_text_report(
        os.path.join(args.results_dir, "comparison_summary.txt"),
        "Benchmark Comparison Summary",
        {
            "target_definition": TARGET_DEFINITION,
            "models": {name: serialize_model_result(result) for name, result in comparison_results.items()},
        },
    )

    print_comparison_summary(
        feature_result=feature_result,
        image_result=image_result,
        hybrid_result=hybrid_result,
        random_result=random_result,
        buy_hold_result=buy_hold_result,
    )


if __name__ == "__main__":
    main()
