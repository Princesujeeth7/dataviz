from __future__ import annotations

import json
import os
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots


DEFAULT_PLOT_DIR = os.path.join("results", "plots")
DEFAULT_HISTOGRAM_FEATURES = [
    "return_window",
    "volatility",
    "avg_body_size",
    "bullish_ratio",
    "momentum_last",
    "volume_ratio",
]
MODEL_KEYS = ["feature", "image", "hybrid", "random", "buy_hold"]
MODEL_PREDICTION_COLUMNS = {
    "feature": "y_pred_feature",
    "image": "y_pred_image",
    "hybrid": "y_pred_hybrid",
    "random": "y_pred_random",
    "buy_hold": "y_pred_buy_hold",
}
MODEL_DISPLAY_NAMES = {
    "feature": "Feature",
    "image": "Image",
    "hybrid": "Hybrid",
    "random": "Random",
    "buy_hold": "Buy & Hold",
}
MODEL_COLORS = {
    "Feature": "#2563eb",
    "Image": "#16a34a",
    "Hybrid": "#dc2626",
    "Random": "#7c3aed",
    "Buy & Hold": "#ea580c",
}


def _ensure_plot_dir(save_dir: str | None) -> str:

    target_dir = save_dir or DEFAULT_PLOT_DIR
    os.makedirs(target_dir, exist_ok=True)
    return target_dir


def _save_plotly_figure(figure: go.Figure, filename: str, save_dir: str | None = None) -> str:

    target_dir = _ensure_plot_dir(save_dir)
    output_path = os.path.join(target_dir, filename)
    figure.write_html(output_path)
    return output_path


def _safe_numeric_frame(frame: pd.DataFrame) -> pd.DataFrame:

    numeric_frame = frame.select_dtypes(include=[np.number]).copy()
    if numeric_frame.empty:
        return numeric_frame
    return numeric_frame.dropna(axis=1, how="all")


def _compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:

    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)

    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())

    accuracy = float((y_true == y_pred).mean()) if len(y_true) else 0.0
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


def _compute_max_drawdown(equity_curve: np.ndarray) -> float:

    if len(equity_curve) == 0:
        return 0.0
    running_peak = np.maximum.accumulate(equity_curve)
    drawdown = (equity_curve - running_peak) / np.where(running_peak == 0, 1.0, running_peak)
    return float(drawdown.min())


def _simulate_strategy(predictions: np.ndarray, future_returns: np.ndarray) -> dict[str, Any]:

    predictions = np.asarray(predictions).astype(int)
    future_returns = np.asarray(future_returns).astype(float)

    strategy_returns = np.where(predictions == 1, future_returns, 0.0)
    equity_curve = 1.0 + np.cumsum(strategy_returns)
    running_peak = np.maximum.accumulate(equity_curve) if len(equity_curve) else np.array([])
    drawdown = (
        (equity_curve - running_peak) / np.where(running_peak == 0, 1.0, running_peak)
        if len(equity_curve)
        else np.array([])
    )
    trade_returns = strategy_returns[predictions == 1]
    strategy_std = float(strategy_returns.std(ddof=0))

    return {
        "total_return": float(strategy_returns.sum()),
        "win_rate": float((trade_returns > 0).mean()) if len(trade_returns) else 0.0,
        "sharpe": float((strategy_returns.mean() / strategy_std) * np.sqrt(len(strategy_returns))) if strategy_std else 0.0,
        "max_drawdown": _compute_max_drawdown(equity_curve),
        "num_trades": int((predictions == 1).sum()),
        "avg_trade_return": float(trade_returns.mean()) if len(trade_returns) else 0.0,
        "trade_returns": trade_returns,
        "strategy_returns": strategy_returns,
        "equity_curve": equity_curve,
        "drawdown_curve": drawdown,
    }


def load_feature_dataset(csv_path: str = os.path.join("dataset", "features.csv")) -> pd.DataFrame:

    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Feature dataset not found: {csv_path}")

    frame = pd.read_csv(csv_path)
    numeric_columns = frame.select_dtypes(include=[np.number]).columns.tolist()
    if numeric_columns:
        frame[numeric_columns] = frame[numeric_columns].replace([np.inf, -np.inf], np.nan)
    return frame


def load_prediction_results(csv_path: str = os.path.join("results", "test_predictions.csv")) -> pd.DataFrame:

    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Prediction file not found: {csv_path}")

    frame = pd.read_csv(csv_path)
    numeric_columns = frame.select_dtypes(include=[np.number]).columns.tolist()
    if numeric_columns:
        frame[numeric_columns] = frame[numeric_columns].replace([np.inf, -np.inf], np.nan)
    return frame


def summarize_model_results(prediction_frame: pd.DataFrame) -> pd.DataFrame:

    required_columns = {"y_true", "future_return", *MODEL_PREDICTION_COLUMNS.values()}
    missing_columns = required_columns.difference(prediction_frame.columns)
    if missing_columns:
        raise ValueError(f"Prediction file is missing columns: {', '.join(sorted(missing_columns))}.")

    rows: list[dict[str, Any]] = []
    y_true = prediction_frame["y_true"].to_numpy(dtype=int)
    future_return = prediction_frame["future_return"].to_numpy(dtype=float)

    for model_key in MODEL_KEYS:
        prediction_column = MODEL_PREDICTION_COLUMNS[model_key]
        y_pred = prediction_frame[prediction_column].to_numpy(dtype=int)
        metrics = _compute_metrics(y_true, y_pred)
        trading = _simulate_strategy(y_pred, future_return)

        rows.append(
            {
                "model_key": model_key,
                "model": MODEL_DISPLAY_NAMES[model_key],
                "accuracy": metrics["accuracy"],
                "precision": metrics["precision"],
                "recall": metrics["recall"],
                "f1": metrics["f1"],
                "total_return": trading["total_return"],
                "sharpe": trading["sharpe"],
                "max_drawdown": trading["max_drawdown"],
                "win_rate": trading["win_rate"],
                "num_trades": trading["num_trades"],
                "avg_trade_return": trading["avg_trade_return"],
            }
        )

    return pd.DataFrame(rows)


def build_metric_explanations(prediction_frame: pd.DataFrame) -> list[str]:

    summary = summarize_model_results(prediction_frame)
    if summary.empty:
        return ["No benchmark rows are available yet."]

    best_f1 = summary.loc[summary["f1"].idxmax()]
    best_return = summary.loc[summary["total_return"].idxmax()]
    best_sharpe = summary.loc[summary["sharpe"].idxmax()]
    safest_drawdown = summary.loc[summary["max_drawdown"].idxmax()]

    return [
        f"{best_f1['model']} is strongest on F1 score ({best_f1['f1']:.3f}), so it balances up/down calls best.",
        f"{best_return['model']} produced the highest simulated total return ({best_return['total_return']:.3f}).",
        f"{best_sharpe['model']} has the best Sharpe score ({best_sharpe['sharpe']:.3f}), meaning the smoothest return per unit of volatility.",
        f"{safest_drawdown['model']} had the smallest worst drawdown ({safest_drawdown['max_drawdown']:.3f}); values closer to 0 are safer.",
    ]


def plot_feature_distributions(
    frame: pd.DataFrame,
    features: list[str] | None = None,
    save_dir: str | None = None,
    save_plot: bool = False,
) -> go.Figure:

    selected_features = features or DEFAULT_HISTOGRAM_FEATURES
    available_features = [feature for feature in selected_features if feature in frame.columns]
    if not available_features:
        raise ValueError("None of the requested feature columns are present in the dataset.")

    rows = []
    for feature in available_features:
        series = pd.to_numeric(frame[feature], errors="coerce").dropna()
        for value in series:
            rows.append({"feature": feature, "value": value})

    plot_frame = pd.DataFrame(rows)
    figure = px.histogram(
        plot_frame,
        x="value",
        facet_col="feature",
        facet_col_wrap=2,
        nbins=40,
        marginal="box",
        opacity=0.8,
        color_discrete_sequence=["#1f77b4"],
        title="Feature Distributions",
    )
    figure.update_layout(showlegend=False, height=700)
    figure.update_xaxes(title_text="Feature Value")
    figure.update_yaxes(title_text="Count")

    if save_plot:
        _save_plotly_figure(figure, "feature_distributions.html", save_dir=save_dir)
    return figure


def plot_correlation_heatmap(
    frame: pd.DataFrame,
    save_dir: str | None = None,
    save_plot: bool = False,
) -> go.Figure:

    numeric_frame = _safe_numeric_frame(frame)
    helper_columns = {"start_index", "end_index", "next_direction", "future_return", "future_class"}
    numeric_frame = numeric_frame.drop(columns=[column for column in helper_columns if column in numeric_frame], errors="ignore")
    if numeric_frame.empty:
        raise ValueError("No numeric columns are available for the correlation heatmap.")

    correlation = numeric_frame.corr(numeric_only=True).fillna(0.0)
    figure = px.imshow(
        correlation,
        text_auto=".2f",
        color_continuous_scale="RdBu_r",
        aspect="auto",
        title="Feature Correlation Heatmap (Labels and Index Columns Hidden)",
    )
    figure.update_layout(height=720, margin=dict(l=40, r=30, t=80, b=40))

    if save_plot:
        _save_plotly_figure(figure, "correlation_heatmap.html", save_dir=save_dir)
    return figure


def plot_feature_vs_label_boxplots(
    frame: pd.DataFrame,
    features: list[str] | None = None,
    label_column: str = "future_class",
    save_dir: str | None = None,
    save_plot: bool = False,
) -> go.Figure:

    if label_column not in frame.columns:
        raise ValueError(f"Label column not found: {label_column}")

    candidate_features = features or ["RSI_14", "bullish_ratio", "return_window", "volatility", "avg_body_size"]
    available_features = [feature for feature in candidate_features if feature in frame.columns]
    if not available_features:
        raise ValueError("No requested feature columns are available for feature-vs-label analysis.")

    rows = []
    for feature in available_features:
        feature_values = pd.to_numeric(frame[feature], errors="coerce")
        label_values = frame[label_column]
        valid_mask = feature_values.notna() & label_values.notna()
        for value, label in zip(feature_values[valid_mask], label_values[valid_mask], strict=False):
            rows.append({"feature": feature, "value": value, "label": str(label)})

    plot_frame = pd.DataFrame(rows)
    figure = px.box(
        plot_frame,
        x="label",
        y="value",
        color="label",
        facet_col="feature",
        facet_col_wrap=2,
        points="outliers",
        title=f"Feature vs {label_column} Analysis",
    )
    figure.update_layout(height=700, legend_title_text=label_column)
    figure.update_xaxes(title_text=label_column)
    figure.update_yaxes(title_text="Feature Value")

    if save_plot:
        _save_plotly_figure(figure, "feature_vs_label_boxplots.html", save_dir=save_dir)
    return figure


def plot_label_distribution(
    frame: pd.DataFrame,
    save_dir: str | None = None,
    save_plot: bool = False,
) -> go.Figure:

    label_columns = [column for column in ["next_direction", "future_class"] if column in frame.columns]
    if not label_columns:
        raise ValueError("The dataset does not contain label columns for distribution analysis.")

    rows = []
    for column in label_columns:
        counts = frame[column].dropna().astype(str).value_counts().sort_index()
        for label, count in counts.items():
            rows.append({"label_name": column, "label_value": label, "count": int(count)})

    plot_frame = pd.DataFrame(rows)
    figure = px.bar(
        plot_frame,
        x="label_value",
        y="count",
        color="label_name",
        barmode="group",
        facet_col="label_name",
        title="Label Distribution",
    )
    figure.update_layout(height=500, showlegend=False)
    figure.update_xaxes(title_text="Label")
    figure.update_yaxes(title_text="Count")

    if save_plot:
        _save_plotly_figure(figure, "label_distribution.html", save_dir=save_dir)
    return figure


def plot_model_comparison(
    prediction_frame: pd.DataFrame,
    save_dir: str | None = None,
    save_plot: bool = False,
) -> go.Figure:

    summary = summarize_model_results(prediction_frame)
    model_colors = [MODEL_COLORS.get(model, "#64748b") for model in summary["model"]]

    figure = make_subplots(
        rows=2,
        cols=2,
        specs=[
            [{}, {}],
            [{}, {"secondary_y": True}],
        ],
        subplot_titles=(
            "Prediction Quality (Higher Is Better)",
            "Return and Drawdown",
            "Sharpe Score (Higher Is Smoother)",
            "Trade Behavior",
        ),
        vertical_spacing=0.16,
        horizontal_spacing=0.1,
    )

    classification_metrics = [
        ("accuracy", "Accuracy", "#2563eb"),
        ("precision", "Precision", "#0891b2"),
        ("recall", "Recall", "#16a34a"),
        ("f1", "F1", "#dc2626"),
    ]
    for metric_key, label, color in classification_metrics:
        figure.add_trace(
            go.Bar(
                x=summary["model"],
                y=summary[metric_key],
                name=label,
                marker_color=color,
                hovertemplate="%{x}<br>" + label + ": %{y:.3f}<extra></extra>",
            ),
            row=1,
            col=1,
        )

    figure.add_trace(
        go.Bar(
            x=summary["model"],
            y=summary["total_return"],
            name="Total Return",
            marker_color="#16a34a",
            hovertemplate="%{x}<br>Total return: %{y:.3f}<extra></extra>",
        ),
        row=1,
        col=2,
    )
    figure.add_trace(
        go.Bar(
            x=summary["model"],
            y=summary["max_drawdown"],
            name="Max Drawdown",
            marker_color="#ef4444",
            hovertemplate="%{x}<br>Max drawdown: %{y:.3f}<extra></extra>",
        ),
        row=1,
        col=2,
    )
    figure.add_hline(y=0, line_color="#94a3b8", line_width=1, row=1, col=2)

    figure.add_trace(
        go.Bar(
            x=summary["model"],
            y=summary["sharpe"],
            name="Sharpe",
            marker_color=model_colors,
            hovertemplate="%{x}<br>Sharpe: %{y:.3f}<extra></extra>",
            showlegend=False,
        ),
        row=2,
        col=1,
    )

    figure.add_trace(
        go.Bar(
            x=summary["model"],
            y=summary["win_rate"],
            name="Win Rate",
            marker_color="#0f766e",
            hovertemplate="%{x}<br>Win rate: %{y:.1%}<extra></extra>",
        ),
        row=2,
        col=2,
        secondary_y=False,
    )
    figure.add_trace(
        go.Scatter(
            x=summary["model"],
            y=summary["num_trades"],
            name="Trades",
            mode="lines+markers",
            line=dict(color="#7c3aed", width=3),
            marker=dict(size=8),
            hovertemplate="%{x}<br>Trades: %{y}<extra></extra>",
        ),
        row=2,
        col=2,
        secondary_y=True,
    )

    figure.update_layout(
        title=(
            "Benchmark Evaluation Summary<br>"
            "<sup>Use F1 for prediction quality, total return for profit, Sharpe for smoothness, "
            "and drawdown for downside risk.</sup>"
        ),
        template="plotly_white",
        height=880,
        barmode="group",
        legend=dict(orientation="h", yanchor="bottom", y=1.04, xanchor="left", x=0),
        margin=dict(l=50, r=50, t=130, b=70),
    )
    figure.update_yaxes(title_text="Score", range=[0, 1], row=1, col=1)
    figure.update_yaxes(title_text="Return", row=1, col=2)
    figure.update_yaxes(title_text="Sharpe", row=2, col=1)
    figure.update_yaxes(title_text="Win Rate", range=[0, 1], row=2, col=2, secondary_y=False)
    figure.update_yaxes(title_text="Number of Trades", row=2, col=2, secondary_y=True)
    figure.update_xaxes(title_text="", tickangle=-20)

    if save_plot:
        _save_plotly_figure(figure, "model_comparison.html", save_dir=save_dir)
    return figure


def plot_confusion_matrix(
    prediction_frame: pd.DataFrame,
    model_key: str,
    save_dir: str | None = None,
    save_plot: bool = False,
) -> go.Figure:

    if model_key not in MODEL_PREDICTION_COLUMNS:
        raise ValueError(f"Unsupported model key: {model_key}")

    y_true = prediction_frame["y_true"].to_numpy(dtype=int)
    y_pred = prediction_frame[MODEL_PREDICTION_COLUMNS[model_key]].to_numpy(dtype=int)

    matrix = np.zeros((2, 2), dtype=int)
    for actual, predicted in zip(y_true, y_pred, strict=False):
        matrix[int(actual), int(predicted)] += 1

    figure = px.imshow(
        matrix,
        text_auto=True,
        x=["Predicted Down/Flat", "Predicted Up"],
        y=["Actual Down/Flat", "Actual Up"],
        color_continuous_scale="Blues",
        title=f"{MODEL_DISPLAY_NAMES[model_key]} Confusion Matrix",
    )
    figure.update_layout(height=460, margin=dict(l=40, r=30, t=70, b=40))

    if save_plot:
        _save_plotly_figure(figure, f"confusion_matrix_{model_key}.html", save_dir=save_dir)
    return figure


def plot_equity_curve(
    prediction_frame: pd.DataFrame,
    save_dir: str | None = None,
    save_plot: bool = False,
) -> go.Figure:

    future_return = prediction_frame["future_return"].to_numpy(dtype=float)
    x_axis = prediction_frame["start_index"] if "start_index" in prediction_frame.columns else np.arange(len(prediction_frame))

    figure = go.Figure()
    for model_key in MODEL_KEYS:
        strategy = _simulate_strategy(
            prediction_frame[MODEL_PREDICTION_COLUMNS[model_key]].to_numpy(dtype=int),
            future_return,
        )
        figure.add_trace(
            go.Scatter(
                x=x_axis,
                y=strategy["equity_curve"],
                mode="lines",
                name=MODEL_DISPLAY_NAMES[model_key],
                line=dict(width=3),
                hovertemplate="Window %{x}<br>Equity: %{y:.3f}<extra>%{fullData.name}</extra>",
            )
        )

    figure.add_hline(y=1.0, line_dash="dash", line_color="#94a3b8", annotation_text="Start equity")
    figure.update_layout(
        title=(
            "Equity Curve Comparison<br>"
            "<sup>Each line starts at 1.0. A rising line means the model's long-only trades are adding return.</sup>"
        ),
        xaxis_title="Window Index",
        yaxis_title="Equity, Starting at 1.0",
        template="plotly_white",
        height=620,
        margin=dict(l=50, r=30, t=90, b=50),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
    )

    if save_plot:
        _save_plotly_figure(figure, "equity_curve.html", save_dir=save_dir)
    return figure


def plot_drawdown(
    prediction_frame: pd.DataFrame,
    save_dir: str | None = None,
    save_plot: bool = False,
) -> go.Figure:

    future_return = prediction_frame["future_return"].to_numpy(dtype=float)
    x_axis = prediction_frame["start_index"] if "start_index" in prediction_frame.columns else np.arange(len(prediction_frame))

    figure = go.Figure()
    for model_key in MODEL_KEYS:
        strategy = _simulate_strategy(
            prediction_frame[MODEL_PREDICTION_COLUMNS[model_key]].to_numpy(dtype=int),
            future_return,
        )
        figure.add_trace(
            go.Scatter(
                x=x_axis,
                y=strategy["drawdown_curve"],
                mode="lines",
                name=MODEL_DISPLAY_NAMES[model_key],
                line=dict(width=3),
                hovertemplate="Window %{x}<br>Drawdown: %{y:.3f}<extra>%{fullData.name}</extra>",
            )
        )

    figure.add_hline(y=0.0, line_dash="dash", line_color="#94a3b8")
    figure.update_layout(
        title=(
            "Drawdown Comparison<br>"
            "<sup>Closer to 0 is better. Deeper negative values mean larger peak-to-trough losses.</sup>"
        ),
        xaxis_title="Window Index",
        yaxis_title="Drawdown",
        template="plotly_white",
        height=620,
        margin=dict(l=50, r=30, t=90, b=50),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
    )

    if save_plot:
        _save_plotly_figure(figure, "drawdown_curve.html", save_dir=save_dir)
    return figure


def plot_trade_distribution(
    prediction_frame: pd.DataFrame,
    model_key: str,
    save_dir: str | None = None,
    save_plot: bool = False,
) -> go.Figure:

    if model_key not in MODEL_PREDICTION_COLUMNS:
        raise ValueError(f"Unsupported model key: {model_key}")

    future_return = prediction_frame["future_return"].to_numpy(dtype=float)
    predictions = prediction_frame[MODEL_PREDICTION_COLUMNS[model_key]].to_numpy(dtype=int)
    trade_returns = _simulate_strategy(predictions, future_return)["trade_returns"]

    if len(trade_returns) == 0:
        raise ValueError(f"No trades were generated for model: {model_key}")

    figure = px.histogram(
        x=trade_returns,
        nbins=40,
        marginal="box",
        color_discrete_sequence=["#2ca02c"],
        title=f"{MODEL_DISPLAY_NAMES[model_key]} Trade Profit Distribution",
        labels={"x": "Trade Return"},
    )
    figure.update_layout(height=500, showlegend=False)
    figure.update_yaxes(title_text="Trade Count")

    if save_plot:
        _save_plotly_figure(figure, f"trade_distribution_{model_key}.html", save_dir=save_dir)
    return figure


def build_dashboard_payload(
    feature_csv_path: str = os.path.join("dataset", "features.csv"),
    predictions_csv_path: str = os.path.join("results", "test_predictions.csv"),
) -> dict[str, pd.DataFrame]:

    return {
        "dataset": load_feature_dataset(feature_csv_path),
        "predictions": load_prediction_results(predictions_csv_path),
    }
