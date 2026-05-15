import json
import os
import re
import time
from datetime import date, datetime, timedelta

import pandas as pd
import streamlit as st

from benchmarking import (
    TARGET_DEFINITION,
    build_buy_and_hold_baseline,
    build_calibrated_late_fusion_hybrid,
    build_random_baseline,
    check_required_dependencies,
    ensure_results_dir,
    prepare_split_from_frame,
    save_predictions,
    serialize_model_result,
    set_seed,
    train_feature_baselines,
    train_hybrid_model,
    train_image_model,
    write_text_report,
)
from utils.chart_generator import create_candlestick_figure, generate_sliding_window_images
from utils.data_fetch import fetch_stock_data
from utils.dataset_builder import FUTURE_K, build_dataset
from utils.search import TickerSearchError, search_tickers
from utils.visualization import (
    build_metric_explanations,
    plot_correlation_heatmap,
    plot_confusion_matrix,
    plot_drawdown,
    plot_equity_curve,
    plot_feature_distributions,
    plot_label_distribution,
    plot_model_comparison,
    summarize_model_results,
)


DATASET_ROOT = "dataset"
DATASET_RUNS_ROOT = "dataset_runs"
RESULTS_DIR = "results"
FEATURES_CSV_PATH = os.path.join(DATASET_ROOT, "features.csv")
PLOTS_DIR = os.path.join(RESULTS_DIR, "plots")
TIMEFRAME_OPTIONS = ["1m", "2m", "5m", "15m", "30m", "60m", "90m", "1h", "1d", "5d", "1wk", "1mo"]
SEARCH_DEBOUNCE_SECONDS = 0.4
LABEL_COLUMNS = ["image_path", "start_index", "end_index", "next_direction", "future_return", "future_class"]
LABEL_VALUE_COLUMNS = {"next_direction", "future_return", "future_class"}


def initialize_state() -> None:

    st.session_state.setdefault("stock_data", None)
    st.session_state.setdefault("ticker", "")
    st.session_state.setdefault("ticker_query", "")
    st.session_state.setdefault("selected_ticker", "")
    st.session_state.setdefault("search_results", [])
    st.session_state.setdefault("search_error", None)
    st.session_state.setdefault("last_search_query", "")
    st.session_state.setdefault("last_query_change_at", 0.0)
    st.session_state.setdefault("dataset_ready", False)
    st.session_state.setdefault("dataset_df", None)
    st.session_state.setdefault("benchmark_results", None)
    st.session_state.setdefault("benchmark_predictions", None)
    st.session_state.setdefault("active_run", None)


def reset_dataset_state() -> None:

    st.session_state["dataset_ready"] = False
    st.session_state["dataset_df"] = None
    st.session_state["benchmark_results"] = None
    st.session_state["benchmark_predictions"] = None
    st.session_state["active_run"] = None


def sanitize_run_fragment(value: str) -> str:

    sanitized = re.sub(r"[^A-Za-z0-9_.-]", "_", value.strip().upper())
    return sanitized.strip("_") or "UNKNOWN"


def create_run_paths(ticker: str) -> dict[str, str]:

    os.makedirs(DATASET_RUNS_ROOT, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_ticker = sanitize_run_fragment(ticker)
    run_id = f"run_{timestamp}_{safe_ticker}"
    run_root = os.path.join(DATASET_RUNS_ROOT, run_id)

    suffix = 1
    while os.path.exists(run_root):
        suffix += 1
        run_id = f"run_{timestamp}_{safe_ticker}_{suffix}"
        run_root = os.path.join(DATASET_RUNS_ROOT, run_id)

    paths = {
        "run_id": run_id,
        "run_root": run_root,
        "images_dir": os.path.join(run_root, "images"),
        "features_dir": os.path.join(run_root, "features"),
        "labels_dir": os.path.join(run_root, "labels"),
        "results_dir": os.path.join(run_root, "results"),
        "plots_dir": os.path.join(run_root, "results", "plots"),
    }

    for key in ["images_dir", "features_dir", "labels_dir", "results_dir", "plots_dir"]:
        os.makedirs(paths[key], exist_ok=True)

    return paths


def write_run_tables(dataset_df: pd.DataFrame, run_paths: dict[str, str]) -> dict[str, str]:

    feature_columns = [column for column in dataset_df.columns if column not in LABEL_VALUE_COLUMNS]
    label_columns = [column for column in LABEL_COLUMNS if column in dataset_df.columns]

    features_path = os.path.join(run_paths["features_dir"], "features.csv")
    labels_path = os.path.join(run_paths["labels_dir"], "future_labels.csv")
    full_dataset_path = os.path.join(run_paths["features_dir"], "full_dataset.csv")

    dataset_df[feature_columns].to_csv(features_path, index=False)
    dataset_df[label_columns].to_csv(labels_path, index=False)
    dataset_df.to_csv(full_dataset_path, index=False)

    return {
        "features_csv": features_path,
        "labels_csv": labels_path,
        "full_dataset_csv": full_dataset_path,
        "benchmark_csv": os.path.join(run_paths["run_root"], "features.csv"),
    }


def write_run_manifest(run_paths: dict[str, str], metadata: dict[str, object]) -> str:

    manifest_path = os.path.join(run_paths["run_root"], "manifest.json")
    payload = {
        "run_id": run_paths["run_id"],
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        **metadata,
        "paths": {
            "images_dir": run_paths["images_dir"],
            "features_dir": run_paths["features_dir"],
            "labels_dir": run_paths["labels_dir"],
            "results_dir": run_paths["results_dir"],
            "plots_dir": run_paths["plots_dir"],
        },
    }

    with open(manifest_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)

    return manifest_path


def update_run_manifest(manifest_path: str | None, updates: dict[str, object]) -> None:

    if not manifest_path or not os.path.exists(manifest_path):
        return

    try:
        with open(manifest_path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except (OSError, json.JSONDecodeError):
        return

    payload.update(updates)
    with open(manifest_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)


def validate_inputs(
    ticker: str,
    start_date: date,
    end_date: date,
    window_size: int,
    step_size: int,
) -> list[str]:

    errors: list[str] = []

    if not ticker.strip():
        errors.append("Ticker is required.")

    if start_date > end_date:
        errors.append("Start date must be earlier than or equal to end date.")

    if window_size <= 0:
        errors.append("Window size must be greater than 0.")

    if step_size <= 0:
        errors.append("Step size must be greater than 0.")

    return errors


def render_dataframe(data: pd.DataFrame) -> None:

    st.subheader("Fetched OHLCV Data")
    st.dataframe(data, use_container_width=True)


def render_chart(data: pd.DataFrame, ticker: str) -> None:

    st.subheader(f"{ticker.upper()} Candlestick Chart")
    figure = create_candlestick_figure(data, f"{ticker.upper()} Price Chart")
    st.plotly_chart(figure, use_container_width=True)


def visualize_dataset(df: pd.DataFrame, plots_dir: str = PLOTS_DIR) -> None:

    st.subheader("Dataset Visualization")
    feature_figure = plot_feature_distributions(df, save_plot=True, save_dir=plots_dir)
    correlation_figure = plot_correlation_heatmap(df, save_plot=True, save_dir=plots_dir)
    label_figure = plot_label_distribution(df, save_plot=True, save_dir=plots_dir)

    st.plotly_chart(feature_figure, use_container_width=True)
    st.plotly_chart(correlation_figure, use_container_width=True)
    st.plotly_chart(label_figure, use_container_width=True)


def run_benchmark(
    df: pd.DataFrame,
    results_dir: str = RESULTS_DIR,
    plots_dir: str | None = None,
    epochs: int = 60,
) -> tuple[dict[str, dict[str, object]], pd.DataFrame]:

    check_required_dependencies()
    ensure_results_dir(results_dir)
    active_plots_dir = plots_dir or os.path.join(results_dir, "plots")
    os.makedirs(active_plots_dir, exist_ok=True)
    set_seed(42)

    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    split_data = prepare_split_from_frame(df, train_ratio=0.7)

    feature_result, all_feature_results = train_feature_baselines(split_data)
    image_result = train_image_model(
        split_data=split_data,
        epochs=epochs,
        batch_size=16,
        learning_rate=1e-3,
        device=device,
    )
    hybrid_result = train_hybrid_model(
        split_data=split_data,
        epochs=epochs,
        batch_size=16,
        learning_rate=1e-3,
        device=device,
    )
    neural_hybrid_result = hybrid_result
    hybrid_result = build_calibrated_late_fusion_hybrid(
        split_data=split_data,
        feature_result=feature_result,
        image_result=image_result,
        neural_hybrid_result=neural_hybrid_result,
    )
    random_result = build_random_baseline(split_data.y_test, split_data.future_return_test, seed=42)
    buy_hold_result = build_buy_and_hold_baseline(split_data.y_test, split_data.future_return_test)

    comparison_results = {
        "feature": feature_result,
        "image": image_result,
        "hybrid": hybrid_result,
        "random": random_result,
        "buy_hold": buy_hold_result,
    }

    write_text_report(
        os.path.join(results_dir, "feature_results.txt"),
        "Feature Model Results",
        {
            "selected_model": serialize_model_result(feature_result),
            "all_feature_models": {name: serialize_model_result(result) for name, result in all_feature_results.items()},
            "feature_columns": split_data.feature_columns,
            "target_definition": TARGET_DEFINITION,
        },
    )
    write_text_report(
        os.path.join(results_dir, "image_results.txt"),
        "Image Model Results",
        {"image_model": serialize_model_result(image_result), "target_definition": TARGET_DEFINITION},
    )
    write_text_report(
        os.path.join(results_dir, "hybrid_results.txt"),
        "Hybrid Model Results",
        {
            "hybrid_model": serialize_model_result(hybrid_result),
            "neural_hybrid_model": serialize_model_result(neural_hybrid_result),
            "target_definition": TARGET_DEFINITION,
        },
    )
    write_text_report(
        os.path.join(results_dir, "comparison_summary.txt"),
        "Benchmark Comparison Summary",
        {
            "target_definition": TARGET_DEFINITION,
            "models": {name: serialize_model_result(result) for name, result in comparison_results.items()},
        },
    )
    save_predictions(split_data, comparison_results, results_dir)

    benchmark_predictions = split_data.test_df.copy()
    benchmark_predictions["y_true"] = split_data.y_test
    for name, result in comparison_results.items():
        benchmark_predictions[f"y_pred_{name}"] = result.predictions
        benchmark_predictions[f"prob_{name}"] = result.probabilities

    serialized_results = {name: serialize_model_result(result) for name, result in comparison_results.items()}
    return serialized_results, benchmark_predictions


def format_ticker_option(result: dict[str, str]) -> str:

    return f"{result['symbol']} - {result['name']} ({result['exchange']})"


def update_search_results(query: str) -> None:

    clean_query = query.strip()
    last_query = st.session_state.get("last_search_query", "")

    if clean_query != last_query:
        st.session_state["last_search_query"] = clean_query
        st.session_state["last_query_change_at"] = time.monotonic()
        st.session_state["search_results"] = []
        st.session_state["search_error"] = None
        st.session_state["selected_ticker"] = ""

    if len(clean_query) < 2:
        st.session_state["search_results"] = []
        st.session_state["search_error"] = None
        return

    elapsed = time.monotonic() - float(st.session_state.get("last_query_change_at", 0.0))
    if elapsed < SEARCH_DEBOUNCE_SECONDS:
        time.sleep(SEARCH_DEBOUNCE_SECONDS - elapsed)
        st.rerun()

    try:
        results = search_tickers(clean_query)
    except TickerSearchError as exc:
        st.session_state["search_results"] = []
        st.session_state["search_error"] = str(exc)
        return

    st.session_state["search_results"] = results
    st.session_state["search_error"] = None


def main() -> None:

    st.set_page_config(page_title="Stock Market Dataset Builder", layout="wide")
    initialize_state()
    os.makedirs(DATASET_ROOT, exist_ok=True)
    os.makedirs(DATASET_RUNS_ROOT, exist_ok=True)

    st.title("Stock Market Dataset Builder")
    st.write(
        "Fetch stock OHLCV data, preview candlestick charts, and generate sliding-window chart images "
        "for your visualization dataset."
    )

    today = date.today()
    default_start = today - timedelta(days=180)
    default_query = st.session_state.get("ticker_query") or st.session_state.get("ticker", "")

    col1, col2, col3 = st.columns(3)
    with col1:
        search_query = st.text_input(
            "Search Company or Ticker",
            value=default_query,
            placeholder="apple, tesla, reliance or AAPL",
        )
        update_search_results(search_query)
        search_results = st.session_state.get("search_results", [])
        search_error = st.session_state.get("search_error")

        if search_query.strip() and len(search_query.strip()) < 2:
            st.caption("Type at least 2 characters to search for ticker suggestions.")
        elif search_error:
            st.warning(search_error)
        elif search_query.strip() and not search_results:
            st.info("No ticker suggestions found. Try a different company name or a more specific ticker.")

        selected_ticker = ""
        if search_results:
            option_labels = [format_ticker_option(result) for result in search_results]
            selected_symbol = st.session_state.get("selected_ticker", "")
            default_index = 0

            if selected_symbol:
                for index, result in enumerate(search_results):
                    if result["symbol"] == selected_symbol:
                        default_index = index
                        break

            selected_label = st.selectbox(
                "Select Matching Ticker",
                options=option_labels,
                index=default_index,
            )
            selected_result = search_results[option_labels.index(selected_label)]
            selected_ticker = selected_result["symbol"]
            st.session_state["selected_ticker"] = selected_ticker
            st.caption(f"Selected ticker: `{selected_ticker}`")

        timeframe = st.selectbox("Timeframe", options=TIMEFRAME_OPTIONS, index=8)
    with col2:
        start_date = st.date_input("Start Date", value=default_start)
        window_size = st.number_input("Sliding Window Size", min_value=1, value=20, step=1)
    with col3:
        end_date = st.date_input("End Date", value=today)
        step_size = st.number_input("Step Size", min_value=1, value=5, step=1)

    st.session_state["ticker_query"] = search_query
    fetch_data = st.button("Fetch Data", type="primary")

    if fetch_data:
        reset_dataset_state()
        errors = validate_inputs(
            ticker=selected_ticker,
            start_date=start_date,
            end_date=end_date,
            window_size=int(window_size),
            step_size=int(step_size),
        )

        if errors:
            for error in errors:
                st.error(error)
        else:
            with st.spinner("Fetching stock data..."):
                data, error_message = fetch_stock_data(
                    ticker=selected_ticker,
                    start_date=start_date,
                    end_date=end_date,
                    interval=timeframe,
                )

            if error_message:
                st.error(error_message)
                st.session_state["stock_data"] = None
            else:
                st.session_state["stock_data"] = data
                st.session_state["ticker"] = selected_ticker.strip().upper()
                st.success(f"Fetched {len(data)} rows for {selected_ticker.strip().upper()}.")

    data = st.session_state.get("stock_data")
    saved_ticker = st.session_state.get("ticker", "").strip()

    if isinstance(data, pd.DataFrame) and not data.empty:
        render_dataframe(data)
        render_chart(data, saved_ticker)

        dataset_length = len(data)
        if int(window_size) > dataset_length:
            st.error(
                f"Window size ({int(window_size)}) cannot be greater than the dataset length ({dataset_length})."
            )
        else:
            labeled_window_stop = dataset_length - int(window_size) - FUTURE_K
            if labeled_window_stop <= 0:
                st.warning(
                    f"Not enough rows to create labeled windows. Need more than "
                    f"{int(window_size) + FUTURE_K} rows for a {FUTURE_K}-step future label."
                )
            else:
                possible_windows = ((labeled_window_stop - 1) // int(step_size)) + 1

                st.info(
                    f"Ready to generate {possible_windows} linked image/label row(s) in a new `{DATASET_RUNS_ROOT}` "
                    f"run using window size {int(window_size)}, step size {int(step_size)}, "
                    f"and future horizon {FUTURE_K}."
                )

                if st.button("Generate Full Dataset (Images + Features)"):
                    with st.spinner("Generating images and features dataset..."):
                        try:
                            run_paths = create_run_paths(saved_ticker)
                            image_paths = generate_sliding_window_images(
                                data=data,
                                ticker=saved_ticker,
                                window_size=int(window_size),
                                step_size=int(step_size),
                                output_dir=run_paths["images_dir"],
                                max_start_exclusive=labeled_window_stop,
                            )
                            dataset_df = build_dataset(
                                data=data,
                                ticker=saved_ticker,
                                window_size=int(window_size),
                                step_size=int(step_size),
                                output_dir=run_paths["run_root"],
                            )
                            run_files = write_run_tables(dataset_df, run_paths)
                            dataset_df.to_csv(FEATURES_CSV_PATH, index=False)
                            manifest_path = write_run_manifest(
                                run_paths,
                                {
                                    "ticker": saved_ticker,
                                    "start_date": start_date.isoformat(),
                                    "end_date": end_date.isoformat(),
                                    "interval": timeframe,
                                    "window_size": int(window_size),
                                    "step_size": int(step_size),
                                    "future_horizon": FUTURE_K,
                                    "image_count": len(image_paths),
                                    "dataset_rows": len(dataset_df),
                                    "latest_compatibility_csv": FEATURES_CSV_PATH,
                                    "csv_files": run_files,
                                },
                            )
                        except ValueError as exc:
                            st.error(str(exc))
                        except Exception as exc:  
                            st.error(f"Failed to generate full dataset: {exc}")
                        else:
                            st.success(
                                f"Generated {len(image_paths)} image(s) and saved {len(dataset_df)} dataset row(s)."
                            )
                            st.session_state["dataset_ready"] = True
                            st.session_state["dataset_df"] = dataset_df
                            st.session_state["benchmark_results"] = None
                            st.session_state["benchmark_predictions"] = None
                            st.session_state["active_run"] = {
                                **run_paths,
                                **run_files,
                                "manifest_path": manifest_path,
                            }
                            st.caption(f"Run folder: {run_paths['run_root']}")
                            st.caption(f"Full benchmark CSV: {run_files['benchmark_csv']}")
                            st.caption(f"Feature-only CSV: {run_files['features_csv']}")
                            st.caption(f"Future-label CSV: {run_files['labels_csv']}")
                            st.caption(f"Latest compatibility CSV: {FEATURES_CSV_PATH}")
                            if image_paths:
                                st.caption(f"Last saved image: {image_paths[-1]}")

    if st.session_state.get("dataset_ready"):
        dataset_frame = st.session_state.get("dataset_df")
        if isinstance(dataset_frame, pd.DataFrame) and not dataset_frame.empty:
            active_run = st.session_state.get("active_run") or {}
            active_results_dir = active_run.get("results_dir", RESULTS_DIR)
            active_plots_dir = active_run.get("plots_dir", PLOTS_DIR)

            st.divider()
            st.subheader("Analysis Section")
            if active_run:
                st.caption(f"Active run: {active_run['run_root']}")

            action_col1, action_col2 = st.columns(2)
            visualize_clicked = action_col1.button("Visualize Dataset")
            benchmark_clicked = action_col2.button("Run Benchmark & Show Results")

            if visualize_clicked:
                with st.spinner("Building dataset visualizations..."):
                    try:
                        visualize_dataset(dataset_frame, plots_dir=active_plots_dir)
                        update_run_manifest(
                            active_run.get("manifest_path"),
                            {
                                "visualizations_updated_at": datetime.now().isoformat(timespec="seconds"),
                                "plot_outputs": {
                                    "plots_dir": active_plots_dir,
                                    "feature_distributions": os.path.join(active_plots_dir, "feature_distributions.html"),
                                    "correlation_heatmap": os.path.join(active_plots_dir, "correlation_heatmap.html"),
                                    "label_distribution": os.path.join(active_plots_dir, "label_distribution.html"),
                                },
                            },
                        )
                    except Exception as exc:
                        st.error(f"Failed to visualize dataset: {exc}")

            if benchmark_clicked:
                with st.spinner("Running benchmark and preparing results..."):
                    try:
                        benchmark_results, benchmark_predictions = run_benchmark(
                            dataset_frame,
                            results_dir=active_results_dir,
                            plots_dir=active_plots_dir,
                        )
                    except Exception as exc:
                        st.error(f"Benchmark failed: {exc}")
                    else:
                        st.session_state["benchmark_results"] = benchmark_results
                        st.session_state["benchmark_predictions"] = benchmark_predictions
                        update_run_manifest(
                            active_run.get("manifest_path"),
                            {
                                "benchmark_completed_at": datetime.now().isoformat(timespec="seconds"),
                                "benchmark_outputs": {
                                    "results_dir": active_results_dir,
                                    "predictions_csv": os.path.join(active_results_dir, "test_predictions.csv"),
                                    "feature_report": os.path.join(active_results_dir, "feature_results.txt"),
                                    "image_report": os.path.join(active_results_dir, "image_results.txt"),
                                    "hybrid_report": os.path.join(active_results_dir, "hybrid_results.txt"),
                                    "comparison_summary": os.path.join(active_results_dir, "comparison_summary.txt"),
                                    "plots_dir": active_plots_dir,
                                },
                            },
                        )
                        st.success("Benchmark completed successfully.")
                        st.caption(f"Benchmark outputs: {active_results_dir}")

            benchmark_results = st.session_state.get("benchmark_results")
            prediction_frame = st.session_state.get("benchmark_predictions")
            if benchmark_results and isinstance(prediction_frame, pd.DataFrame) and not prediction_frame.empty:
                st.subheader("Benchmark Results")
                summary_frame = summarize_model_results(prediction_frame)
                st.dataframe(summary_frame, use_container_width=True)
                st.markdown("**What the benchmark is saying**")
                for sentence in build_metric_explanations(prediction_frame):
                    st.write(f"- {sentence}")
                st.plotly_chart(
                    plot_model_comparison(prediction_frame, save_plot=True, save_dir=active_plots_dir),
                    use_container_width=True,
                )
                st.plotly_chart(
                    plot_equity_curve(prediction_frame, save_plot=True, save_dir=active_plots_dir),
                    use_container_width=True,
                )
                st.plotly_chart(
                    plot_drawdown(prediction_frame, save_plot=True, save_dir=active_plots_dir),
                    use_container_width=True,
                )
                with st.expander("Confusion Matrices"):
                    matrix_columns = st.columns(2)
                    for index, model_key in enumerate(["feature", "image", "hybrid", "random"]):
                        with matrix_columns[index % 2]:
                            st.plotly_chart(
                                plot_confusion_matrix(
                                    prediction_frame,
                                    model_key=model_key,
                                    save_plot=True,
                                    save_dir=active_plots_dir,
                                ),
                                use_container_width=True,
                            )


if __name__ == "__main__":
    main()
