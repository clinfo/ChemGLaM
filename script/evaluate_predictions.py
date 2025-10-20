#!/usr/bin/env python3
"""
Evaluate predictions from all cross-validation folds.
This script computes performance metrics for classification and regression tasks.

Usage:
    python evaluate_predictions.py <dataset>

Arguments:
    dataset: davis, bindingdb, pdbbind, or metz

Output:
    - Prints metrics for each fold and overall average
    - Saves results to logs/evaluation/<dataset>_evaluation.csv
"""

import argparse
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    mean_squared_error,
    mean_absolute_error,
    r2_score,
    matthews_corrcoef
)
from scipy.stats import pearsonr, spearmanr


def bedroc_score(y_true, y_pred, decreasing=True, alpha=20.0):
    """BEDROC metric implemented according to Truchon and Bayley.

    The Boltzmann Enhanced Descrimination of the Receiver Operator
    Characteristic (BEDROC) score is a modification of the Receiver Operator
    Characteristic (ROC) score that allows for a factor of *early recognition*.

    References:
        The original paper by Truchon et al. is located at `10.1021/ci600426e
        <http://dx.doi.org/10.1021/ci600426e>`_.

    Args:
        y_true (array_like):
            Binary class labels. 1 for positive class, 0 otherwise.
        y_pred (array_like):
            Prediction values.
        decreasing (bool):
            True if high values of ``y_pred`` correlates to positive class.
        alpha (float):
            Early recognition parameter.

    Returns:
        float:
            Value in interval [0, 1] indicating degree to which the predictive
            technique employed detects (early) the positive class.
     """

    assert len(y_true) == len(y_pred), \
        'The number of scores must be equal to the number of labels'

    big_n = len(y_true)
    n = sum(y_true == 1)

    if decreasing:
        order = np.argsort(-y_pred)
    else:
        order = np.argsort(y_pred)

    m_rank = (y_true[order] == 1).nonzero()[0]

    s = np.sum(np.exp(-alpha * m_rank / big_n))

    r_a = n / big_n

    rand_sum = r_a * (1 - np.exp(-alpha))/(np.exp(alpha/big_n) - 1)

    fac = r_a * np.sinh(alpha / 2) / (np.cosh(alpha / 2) -
                                      np.cosh(alpha/2 - alpha * r_a))

    cte = 1 / (1 - np.exp(alpha * (1 - r_a)))

    return s * fac / rand_sum + cte


def find_optimal_threshold(y_true, y_pred_proba, metric='f1'):
    """
    Find optimal threshold that maximizes the specified metric.

    Args:
        y_true: True labels
        y_pred_proba: Predicted probabilities
        metric: Metric to optimize ('f1', 'accuracy', etc.)

    Returns:
        Optimal threshold value
    """
    thresholds = np.linspace(0, 1, 101)
    best_score = -1
    best_threshold = 0.5

    for threshold in thresholds:
        y_pred = (y_pred_proba >= threshold).astype(int)
        if metric == 'f1':
            score = f1_score(y_true, y_pred, zero_division=0)
        elif metric == 'accuracy':
            score = accuracy_score(y_true, y_pred)
        else:
            raise ValueError(f"Unsupported metric: {metric}")

        if score > best_score:
            best_score = score
            best_threshold = threshold

    return best_threshold


def evaluate_classification(df, threshold=0.5):
    """
    Evaluate binary classification predictions.

    Args:
        df: DataFrame with 'pred' and 'label' columns
        threshold: Classification threshold (default: 0.5)

    Returns:
        Dictionary of metrics
    """
    y_true = df['label'].values
    y_pred_proba = df['pred'].values
    y_pred = (y_pred_proba >= threshold).astype(int)

    metrics = {
        'AUROC': roc_auc_score(y_true, y_pred_proba),
        'AUPRC': average_precision_score(y_true, y_pred_proba),
        'Accuracy': accuracy_score(y_true, y_pred),
        'F1': f1_score(y_true, y_pred, zero_division=0),
        'MCC': matthews_corrcoef(y_true, y_pred),
        'BEDROC': bedroc_score(y_true, y_pred_proba, decreasing=True, alpha=20.0),
        'Threshold': threshold,
    }

    return metrics


def evaluate_regression(df):
    """
    Evaluate regression predictions.

    Args:
        df: DataFrame with 'pred' and target value column

    Returns:
        Dictionary of metrics
    """
    # Find the target column (should be the column that's not 'pred')
    target_col = [col for col in df.columns if col != 'pred'][0]

    y_true = df[target_col].values
    y_pred = df['pred'].values

    # Remove any NaN values
    mask = ~(np.isnan(y_true) | np.isnan(y_pred))
    y_true = y_true[mask]
    y_pred = y_pred[mask]

    if len(y_true) == 0:
        return {
            'RMSE': np.nan,
            'MAE': np.nan,
            'Pearson': np.nan,
            'Spearman': np.nan,
        }

    # Pearson correlation
    pearson_r, _ = pearsonr(y_true, y_pred)

    # Spearman correlation
    spearman_r, _ = spearmanr(y_true, y_pred)

    metrics = {
        'RMSE': np.sqrt(mean_squared_error(y_true, y_pred)),
        'MAE': mean_absolute_error(y_true, y_pred),
        'Pearson': pearson_r,
        'Spearman': spearman_r,
    }

    return metrics


def evaluate_fold(dataset, cv_fold, split, task_type, threshold=0.5):
    """
    Evaluate predictions for a single fold and split.

    Args:
        dataset: Dataset name
        cv_fold: Cross-validation fold (e.g., 'cv0')
        split: Data split ('valid' or 'test')
        task_type: 'classification' or 'regression'
        threshold: Classification threshold (only used for classification)

    Returns:
        Dictionary of metrics or None if file doesn't exist
    """
    if task_type == 'classification':
        pred_file = Path(f'logs/{dataset}_{cv_fold}_{split}_predict/prediction.csv')
    else:  # regression
        pred_file = Path(f'logs/{dataset}_{cv_fold}_{split}/prediction.csv')

    if not pred_file.exists():
        return None

    df = pd.read_csv(pred_file)

    if task_type == 'classification':
        metrics = evaluate_classification(df, threshold=threshold)
    else:
        metrics = evaluate_regression(df)

    return metrics


def load_predictions(dataset, cv_fold, split, task_type):
    """
    Load predictions for a single fold and split.

    Args:
        dataset: Dataset name
        cv_fold: Cross-validation fold (e.g., 'cv0')
        split: Data split ('valid' or 'test')
        task_type: 'classification' or 'regression'

    Returns:
        DataFrame with predictions or None if file doesn't exist
    """
    if task_type == 'classification':
        pred_file = Path(f'logs/{dataset}_{cv_fold}_{split}_predict/prediction.csv')
    else:  # regression
        pred_file = Path(f'logs/{dataset}_{cv_fold}_{split}/prediction.csv')

    if not pred_file.exists():
        return None

    return pd.read_csv(pred_file)


def main():
    parser = argparse.ArgumentParser(
        description='Evaluate predictions from all cross-validation folds'
    )
    parser.add_argument(
        'dataset',
        choices=['davis', 'bindingdb', 'pdbbind', 'metz'],
        help='Dataset to evaluate'
    )
    args = parser.parse_args()

    # Determine task type and splits
    if args.dataset in ['davis', 'bindingdb']:
        task_type = 'classification'
        splits = ['valid', 'test']
        print(f"Dataset: {args.dataset} (classification)")
        print(f"Evaluating both validation and test sets")
        print(f"Threshold selection: F1-optimal threshold from validation set")
    else:
        task_type = 'regression'
        splits = ['test']
        print(f"Dataset: {args.dataset} (regression)")
        print(f"Evaluating test set only")

    print("=" * 80)

    # Evaluate all folds
    folds = ['cv0', 'cv1', 'cv2', 'cv3', 'cv4']
    all_results = []
    optimal_thresholds = {}

    # For classification tasks, first find optimal thresholds from validation set
    if task_type == 'classification' and 'valid' in splits:
        print(f"\n{'=' * 80}")
        print(f"Finding optimal thresholds from VALIDATION set")
        print('=' * 80)

        for fold in folds:
            df_valid = load_predictions(args.dataset, fold, 'valid', task_type)

            if df_valid is None:
                print(f"\n{fold}: Validation file not found, using default threshold 0.5")
                optimal_thresholds[fold] = 0.5
                continue

            y_true = df_valid['label'].values
            y_pred_proba = df_valid['pred'].values

            optimal_threshold = find_optimal_threshold(y_true, y_pred_proba, metric='f1')
            optimal_thresholds[fold] = optimal_threshold

            print(f"{fold}: Optimal threshold = {optimal_threshold:.3f}")

    # Now evaluate each split
    for split in splits:
        print(f"\n{'=' * 80}")
        print(f"Evaluating {split.upper()} set")
        print('=' * 80)

        fold_metrics = []

        for fold in folds:
            # Use optimal threshold for classification
            if task_type == 'classification':
                threshold = optimal_thresholds.get(fold, 0.5)
            else:
                threshold = 0.5

            metrics = evaluate_fold(args.dataset, fold, split, task_type, threshold=threshold)

            if metrics is None:
                print(f"\n{fold}: Prediction file not found, skipping...")
                continue

            fold_metrics.append(metrics)

            # Print metrics for this fold
            print(f"\n{fold}:")
            for key, value in metrics.items():
                if isinstance(value, float):
                    print(f"  {key}: {value:.4f}")
                else:
                    print(f"  {key}: {value}")

            # Add to results
            result = {
                'dataset': args.dataset,
                'split': split,
                'fold': fold,
                **metrics
            }
            all_results.append(result)

        # Compute average metrics across folds
        if fold_metrics:
            print(f"\n{'=' * 80}")
            print(f"Average metrics across all folds ({split.upper()}):")
            print('=' * 80)

            avg_metrics = {}
            for key in fold_metrics[0].keys():
                values = [m[key] for m in fold_metrics]
                avg_metrics[key] = np.mean(values)
                std_metrics = np.std(values)

                if isinstance(avg_metrics[key], float):
                    print(f"  {key}: {avg_metrics[key]:.4f} ± {std_metrics:.4f}")
                else:
                    print(f"  {key}: {avg_metrics[key]:.2f} ± {std_metrics:.2f}")

            # Add average to results
            avg_result = {
                'dataset': args.dataset,
                'split': split,
                'fold': 'average',
                **avg_metrics
            }
            all_results.append(avg_result)

    # Save results to CSV
    output_dir = Path('logs/evaluation')
    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_dir / f'{args.dataset}_evaluation.csv'

    df_results = pd.DataFrame(all_results)
    df_results.to_csv(output_file, index=False)

    print(f"\n{'=' * 80}")
    print(f"Results saved to: {output_file}")
    print('=' * 80)


if __name__ == '__main__':
    main()
