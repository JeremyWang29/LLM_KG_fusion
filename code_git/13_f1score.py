# -*- coding: utf-8 -*-
"""
计算分号分隔的多标签数据的 Precision、Recall 和 F1 Score。
忽略标签首尾空格和大小写，同一样本中的重复标签只计一次。
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.preprocessing import MultiLabelBinarizer


def preprocess_labels(series):
    """将分号分隔的字符串转换为标签列表，并去重。"""
    return series.fillna("").apply(
        lambda value: list(
            dict.fromkeys(
                label.strip().lower()
                for label in str(value).split(";")
                if label.strip()
            )
        )
    )


def calculate_f1_score(df, true_col, pred_col, average="micro"):
    """
    计算两列多标签数据的 F1 Score。

    返回：
        f1, report, y_true, y_pred, mlb
    """
    missing_columns = [
        col for col in (true_col, pred_col) if col not in df.columns
    ]
    if missing_columns:
        raise ValueError(f"缺少列：{missing_columns}")

    if df.empty:
        raise ValueError("没有可用于评估的样本。")

    all_true_labels = preprocess_labels(df[true_col])
    all_pred_labels = preprocess_labels(df[pred_col])

    # 使用真实标签与预测标签的并集，确保预测中的额外标签计入误报。
    all_labels = sorted(
        {
            label
            for labels in list(all_true_labels) + list(all_pred_labels)
            for label in labels
        }
    )

    if not all_labels:
        raise ValueError("真实标签和预测标签均为空，无法计算指标。")

    mlb = MultiLabelBinarizer(classes=all_labels)
    y_true = mlb.fit_transform(all_true_labels)
    y_pred = mlb.transform(all_pred_labels)

    f1 = f1_score(
        y_true, y_pred, average=average, zero_division=0
    )

    report = classification_report(
        y_true,
        y_pred,
        labels=np.arange(len(mlb.classes_)),
        target_names=mlb.classes_,
        zero_division=0,
        digits=4,
    )

    return f1, report, y_true, y_pred, mlb


def calculate_overall_metrics(y_true, y_pred):
    """在相同的全部样本上计算微平均、宏平均和加权平均指标。"""
    results = []

    for average in ("micro", "macro", "weighted"):
        results.append(
            {
                "average": average,
                "precision": precision_score(
                    y_true, y_pred, average=average, zero_division=0
                ),
                "recall": recall_score(
                    y_true, y_pred, average=average, zero_division=0
                ),
                "f1": f1_score(
                    y_true, y_pred, average=average, zero_division=0
                ),
            }
        )

    return pd.DataFrame(results)


def calculate_detailed_metrics(y_true, y_pred, labels):
    """计算每个标签的 TP、FP、FN、Precision、Recall 和 F1。"""
    tp = np.sum((y_true == 1) & (y_pred == 1), axis=0)
    fp = np.sum((y_true == 0) & (y_pred == 1), axis=0)
    fn = np.sum((y_true == 1) & (y_pred == 0), axis=0)

    # 使用 np.divide 避免分母为零时产生运行警告。
    precision = np.divide(
        tp,
        tp + fp,
        out=np.zeros_like(tp, dtype=float),
        where=(tp + fp) > 0,
    )
    recall = np.divide(
        tp,
        tp + fn,
        out=np.zeros_like(tp, dtype=float),
        where=(tp + fn) > 0,
    )
    f1 = np.divide(
        2 * tp,
        2 * tp + fp + fn,
        out=np.zeros_like(tp, dtype=float),
        where=(2 * tp + fp + fn) > 0,
    )

    return pd.DataFrame(
        {
            "label": labels,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": np.sum(y_true, axis=0),
        }
    ).sort_values(
        ["f1", "support"],
        ascending=[False, False],
        ignore_index=True,
    )


if __name__ == "__main__":
    data_path = Path(
        "D:/research/2025/LLM赋能KG/文献数据/wos/数据清洗/"
        "wos_origin_20260303_kwfromab_v2_clean_update20261021_kw_v2_two_stage_kw_from_ab_人工标引_two_stage.xlsx"
        #"test_关键词标引_from_deepseek_output.xlsx"
    )
    label = "test"
    
    true_col = "kw_from_ab_人工标引_new"
    pred_col = "kw_v2_new"  # 如需评估清洗后的关键词，改为 "kw_v2_new"

    df = pd.read_excel(data_path, sheet_name="Sheet1")
    df = df[df["label"] == label]

    missing_columns = [
        col for col in (true_col, pred_col) if col not in df.columns
    ]
    if missing_columns:
        raise ValueError(f"缺少列：{missing_columns}")

    # 仅保留包含有效人工标签的样本。
    # 预测标签为空的样本仍参与评估，其真实标签会计入漏报。
    valid_mask = preprocess_labels(df[true_col]).map(bool)
    df = df.loc[valid_mask].copy()

    if df.empty:
        raise ValueError("人工标引列中没有有效标签，无法评估。")

    print("数据预览：")
    print(df[[true_col, pred_col]].head(10).to_string(index=False))
    print("\n" + "=" * 60 + "\n")

    f1_micro, report, y_true, y_pred, mlb = calculate_f1_score(
        df,
        true_col,
        pred_col,
        average="micro",
    )

    # 所有整体指标均基于相同的全部有效样本。
    overall_metrics = calculate_overall_metrics(y_true, y_pred)

    print("整体评估指标：")
    print(
        overall_metrics.to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}",
        )
    )

    print("\n" + "=" * 60 + "\n")
    print("详细分类报告：")
    print(report)

    detailed_metrics = calculate_detailed_metrics(
        y_true, y_pred, mlb.classes_
    )

    print("\n" + "=" * 60 + "\n")
    print("每个标签的详细指标：")
    print(
        detailed_metrics.to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}",
        )
    )

    print("\n" + "=" * 60 + "\n")
    print("整体统计：")
    print(f"总样本数：{len(df)}")
    print(f"唯一标签数（真实与预测的并集）：{len(mlb.classes_)}")
    print(f"真实标签总数：{int(y_true.sum())}")
    print(f"预测标签总数：{int(y_pred.sum())}")
    print(f"平均每个真实样本标签数：{y_true.sum() / len(df):.2f}")
    print(f"平均每个预测样本标签数：{y_pred.sum() / len(df):.2f}")
    for average, name in [
    ("micro", "微平均"),
    ("macro", "宏平均"),
    ("weighted", "加权平均"),
    ]:
        recall = recall_score(
            y_true, y_pred, average=average, zero_division=0
        )
        precision = precision_score(
            y_true, y_pred, average=average, zero_division=0
        )
        f1 = f1_score(
            y_true, y_pred, average=average, zero_division=0
        )

        print(f"{name} Recall: {recall:.4f}")
        print(f"{name} Precision: {precision:.4f}")
        print(f"{name} F1 Score: {f1:.4f}")
        print()