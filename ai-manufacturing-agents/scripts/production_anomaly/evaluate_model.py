"""
模型评估脚本：在 test 段上加载已训练模型，对比 is_anomaly_injected 计算查准/查全等。
运行：python scripts/production_anomaly/evaluate_model.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
from sqlalchemy import text
from sklearn.metrics import classification_report, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from common.config import MODELS_DIR, PRODUCTION_MODEL_NAME  # noqa: E402
from common.db import get_engine, init_tables  # noqa: E402
from common.production_anomaly.features import load_stats  # noqa: E402
from common.config import PRODUCTION_STATS_FILE  # noqa: E402


def _anomaly_col(df: pd.DataFrame) -> str:
    for c in df.columns:
        if c == "Anomaly" or c.endswith("Anomaly"):
            return c
    raise ValueError("预测结果中未找到 Anomaly 列: " + ",".join(df.columns))


def main() -> None:
    if not PRODUCTION_STATS_FILE.exists():
        raise SystemExit("请先运行 feature_engineering.py")
    meta = load_stats(PRODUCTION_STATS_FILE)
    feat_cols = meta["feature_columns"]
    engine = get_engine()
    init_tables(engine)
    q = text("SELECT split_tag, feature_json, is_anomaly_injected FROM production_features ORDER BY ts ASC")
    with engine.connect() as c:
        rawf = pd.read_sql(q, c)
    test_rows = []
    for _, r in rawf.iterrows():
        if r["split_tag"] != "test":
            continue
        d = json.loads(r["feature_json"])
        d["is_anomaly_injected"] = int(r["is_anomaly_injected"])
        test_rows.append(d)
    test_df = pd.DataFrame(test_rows)
    if test_df.empty:
        raise SystemExit("无测试集样本")
    X = test_df[feat_cols]

    try:
        from pycaret.anomaly import load_model, predict_model
    except ImportError as e:
        raise SystemExit("未安装 pycaret") from e

    base = (MODELS_DIR / PRODUCTION_MODEL_NAME).resolve()
    pkl = base.with_suffix(".pkl") if base.suffix != ".pkl" else base
    if not pkl.exists():
        raise SystemExit(f"未找到模型文件: {pkl}")
    model = load_model(str(pkl.parent / pkl.stem))

    pred = predict_model(model, data=X)
    acol = _anomaly_col(pred)
    y_true = test_df["is_anomaly_injected"].values
    # PyCaret: Anomaly 常为 0/1 或 True/False
    s = pred[acol]
    if s.dtype == object:
        y_pred = s.astype(str).str.lower().isin(["1", "true", "yes"]).astype(int)
    else:
        y_pred = (s > 0).astype(int) if s.max() <= 1 else (s > 0).astype(int)

    pos_true = int(y_true.sum())
    neg_true = int(len(y_true) - pos_true)
    pos_pred = int(y_pred.sum())
    print(
        f"测试集样本: 正例(注入异常)={pos_true}, 负例={neg_true}；模型判异数={pos_pred}"
    )
    if pos_true == 0:
        print(
            "说明: 当前测试时间段内没有「注入异常」样本（与随机造数或滑动窗口丢行有关），"
            "类别 1 的 precision/recall 会出现 support=0 或全 0，无参考价值。"
            "请重新运行 generate_data.py（已按 train/val/test 分段注入）后，再执行特征工程与训练。"
        )

    print("=== 测试集分类报告（注入标签 vs 孤立森林） ===")
    print(
        classification_report(
            y_true, y_pred, digits=4, labels=[0, 1], zero_division=0
        )
    )

    # 若有连续异常分数列则尝试 AUC
    score_cols = [c for c in pred.columns if "Score" in c or "Anomaly" in c]
    for sc in score_cols:
        try:
            vals = pd.to_numeric(pred[sc], errors="coerce").fillna(0).values
            if len(set(y_true)) > 1 and len(vals) == len(y_true):
                auc = roc_auc_score(y_true, vals)
                print(f"列 {sc} 作为分数的 ROC-AUC: {auc:.4f}")
        except Exception:
            pass


if __name__ == "__main__":
    main()
