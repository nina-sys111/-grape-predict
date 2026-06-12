import os
import warnings

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from config import LAB_MODEL_DIR, LAB_TIME_POINTS, RANDOM_STATE
from services.feature_extractor import build_lab_base_features, enhance_lab_rf_features

# 请修改为你的实际路径
EXCEL_FILE = r"E:\网页制作\Lab数据.xlsx"

warnings.filterwarnings("ignore", category=ConvergenceWarning)


def calc_rp(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float).ravel()
    y_pred = np.asarray(y_pred, dtype=float).ravel()
    if len(y_true) < 2 or np.std(y_true) < 1e-12 or np.std(y_pred) < 1e-12:
        return np.nan
    return float(np.corrcoef(y_true, y_pred)[0, 1])


def metric(name, y_true, y_pred):
    r2 = r2_score(y_true, y_pred)
    rp = calc_rp(y_true, y_pred)
    rmse = mean_squared_error(y_true, y_pred, squared=False)
    mae = mean_absolute_error(y_true, y_pred)
    print(f"{name}: R2={r2:.4f}, Rp={rp:.4f}, RMSE={rmse:.4f}, MAE={mae:.4f}")
    return {"R2": r2, "Rp": rp, "RMSE": rmse, "MAE": mae}


def make_matlab_like_nn(target_name):
    """
    尽量贴近 MATLAB un0417_2.m:
    - TSS: feedforwardnet([3]) + trainlm
    - TA : feedforwardnet([5]) + trainbr
    sklearn 没有 trainlm/trainbr，这里用 lbfgs + tanh + y 标准化近似。
    """
    if target_name.upper() == "TA":
        hidden = (5,)
        alpha = 0.05
        max_iter = 6000
    else:
        hidden = (3,)
        alpha = 0.001
        max_iter = 4000

    base_nn = Pipeline([
        ("x_scaler", StandardScaler()),
        ("nn", MLPRegressor(
            hidden_layer_sizes=hidden,
            activation="tanh",
            solver="lbfgs",
            alpha=alpha,
            max_iter=max_iter,
            random_state=RANDOM_STATE,
        )),
    ])

    return TransformedTargetRegressor(
        regressor=base_nn,
        transformer=StandardScaler(),
    )


def make_model(model_name, target_name):
    name = model_name.upper()

    if name == "LINEAR":
        # 对齐 MATLAB: fitlm(X_train_std, y_train)
        return Pipeline([
            ("x_scaler", StandardScaler()),
            ("linear", LinearRegression()),
        ])

    if name == "SVR":
        # 近似 MATLAB fitrsvm gaussian。为保证稳定性不做 bayesopt，参数可后续网格调优。
        return Pipeline([
            ("x_scaler", StandardScaler()),
            ("svr", SVR(kernel="rbf", C=10.0, epsilon=0.01, gamma="scale")),
        ])

    if name == "RF":
        # 对齐 MATLAB TreeBagger(150, ..., MinLeafSize=5, NumPredictorsToSample=3)
        # bootstrap=True 对应 bagging；criterion='squared_error' 对应回归树平方误差。
        return RandomForestRegressor(
            n_estimators=150,
            min_samples_leaf=5,
            max_features=3,
            bootstrap=True,
            criterion="squared_error",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )

    if name == "NN":
        return make_matlab_like_nn(target_name)

    raise ValueError(f"未知模型：{model_name}")


def clean_dataframe(df):
    required = ["time", "maturity", "L_value", "a_value", "b_value", "TSS", "TA"]
    for col in required:
        if col not in df.columns:
            raise ValueError(f"Excel 缺少必要列：{col}")

    df = df.copy()
    for col in required:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=required).copy()
    df["time"] = df["time"].astype(int)
    df["maturity"] = df["maturity"].astype(int)
    df = df[(df["maturity"] >= 1) & (df["maturity"] <= 7)].copy()
    return df


def build_base_matrix(df):
    rows = []
    for _, row in df.iterrows():
        rows.append(build_lab_base_features(row["maturity"], row["L_value"], row["a_value"], row["b_value"]).ravel())
    return np.asarray(rows, dtype=np.float64)


def train_one_model(x_base, y, model_name, target_name):
    if model_name.upper() == "RF":
        x = enhance_lab_rf_features(x_base)
    else:
        x = x_base

    # 注意：为了与 MATLAB 的 cvpartition(HoldOut=0.2) 接近，这里保留单次 8:2。
    # Python 与 MATLAB 的划分不会逐样本完全一致，因此指标不可能完全相同。
    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.2,
        random_state=RANDOM_STATE,
        shuffle=True,
    )

    model = make_model(model_name, target_name)
    model.fit(x_train, y_train)
    pred = np.asarray(model.predict(x_test)).ravel()
    metrics = metric(f"{model_name}-{target_name}", y_test, pred)
    return model, metrics


def main():
    os.makedirs(LAB_MODEL_DIR, exist_ok=True)
    df_raw = pd.read_excel(EXCEL_FILE, engine="openpyxl")
    df = clean_dataframe(df_raw)

    print("\n========== Lab 数据检查 ==========")
    print(f"有效样本总数：{len(df)}")
    print("time 分布：")
    print(df.groupby("time").size())
    print("maturity 分布：")
    print(df.groupby("maturity").size())
    print("TSS / TA 描述统计：")
    print(df[["TSS", "TA"]].describe())

    summary_rows = []

    for time_point in LAB_TIME_POINTS:
        subset = df[df["time"] == time_point].copy()
        if len(subset) < 10:
            print(f"\nTime={time_point} 样本不足（{len(subset)}），跳过。")
            continue

        print(f"\n========== Time = {time_point} d | 样本数 = {len(subset)} ==========")
        x_base = build_base_matrix(subset)

        for target_name in ["TSS", "TA"]:
            y = subset[target_name].astype(float).values
            print(f"\n--- 目标变量：{target_name} ---")

            for model_name in ["Linear", "SVR", "RF", "NN"]:
                print(f"训练模型：{model_name}")
                try:
                    model, metrics = train_one_model(x_base, y, model_name, target_name)
                    model_path = os.path.join(
                        LAB_MODEL_DIR,
                        f"time{time_point}_{model_name.lower()}_{target_name.lower()}.pkl",
                    )
                    joblib.dump(model, model_path)

                    summary_rows.append({
                        "Time": time_point,
                        "Target": target_name,
                        "Model": model_name,
                        **metrics,
                        "ModelPath": model_path,
                    })
                except Exception as exc:
                    print(f"模型 {model_name}-{target_name} 训练失败：{exc}")

    if summary_rows:
        summary = pd.DataFrame(summary_rows)
        summary_path = os.path.join(LAB_MODEL_DIR, "lab_model_performance_summary.xlsx")
        summary.to_excel(summary_path, index=False)
        print(f"\n性能汇总已保存：{summary_path}")

    # 新版本把 StandardScaler 直接封装进 Pipeline / TransformedTargetRegressor，预测端不再需要 lab_scalers.pkl。
    old_scaler_path = os.path.join(LAB_MODEL_DIR, "lab_scalers.pkl")
    if os.path.exists(old_scaler_path):
        os.remove(old_scaler_path)
        print("已删除旧版 lab_scalers.pkl，避免预测阶段重复标准化。")

    print("\nLab 多模型训练完成，模型已保存到 models/lab。")


if __name__ == "__main__":
    main()
