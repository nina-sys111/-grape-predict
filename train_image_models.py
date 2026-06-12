import os
import joblib
import numpy as np
import pandas as pd
from PIL import Image

from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from config import IMAGE_MODEL_DIR, N_KEEP_FEATURES, N_RINGS, RANDOM_STATE
from services.feature_extractor import extract_features_from_image
from services.image_preprocess import remove_stem_bg_enhanced

# 请修改为你的实际路径
EXCEL_FILE = r"E:\网页制作\数据.xlsx"
IMAGE_DIR = r"E:\网页制作\图像"

IMGS_PER_ORIGINAL = 4
AUG_PER_IMAGE = 5
SUFFIXES = ["", "_flipV", "_flipH", "_rot15_30", "_rot30_45"]
EXTENSIONS = [".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"]
USE_TIME_FEATURE = False


def find_augmented_images(base_name):
    for suffix in SUFFIXES:
        for ext in EXTENSIONS:
            path = os.path.join(IMAGE_DIR, base_name + suffix + ext)
            if os.path.exists(path):
                yield path


def load_image(path):
    img = Image.open(path).convert("RGB")
    return np.asarray(img).astype(np.float32) / 255.0


def build_dataset():
    df = pd.read_excel(EXCEL_FILE)
    required = ["time", "TSS", "TA"]
    for col in required:
        if col not in df.columns:
            raise ValueError(f"Excel 缺少必要列：{col}")
    df = df.dropna(subset=required).reset_index(drop=True)

    x_list, tss_list, ta_list, time_list = [], [], [], []
    img_id = 0
    for row_idx, row in df.iterrows():
        if row_idx % 20 == 0:
            print(f"处理 Excel 行 {row_idx + 1}/{len(df)}")
        for _ in range(IMGS_PER_ORIGINAL):
            img_id += 1
            base_name = str(img_id)
            for img_path in find_augmented_images(base_name):
                try:
                    img = load_image(img_path)
                    processed, _ = remove_stem_bg_enhanced(img)
                    feat, _ = extract_features_from_image(processed, n_rings=N_RINGS)
                    if np.any(np.isnan(feat)) or np.any(np.isinf(feat)):
                        continue
                    x_list.append(feat)
                    tss_list.append(float(row["TSS"]))
                    ta_list.append(float(row["TA"]))
                    time_list.append(float(row["time"]))
                except Exception as exc:
                    print(f"跳过 {img_path}: {exc}")

    x = np.asarray(x_list, dtype=np.float32)
    y_tss = np.asarray(tss_list, dtype=np.float32)
    y_ta = np.asarray(ta_list, dtype=np.float32)
    times = np.asarray(time_list, dtype=np.float32).reshape(-1, 1)
    print(f"有效图像样本：{len(x)}，原始特征维度：{x.shape[1] if len(x) else 0}")
    return x, y_tss, y_ta, times


def metric(name, y_true, y_pred):
    print(
        f"{name}: R2={r2_score(y_true, y_pred):.4f}, "
        f"RMSE={mean_squared_error(y_true, y_pred, squared=False):.4f}, "
        f"MAE={mean_absolute_error(y_true, y_pred):.4f}"
    )


def make_model(model_name):
    name = model_name.upper()
    if name == "PLSR":
        return PLSRegression(n_components=10)
    if name == "SVR":
        return SVR(kernel="rbf", C=1.0, epsilon=0.01, gamma="scale")
    if name == "RF":
        return RandomForestRegressor(n_estimators=200, min_samples_leaf=5, random_state=RANDOM_STATE, n_jobs=-1)
    if name == "NN":
        return MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=800, random_state=RANDOM_STATE)
    if name == "CNN":
        # Flask 工程版轻量替代：使用更深 MLP 占位；如需真正 CNN，可替换为 PyTorch/Keras 模型。
        return MLPRegressor(hidden_layer_sizes=(128, 64, 32), max_iter=1000, random_state=RANDOM_STATE)
    raise ValueError(f"未知模型：{model_name}")


def main():
    os.makedirs(IMAGE_MODEL_DIR, exist_ok=True)
    x, y_tss, y_ta, times = build_dataset()
    if len(x) < 20:
        raise RuntimeError("有效样本过少，请检查 Excel、图片目录和命名规则。")

    selector = SelectKBest(score_func=f_regression, k=min(N_KEEP_FEATURES, x.shape[1]))
    x_selected = selector.fit_transform(x, y_tss)

    if USE_TIME_FEATURE:
        x_selected = np.hstack([x_selected, times])

    x_train, x_test, tss_train, tss_test, ta_train, ta_test = train_test_split(
        x_selected, y_tss, y_ta, test_size=0.2, random_state=RANDOM_STATE
    )

    scaler = StandardScaler()
    x_train_s = scaler.fit_transform(x_train)
    x_test_s = scaler.transform(x_test)

    joblib.dump(selector, os.path.join(IMAGE_MODEL_DIR, "image_feature_selector.pkl"))
    joblib.dump(scaler, os.path.join(IMAGE_MODEL_DIR, "image_scaler.pkl"))

    for model_name in ["PLSR", "SVR", "RF", "NN", "CNN"]:
        print(f"\n训练图像模型：{model_name}")
        for target_name, y_train, y_test in [
            ("TSS", tss_train, tss_test),
            ("TA", ta_train, ta_test),
        ]:
            model = make_model(model_name)
            model.fit(x_train_s, y_train)
            pred = model.predict(x_test_s)
            if pred.ndim > 1:
                pred = pred.ravel()
            metric(f"{model_name}-{target_name}", y_test, pred)
            joblib.dump(model, os.path.join(IMAGE_MODEL_DIR, f"{model_name.lower()}_{target_name.lower()}.pkl"))

    print("\n图像多模型训练完成，模型已保存到 models/image。")


if __name__ == "__main__":
    main()
