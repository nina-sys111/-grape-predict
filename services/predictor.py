import os
import joblib
import numpy as np
from PIL import Image

from config import (
    DEFAULT_IMAGE_MODEL,
    DEFAULT_LAB_MODEL,
    IMAGE_MODEL_DIR,
    IMAGE_MODELS,
    LAB_MODEL_DIR,
    LAB_MODELS,
    LAB_TIME_POINTS,
    MATURITY_LEVELS,
    N_RINGS,
    TARGETS,
)
from services.feature_extractor import build_lab_features, calc_c_value, extract_features_from_image
from services.image_preprocess import remove_stem_bg_enhanced


class UnifiedPredictor:
    """统一预测器：图像多模型 + Lab 多模型。"""

    def __init__(self):
        self.image_models = {}
        self.lab_models = {}
        self.image_scaler = self._load_optional(os.path.join(IMAGE_MODEL_DIR, "image_scaler.pkl"))
        self.image_selector = self._load_optional(os.path.join(IMAGE_MODEL_DIR, "image_feature_selector.pkl"))
        self._load_image_models()
        self._load_lab_models()

    def _load_optional(self, path, default=None):
        if os.path.exists(path):
            return joblib.load(path)
        return default

    def _load_image_models(self):
        for model in IMAGE_MODELS:
            key = model.upper()
            self.image_models[key] = {}
            for target in TARGETS:
                path = os.path.join(IMAGE_MODEL_DIR, f"{model.lower()}_{target.lower()}.pkl")
                if os.path.exists(path):
                    self.image_models[key][target.upper()] = joblib.load(path)

    def _load_lab_models(self):
        for time_point in LAB_TIME_POINTS:
            self.lab_models[time_point] = {}
            for model in LAB_MODELS:
                model_key = model.upper()
                self.lab_models[time_point][model_key] = {}
                for target in TARGETS:
                    path = os.path.join(
                        LAB_MODEL_DIR,
                        f"time{time_point}_{model.lower()}_{target.lower()}.pkl",
                    )
                    if os.path.exists(path):
                        self.lab_models[time_point][model_key][target.upper()] = joblib.load(path)

    def available_models(self):
        return {
            "image_models": IMAGE_MODELS,
            "lab_models": LAB_MODELS,
            "lab_time_points": LAB_TIME_POINTS,
            "maturity_levels": MATURITY_LEVELS,
            "targets": TARGETS,
            "default_image_model": DEFAULT_IMAGE_MODEL,
            "default_lab_model": DEFAULT_LAB_MODEL,
        }

    def model_status(self):
        image_status = {
            model: {target: target in self.image_models.get(model.upper(), {}) for target in TARGETS}
            for model in IMAGE_MODELS
        }
        lab_status = {}
        for t in LAB_TIME_POINTS:
            lab_status[t] = {
                model: {target: target in self.lab_models.get(t, {}).get(model.upper(), {}) for target in TARGETS}
                for model in LAB_MODELS
            }
        return {
            "image": image_status,
            "lab": lab_status,
            "image_scaler": self.image_scaler is not None,
            "image_selector": self.image_selector is not None,
        }

    def _load_image(self, image_path):
        img = Image.open(image_path).convert("RGB")
        return np.asarray(img).astype(np.float32) / 255.0

    def _prepare_image_features(self, image_path, use_time=False, time_value=None):
        image = self._load_image(image_path)
        processed, preprocess_debug = remove_stem_bg_enhanced(image)
        features, feature_debug = extract_features_from_image(processed, n_rings=N_RINGS)
        x = features.reshape(1, -1)

        if self.image_selector is not None:
            x = self.image_selector.transform(x)

        if use_time:
            if time_value is None or str(time_value).strip() == "":
                raise ValueError("开启时间特征后必须输入 time。")
            x = np.hstack([x, np.array([[float(time_value)]], dtype=np.float32)])

        if self.image_scaler is not None:
            x = self.image_scaler.transform(x)

        return x, {
            "raw_feature_dim": int(features.shape[0]),
            "final_feature_dim": int(x.shape[1]),
            "preprocess_debug": preprocess_debug,
            "feature_debug": feature_debug,
        }

    def _resolve_image_model_name(self, model_name):
        if not model_name or model_name.lower() == "auto":
            return DEFAULT_IMAGE_MODEL.upper()
        return model_name.upper()

    def _resolve_lab_model_name(self, model_name):
        if not model_name or model_name.lower() == "auto":
            return DEFAULT_LAB_MODEL.upper()
        return model_name.upper()

    def predict_image(self, image_path, model_name="RF", compare_all=False, use_time=False, time_value=None):
        x, meta = self._prepare_image_features(image_path, use_time=use_time, time_value=time_value)

        if compare_all:
            models_to_run = [m.upper() for m in IMAGE_MODELS]
        else:
            models_to_run = [self._resolve_image_model_name(model_name)]

        predictions = []
        for model_key in models_to_run:
            model_pack = self.image_models.get(model_key, {})
            if not model_pack:
                predictions.append({"model": model_key, "available": False, "message": "模型文件未训练或未放入 models/image"})
                continue

            row = {"model": model_key, "available": True}
            for target in TARGETS:
                mdl = model_pack.get(target.upper())
                if mdl is None:
                    row[target.lower()] = None
                else:
                    row[target.lower()] = round(float(mdl.predict(x)[0]), 4)
            predictions.append(row)

        primary = next((p for p in predictions if p.get("available")), predictions[0] if predictions else None)
        return {
            "mode": "image",
            "selected_model": self._resolve_image_model_name(model_name),
            "compare_all": bool(compare_all),
            "use_time": bool(use_time),
            "time": time_value,
            "primary": primary,
            "predictions": predictions,
            "meta": {
                "raw_feature_dim": meta["raw_feature_dim"],
                "final_feature_dim": meta["final_feature_dim"],
            },
        }

    def predict_lab(self, data):
        model_key = self._resolve_lab_model_name(data.get("model", "RF"))
        compare_all = bool(data.get("compare_all", False))
        time_point = int(data.get("time"))
        maturity = int(data.get("maturity"))
        l_value = float(data.get("L_value"))
        a_value = float(data.get("a_value"))
        b_value = float(data.get("b_value"))
        c_value = calc_c_value(a_value, b_value)

        if time_point not in LAB_TIME_POINTS:
            raise ValueError("Lab 模式 time 只能选择 0、2、4、6。")
        if maturity not in MATURITY_LEVELS:
            raise ValueError("成熟度等级必须为 1-7。")

        models_to_run = [m.upper() for m in LAB_MODELS] if compare_all else [model_key]
        predictions = []

        for mk in models_to_run:
            # 新版训练脚本已把 StandardScaler / y 标准化封装进模型本身。
            # 因此预测端只负责构造与训练阶段一致的原始特征：
            # Linear/SVR/NN = 5 维基础特征；RF = 10 维 MATLAB 增强特征。
            x_model = build_lab_features(maturity, l_value, a_value, b_value, model_name=mk)

            model_pack = self.lab_models.get(time_point, {}).get(mk, {})
            if not model_pack:
                predictions.append({"model": mk, "available": False, "message": "模型文件未训练或未放入 models/lab"})
                continue

            row = {"model": mk, "available": True}
            for target in TARGETS:
                mdl = model_pack.get(target.upper())
                if mdl is None:
                    row[target.lower()] = None
                else:
                    row[target.lower()] = round(float(np.asarray(mdl.predict(x_model)).ravel()[0]), 4)
            predictions.append(row)

        primary = next((p for p in predictions if p.get("available")), predictions[0] if predictions else None)
        return {
            "mode": "lab",
            "selected_model": model_key,
            "compare_all": compare_all,
            "time": time_point,
            "maturity": maturity,
            "L_value": l_value,
            "a_value": a_value,
            "b_value": b_value,
            "c_value": round(c_value, 4),
            "primary": primary,
            "predictions": predictions,
        }
