import cv2
import numpy as np
from scipy import ndimage as ndi
from skimage import color, measure, morphology


def _fill_holes(mask):
    return ndi.binary_fill_holes(mask).astype(bool)


def extract_fruit_boundary_info(image_rgb):
    """复刻 un0429.m 中 extractFruitBoundaryInfo。"""
    image_rgb = np.clip(image_rgb.astype(np.float32), 0, 1)
    hsv = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2HSV)
    v = hsv[:, :, 2]
    s = hsv[:, :, 1]
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)

    gray_u8 = np.clip(gray * 255, 0, 255).astype(np.uint8)
    _, mask_otsu = cv2.threshold(gray_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask_otsu = mask_otsu.astype(bool)
    mask_color = ~((v > 0.95) & (s < 0.05))

    mask = mask_color & mask_otsu
    mask = _fill_holes(mask)
    mask = morphology.remove_small_objects(mask, min_size=500)

    labels = measure.label(mask)
    props = measure.regionprops(labels)
    if not props:
        mask = mask_color
        mask = _fill_holes(mask)
        mask = morphology.remove_small_objects(mask, min_size=500)
        labels = measure.label(mask)
        props = measure.regionprops(labels)

    if not props:
        h, w, _ = image_rgb.shape
        return image_rgb, np.zeros((h, w), dtype=bool), np.array([1.0, 1.0]), 1.0, 1.0, 0.0

    largest = max(props, key=lambda p: p.area)
    mask_final = labels == largest.label
    minr, minc, maxr, maxc = largest.bbox

    roi_img = image_rgb[minr:maxr, minc:maxc]
    roi_mask = mask_final[minr:maxr, minc:maxc]

    cy, cx = largest.centroid
    centroid = np.array([cx - minc, cy - minr], dtype=np.float32)
    a = max(largest.major_axis_length / 2.0, 1e-6)
    b = max(largest.minor_axis_length / 2.0, 1e-6)
    theta = -largest.orientation

    return roi_img, roi_mask, centroid, a, b, theta


def extract_ellipse_color_features(image_rgb, mask, centroid, a, b, theta, n_rings=4):
    """4 个椭圆环带，每环带 9 个通道 mean/std，共 72 维。"""
    h, w, _ = image_rgb.shape
    cx, cy = centroid
    y_grid, x_grid = np.mgrid[0:h, 0:w]

    x_rot = (x_grid - cx) * np.cos(theta) + (y_grid - cy) * np.sin(theta)
    y_rot = -(x_grid - cx) * np.sin(theta) + (y_grid - cy) * np.cos(theta)
    d_norm = np.sqrt((x_rot / a) ** 2 + (y_rot / b) ** 2)

    ratios = [0, 0.35, 0.65, 0.90, 1.0]
    hsv = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2HSV)
    lab = color.rgb2lab(image_rgb)

    r = image_rgb[:, :, 0]
    g = image_rgb[:, :, 1]
    blue = image_rgb[:, :, 2]
    h_channel = hsv[:, :, 0]
    cos_h = np.cos(2 * np.pi * h_channel)
    sin_h = np.sin(2 * np.pi * h_channel)
    s_channel = hsv[:, :, 1]
    a_star = lab[:, :, 1]
    b_star = lab[:, :, 2]

    eps = 1e-6
    idx_green_red = (g - r) / (g + r + eps)
    idx_green_blue = (g - blue) / (g + blue + eps)

    channels = [r, g, cos_h, sin_h, s_channel, a_star, b_star, idx_green_red, idx_green_blue]
    features = []
    ring_masks = []

    for k in range(n_rings):
        ring_mask = (d_norm >= ratios[k]) & (d_norm < ratios[k + 1]) & mask.astype(bool)
        ring_masks.append(ring_mask)
        if ring_mask.sum() < 20:
            for _ in channels:
                features.extend([0.0, 0.0])
            continue
        for ch in channels:
            vals = ch[ring_mask]
            features.append(float(np.mean(vals)))
            features.append(float(np.std(vals)))

    return np.asarray(features, dtype=np.float32), ring_masks


def extract_features_from_image(image_rgb, n_rings=4):
    roi_img, roi_mask, centroid, a, b, theta = extract_fruit_boundary_info(image_rgb)
    features, ring_masks = extract_ellipse_color_features(roi_img, roi_mask, centroid, a, b, theta, n_rings)
    debug = {
        "roi_img": roi_img,
        "roi_mask": roi_mask,
        "ring_masks": ring_masks,
        "centroid": centroid.tolist(),
        "a": float(a),
        "b": float(b),
        "theta": float(theta),
    }
    return features, debug


def calc_c_value(a_value, b_value):
    return float(np.sqrt(float(a_value) ** 2 + float(b_value) ** 2))


def build_lab_base_features(maturity, l_value, a_value, b_value):
    """Lab 基础特征：严格对应 MATLAB base_feats = maturity, L, a, b, c。"""
    maturity = float(maturity)
    l_value = float(l_value)
    a_value = float(a_value)
    b_value = float(b_value)
    c_value = calc_c_value(a_value, b_value)
    return np.array([[maturity, l_value, a_value, b_value, c_value]], dtype=np.float64)


def enhance_lab_rf_features(x_base):
    """RF 增强特征，严格对应 MATLAB 中的 f1~f5。"""
    x_base = np.asarray(x_base, dtype=np.float64)
    m = x_base[:, 0]
    l_val = x_base[:, 1]
    a_val = x_base[:, 2]
    b_val = x_base[:, 3]
    c_val = x_base[:, 4]
    eps = np.finfo(float).eps

    f1 = l_val * a_val
    f2 = l_val * b_val
    f3 = a_val / (b_val + eps)
    f4 = c_val / (m + eps)
    f5 = l_val * c_val
    return np.column_stack([x_base, f1, f2, f3, f4, f5])


def build_lab_features(maturity, l_value, a_value, b_value, model_name="RF"):
    """兼容旧调用：Linear/SVR/NN 输出 5 维；RF 输出 10 维增强特征。"""
    base = build_lab_base_features(maturity, l_value, a_value, b_value)
    if str(model_name).upper() == "RF":
        return enhance_lab_rf_features(base)
    return base
