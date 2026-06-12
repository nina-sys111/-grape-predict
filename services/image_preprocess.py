import cv2
import numpy as np
from scipy import ndimage as ndi
from skimage import color, measure, morphology
from sklearn.cluster import KMeans


def _fill_holes(mask):
    return ndi.binary_fill_holes(mask).astype(bool)


def _largest_component(mask):
    labels = measure.label(mask)
    props = measure.regionprops(labels)
    if not props:
        return np.zeros_like(mask, dtype=bool)
    largest = max(props, key=lambda p: p.area)
    return labels == largest.label


def _remove_small(mask, min_size):
    return morphology.remove_small_objects(mask.astype(bool), min_size=min_size)


def _centroid(mask):
    props = measure.regionprops(measure.label(mask))
    if not props:
        h, w = mask.shape
        return np.array([w / 2, h / 2], dtype=np.float32)
    cy, cx = props[0].centroid
    return np.array([cx, cy], dtype=np.float32)


def remove_stem_bg_enhanced(
    image_rgb,
    num_clusters=3,
    border_ratio=0.10,
    lab_dist_thresh=12,
    sat_thresh=0.15,
    min_fg_area=500,
    stem_dark_thresh=0.25,
    stem_min_area=30,
):
    """复刻 batchremove.m：去背景、阴影抑制、去果梗，输出白底果粒图。"""
    image_rgb = np.clip(image_rgb.astype(np.float32), 0, 1)
    h, w, _ = image_rgb.shape

    pad = max(1, int(round(min(h, w) * border_ratio)))
    border_mask = np.zeros((h, w), dtype=bool)
    border_mask[:pad, :] = True
    border_mask[-pad:, :] = True
    border_mask[:, :pad] = True
    border_mask[:, -pad:] = True

    border_pixels = image_rgb[border_mask]
    sample_pixels = border_pixels if border_pixels.shape[0] >= 100 else image_rgb.reshape(-1, 3)

    n_clusters = min(num_clusters, len(sample_pixels))
    kmeans = KMeans(n_clusters=n_clusters, max_iter=100, n_init=3, random_state=2025)
    cluster_idx = kmeans.fit_predict(sample_pixels)
    centers = kmeans.cluster_centers_

    border_cluster = cluster_idx[: border_pixels.shape[0]]
    bg_cluster_id = np.bincount(border_cluster).argmax()
    bg_rgb = centers[bg_cluster_id].reshape(1, 1, 3)

    bg_lab = color.rgb2lab(bg_rgb).reshape(3)
    img_lab = color.rgb2lab(image_rgb)
    dist_lab = np.sqrt(np.sum((img_lab - bg_lab.reshape(1, 1, 3)) ** 2, axis=2))

    hsv = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2HSV)
    sat_mask = hsv[:, :, 1] > sat_thresh

    fg_mask = (dist_lab > lab_dist_thresh) & sat_mask
    fg_mask = morphology.binary_opening(fg_mask, morphology.disk(3))
    fg_mask = _remove_small(fg_mask, min_fg_area)
    fg_mask = morphology.binary_closing(fg_mask, morphology.disk(5))
    fg_mask = _fill_holes(fg_mask)

    grape_mask = _largest_component(fg_mask)
    if grape_mask.sum() == 0:
        return np.ones_like(image_rgb), {
            "foreground_mask": fg_mask,
            "grape_mask": grape_mask,
            "stem_mask": np.zeros((h, w), dtype=bool),
        }

    grape_center = _centroid(grape_mask)
    props = measure.regionprops(measure.label(grape_mask))
    minr, minc, maxr, maxc = props[0].bbox
    right_start = int(minc + (maxc - minc) * 0.7)

    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    dark_mask = (gray < stem_dark_thresh) & grape_mask
    right_mask = np.zeros((h, w), dtype=bool)
    right_mask[:, right_start:] = True
    dark_mask = dark_mask & right_mask

    connection_mask = _remove_small(dark_mask, stem_min_area)
    connection_mask = morphology.binary_closing(connection_mask, morphology.disk(2))
    final_stem_mask = np.zeros((h, w), dtype=bool)

    if connection_mask.sum() > 0:
        conn_labels = measure.label(connection_mask)
        conn_props = measure.regionprops(conn_labels)
        if conn_props:
            if len(conn_props) > 1:
                dists = []
                for p in conn_props:
                    cy, cx = p.centroid
                    dists.append(np.linalg.norm(np.array([cx, cy]) - grape_center))
                selected = conn_props[int(np.argmin(dists))]
            else:
                selected = conn_props[0]

            cminr, cminc, cmaxr, cmaxc = selected.bbox
            conn_cy, conn_cx = selected.centroid

            search_start_x = cmaxc
            search_end_x = min(w, int(search_start_x + (cmaxc - cminc) * 3))
            search_start_y = max(0, int(cminr - (cmaxr - cminr)))
            search_end_y = min(h, int(cminr + (cmaxr - cminr) * 2))
            search_mask = np.zeros((h, w), dtype=bool)
            search_mask[search_start_y:search_end_y, search_start_x:search_end_x] = True
            search_fg = fg_mask & search_mask

            stem_candidate = np.zeros((h, w), dtype=bool)
            if search_fg.sum() > 0:
                combined = search_fg | connection_mask
                labels = measure.label(combined)
                for region in measure.regionprops(labels):
                    region_mask = labels == region.label
                    if np.any(region_mask & connection_mask):
                        stem_candidate |= region_mask

            grape_convex = morphology.convex_hull_image(grape_mask)
            convex_minus = grape_convex & (~grape_mask)
            right_of_conn = np.zeros((h, w), dtype=bool)
            right_of_conn[:, int(conn_cx):] = True
            stem_convex = convex_minus & right_of_conn

            grown_stem = connection_mask.copy()
            for _ in range(20):
                dilated = morphology.binary_dilation(grown_stem, morphology.disk(1))
                new_pixels = dilated & fg_mask & (~grown_stem)
                ys, xs = np.where(new_pixels)
                if len(xs) > 0 and xs.mean() > conn_cx:
                    grown_stem |= new_pixels
                else:
                    break

            final_stem_mask = stem_candidate | stem_convex | grown_stem
            final_stem_mask = morphology.binary_opening(final_stem_mask, morphology.disk(1))
            final_stem_mask = _fill_holes(final_stem_mask)
            final_stem_mask = _remove_small(final_stem_mask, stem_min_area)

            stem_props = measure.regionprops(measure.label(final_stem_mask))
            if stem_props:
                stem_cy, stem_cx = stem_props[0].centroid
                if stem_cx < grape_center[0]:
                    final_stem_mask = np.zeros((h, w), dtype=bool)

    fg_clean = fg_mask & (~final_stem_mask)
    fg_clean = _fill_holes(fg_clean)
    fg_clean = _remove_small(fg_clean, min_fg_area)

    result = image_rgb.copy()
    result[~fg_clean] = 1.0

    debug = {
        "foreground_mask": fg_mask,
        "grape_mask": grape_mask,
        "stem_mask": final_stem_mask,
        "clean_mask": fg_clean,
    }
    return result, debug
