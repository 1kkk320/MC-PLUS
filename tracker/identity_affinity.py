import math

import numpy as np

from utils.utils import norm_realative_radian


def _clip01(value):
    return max(0.0, min(1.0, float(value)))


def _safe_norm(vector):
    return float(np.linalg.norm(np.asarray(vector, dtype=float)))


def _yaw_distance(yaw_a, yaw_b):
    return abs(float(norm_realative_radian(float(yaw_a) - float(yaw_b))))


def compute_conservative_rotated_geom_affinity(traj, det, cfg):
    cfg_block = cfg.get("CONSERVATIVE_ROT_GEOM", {})
    trk_bbox = traj.bboxes[-1]

    pred_pose = np.asarray(trk_bbox.global_xyz_lwh_yaw_predict, dtype=float)
    det_pose = np.asarray(det.global_xyz_lwh_yaw, dtype=float)

    center_dist = _safe_norm(pred_pose[:2] - det_pose[:2])
    center_affinity = math.exp(
        -center_dist / max(float(cfg_block.get("CENTER_NORM", 5.0)), 1e-6)
    )

    size_ratio = np.abs(
        np.log(
            np.maximum(pred_pose[3:5], 1e-3) / np.maximum(det_pose[3:5], 1e-3)
        )
    )
    size_affinity = math.exp(
        -float(np.mean(size_ratio)) / max(float(cfg_block.get("SIZE_NORM", 0.30)), 1e-6)
    )

    yaw_gap = _yaw_distance(pred_pose[6], det_pose[6])
    symmetric_gap = min(yaw_gap, abs(math.pi - yaw_gap))
    heading_sigma = max(float(cfg_block.get("HEADING_SIGMA", 0.55)), 1e-6)
    heading_affinity = math.exp(
        -(symmetric_gap**2) / (2.0 * heading_sigma * heading_sigma)
    )

    trk_vel = np.asarray(
        getattr(trk_bbox, "global_velocity_fusion", trk_bbox.global_velocity),
        dtype=float,
    )
    det_vel = np.asarray(det.global_velocity, dtype=float)
    trk_speed = _safe_norm(trk_vel)
    det_speed = _safe_norm(det_vel)
    min_speed = float(cfg_block.get("MIN_SPEED_FOR_DIRECTION", 0.5))
    if trk_speed >= min_speed and det_speed >= min_speed:
        trk_dir = math.atan2(trk_vel[1], trk_vel[0] + 1e-6)
        det_dir = math.atan2(det_vel[1], det_vel[0] + 1e-6)
        direction_gap = min(
            _yaw_distance(trk_dir, det_dir),
            abs(math.pi - _yaw_distance(trk_dir, det_dir)),
        )
        direction_sigma = max(float(cfg_block.get("DIRECTION_SIGMA", 0.45)), 1e-6)
        direction_affinity = math.exp(
            -(direction_gap**2) / (2.0 * direction_sigma * direction_sigma)
        )
    else:
        direction_affinity = 0.5

    return _clip01(
        float(cfg_block.get("CENTER_WEIGHT", 0.22)) * center_affinity
        + float(cfg_block.get("SIZE_WEIGHT", 0.18)) * size_affinity
        + float(cfg_block.get("HEADING_WEIGHT", 0.35)) * heading_affinity
        + float(cfg_block.get("DIRECTION_WEIGHT", 0.25)) * direction_affinity
    )


def apply_conservative_rotated_geom_bonus(base_similarity, traj, det, cfg):
    cfg_block = cfg.get("CONSERVATIVE_ROT_GEOM", {})
    if not cfg_block.get("ENABLED", False):
        return float(base_similarity)

    if float(base_similarity) < float(cfg_block.get("MIN_BASE_SIMILARITY", 0.12)):
        return float(base_similarity)

    rotated_geom_affinity = compute_conservative_rotated_geom_affinity(traj, det, cfg)
    neutral = float(cfg_block.get("NEUTRAL_AFFINITY", 0.5))
    raw_bonus = rotated_geom_affinity - neutral
    max_bonus = float(cfg_block.get("MAX_BONUS", 0.03))
    bonus = max(-max_bonus, min(max_bonus, raw_bonus * max_bonus / max(neutral, 1e-6)))
    return _clip01(float(base_similarity) + bonus)
