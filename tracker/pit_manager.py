import math

import lap
import numpy as np


def _clip01(value):
    return max(0.0, min(1.0, float(value)))


def _safe_norm(vec):
    return float(np.linalg.norm(np.asarray(vec, dtype=float)))


class PITManager:
    def __init__(self, cfg):
        self.cfg = cfg
        self.pending_detections = {}

    def _cfg(self):
        return self.cfg.get("PIT", {})

    def enabled(self):
        return self._cfg().get("ENABLED", False)

    def _track_stability(self, traj):
        cfg = self._cfg()
        hits = min(float(traj.track_length) / max(float(cfg.get("HITS_NORM", 8.0)), 1e-6), 1.0)
        age = min(
            float(traj.last_updated_frame - traj.first_updated_frame + 1)
            / max(float(cfg.get("AGE_NORM", 12.0)), 1e-6),
            1.0,
        )
        tsu_penalty = min(
            float(traj.unmatch_length) / max(float(cfg.get("TSU_NORM", 3.0)), 1e-6),
            1.0,
        )
        confirmed = 1.0 if traj.status_flag == 1 else 0.5
        return _clip01(
            float(cfg.get("HITS_WEIGHT", 0.35)) * hits
            + float(cfg.get("AGE_WEIGHT", 0.20)) * age
            + float(cfg.get("CONFIRM_WEIGHT", 0.25)) * confirmed
            + float(cfg.get("TSU_WEIGHT", 0.20)) * (1.0 - tsu_penalty)
        )

    def _track_uncertainty(self, traj):
        cfg = self._cfg()
        try:
            covariance = np.asarray(traj.kalman_filter_pose.P, dtype=float)
            pos_var = max(float(covariance[0, 0]), 0.0) + max(float(covariance[1, 1]), 0.0)
            uncertainty = math.sqrt(pos_var) / max(float(cfg.get("UNCERTAINTY_NORM", 6.0)), 1e-6)
            return _clip01(uncertainty)
        except Exception:
            return 1.0

    def _motion_reliability(self, traj, det):
        cfg = self._cfg()
        det_score = _clip01(det.det_score)
        uncertainty = self._track_uncertainty(traj)
        tsu_penalty = min(
            float(traj.unmatch_length) / max(float(cfg.get("MOTION_TSU_NORM", 3.0)), 1e-6),
            1.0,
        )
        return _clip01(
            float(cfg.get("MOTION_DET_WEIGHT", 0.55)) * det_score
            + float(cfg.get("MOTION_UNCERTAINTY_WEIGHT", 0.30)) * (1.0 - uncertainty)
            + float(cfg.get("MOTION_TSU_WEIGHT", 0.15)) * (1.0 - tsu_penalty)
        )

    def _motion_consistency_score(self, traj, det):
        cfg = self._cfg()
        trk_bbox = traj.bboxes[-1]
        pred_xy = np.asarray(trk_bbox.global_xyz_lwh_yaw_predict[:2], dtype=float)
        det_xy = np.asarray(det.global_xyz[:2], dtype=float)

        trk_vel = np.asarray(
            getattr(trk_bbox, "global_velocity_fusion", trk_bbox.global_velocity),
            dtype=float,
        )
        expected_xy = pred_xy + trk_vel[:2] / max(float(traj.frame_rate), 1e-6)
        residual = _safe_norm(det_xy - expected_xy)
        position_motion_score = math.exp(
            -residual / max(float(cfg.get("MOTION_CENTER_NORM", 2.5)), 1e-6)
        )

        det_vel = np.asarray(det.global_velocity, dtype=float)
        trk_speed = _safe_norm(trk_vel[:2])
        det_speed = _safe_norm(det_vel[:2])
        min_speed = float(cfg.get("MOTION_MIN_SPEED", 0.6))
        if trk_speed >= min_speed and det_speed >= min_speed:
            trk_dir = math.atan2(trk_vel[1], trk_vel[0] + 1e-6)
            det_dir = math.atan2(det_vel[1], det_vel[0] + 1e-6)
            direction_gap = abs(trk_dir - det_dir)
            while direction_gap > math.pi:
                direction_gap -= 2.0 * math.pi
            direction_gap = abs(direction_gap)
            direction_score = math.exp(
                -(direction_gap**2)
                / (2.0 * max(float(cfg.get("MOTION_DIRECTION_SIGMA", 0.50)), 1e-6) ** 2)
            )
        else:
            direction_score = 0.5

        return _clip01(
            float(cfg.get("MOTION_POSITION_WEIGHT", 0.65)) * position_motion_score
            + float(cfg.get("MOTION_DIRECTION_WEIGHT", 0.35)) * direction_score
        )

    def _pair_score(self, traj, det):
        cfg = self._cfg()
        trk_bbox = traj.bboxes[-1]
        pred_xy = np.asarray(trk_bbox.global_xyz_lwh_yaw_predict[:2], dtype=float)
        det_xy = np.asarray(det.global_xyz[:2], dtype=float)
        center_score = math.exp(
            -_safe_norm(pred_xy - det_xy) / max(float(cfg.get("CENTER_NORM", 3.0)), 1e-6)
        )

        trk_lwh = np.asarray(trk_bbox.lwh_fusion[:2], dtype=float)
        det_lwh = np.asarray(det.lwh[:2], dtype=float)
        size_ratio = np.abs(np.log(np.maximum(trk_lwh, 1e-3) / np.maximum(det_lwh, 1e-3)))
        size_score = math.exp(
            -float(np.mean(size_ratio)) / max(float(cfg.get("SIZE_NORM", 0.30)), 1e-6)
        )

        det_score = _clip01(det.det_score)
        stability = self._track_stability(traj)
        static_score = _clip01(
            float(cfg.get("CENTER_WEIGHT", 0.45)) * center_score
            + float(cfg.get("SIZE_WEIGHT", 0.15)) * size_score
            + float(cfg.get("DET_WEIGHT", 0.15)) * det_score
            + float(cfg.get("STABILITY_WEIGHT", 0.25)) * stability
        )
        motion_score = self._motion_consistency_score(traj, det)
        motion_reliability = self._motion_reliability(traj, det)
        motion_weight = float(cfg.get("MOTION_BASE_WEIGHT", 0.20)) * motion_reliability
        motion_weight = max(
            float(cfg.get("MOTION_MIN_WEIGHT", 0.05)),
            min(float(cfg.get("MOTION_MAX_WEIGHT", 0.30)), motion_weight),
        )
        return _clip01((1.0 - motion_weight) * static_score + motion_weight * motion_score)

    def _is_track_keep_candidate(self, traj):
        cfg = self._cfg()
        if traj.status_flag != 1:
            return False
        if traj.unmatch_length > int(cfg.get("KEEP_MAX_TSU", 2)):
            return False
        return self._track_stability(traj) >= float(cfg.get("KEEP_MIN_STABILITY", 0.55))

    def build_takeovers(self, tracker_obj, unmatched_track_ids, unmatched_dets, frame_id):
        cfg = self._cfg()
        if not self.enabled() or len(unmatched_track_ids) == 0 or len(unmatched_dets) == 0:
            return [], set()

        candidate_tracks = [
            tracker_obj.all_trajs[track_id]
            for track_id in unmatched_track_ids
            if track_id in tracker_obj.all_trajs and self._is_track_keep_candidate(tracker_obj.all_trajs[track_id])
        ]
        if len(candidate_tracks) == 0:
            return [], set()

        cost_matrix = np.full((len(candidate_tracks), len(unmatched_dets)), np.inf, dtype=float)
        score_matrix = np.zeros((len(candidate_tracks), len(unmatched_dets)), dtype=float)
        max_center = float(cfg.get("MAX_CENTER_DIST", 3.5))

        for t, traj in enumerate(candidate_tracks):
            pred_xy = np.asarray(traj.bboxes[-1].global_xyz_lwh_yaw_predict[:2], dtype=float)
            for d, det in enumerate(unmatched_dets):
                if det.category != traj.bboxes[-1].category:
                    continue
                det_xy = np.asarray(det.global_xyz[:2], dtype=float)
                if _safe_norm(pred_xy - det_xy) > max_center:
                    continue
                score = self._pair_score(traj, det)
                score_matrix[t, d] = score
                cost_matrix[t, d] = 1.0 - score

        if not np.isfinite(cost_matrix).any():
            return [], set()

        _, track_to_det, _ = lap.lapjv(
            cost_matrix,
            extend_cost=True,
            cost_limit=1.0 - float(cfg.get("PAIR_MIN_SCORE", 0.60)),
        )

        takeovers = []
        used_det_indices = set()
        for t, det_idx in enumerate(track_to_det):
            if det_idx < 0:
                continue
            traj = candidate_tracks[t]
            key = (traj.track_id, int(det_idx))
            state = self.pending_detections.get(key, {"evidence": 0.0, "count": 0})
            state["evidence"] = float(state["evidence"]) * float(cfg.get("EVIDENCE_DECAY", 0.70)) + float(
                score_matrix[t, det_idx]
            )
            state["count"] = int(state["count"]) + 1
            state["last_frame"] = int(frame_id)
            self.pending_detections[key] = state

            if (
                state["count"] >= int(cfg.get("MIN_EVIDENCE_FRAMES", 2))
                and state["evidence"] >= float(cfg.get("TAKEOVER_EVIDENCE", 1.30))
            ):
                takeovers.append(
                    {
                        "track_id": traj.track_id,
                        "det_index": int(det_idx),
                        "score": float(score_matrix[t, det_idx]),
                    }
                )
                used_det_indices.add(int(det_idx))
                self.pending_detections.pop(key, None)

        self._cleanup_stale(frame_id)
        return takeovers, used_det_indices

    def should_delay_birth(self, det, frame_id):
        cfg = self._cfg()
        if not self.enabled():
            return False
        det_score = _clip01(det.det_score)
        if det_score >= float(cfg.get("DIRECT_BIRTH_MIN_SCORE", 0.28)):
            return False
        key = (det.category, round(float(det.global_xyz[0]), 1), round(float(det.global_xyz[1]), 1))
        state = self.pending_detections.get(key, {"evidence": 0.0, "count": 0})
        state["evidence"] = float(state["evidence"]) * float(cfg.get("BIRTH_DECAY", 0.60)) + det_score
        state["count"] = int(state["count"]) + 1
        state["last_frame"] = int(frame_id)
        self.pending_detections[key] = state
        self._cleanup_stale(frame_id)
        return state["count"] < int(cfg.get("BIRTH_MIN_FRAMES", 2))

    def _cleanup_stale(self, frame_id):
        keep_gap = int(self._cfg().get("STATE_MAX_GAP", 3))
        stale_keys = [
            key
            for key, state in self.pending_detections.items()
            if int(frame_id) - int(state.get("last_frame", -999)) > keep_gap
        ]
        for key in stale_keys:
            self.pending_detections.pop(key, None)
