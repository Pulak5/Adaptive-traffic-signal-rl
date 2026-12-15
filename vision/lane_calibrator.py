"""Homography-based lane ROI calibration for overhead intersection videos."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

try:
    import cv2
except ImportError as exc:  # pragma: no cover - guarded optional dependency
    cv2 = None  # type: ignore[assignment]
    _CV2_IMPORT_ERROR = exc
else:
    _CV2_IMPORT_ERROR = None


def _require_cv2() -> Any:
    """Return the cv2 module or raise a helpful installation error."""
    if cv2 is None:
        raise ImportError(
            "opencv-python is required for vision calibration and inference. "
            "Install it with: pip install 'opencv-python>=4.8.0'"
        ) from _CV2_IMPORT_ERROR
    return cv2


LANE_ORDER: tuple[str, ...] = (
    "N_left",
    "N_through",
    "E_left",
    "E_through",
    "S_left",
    "S_through",
    "W_left",
    "W_through",
)

# Default normalized [0..1] 4-point polygons:
# [stop_bar_left, stop_bar_right, upstream_right, upstream_left]
DEFAULT_NORMALIZED_POLYGONS: dict[str, list[list[float]]] = {
    "N_left": [[0.46, 0.36], [0.50, 0.36], [0.50, 0.04], [0.46, 0.04]],
    "N_through": [[0.41, 0.36], [0.46, 0.36], [0.46, 0.04], [0.41, 0.04]],
    "E_left": [[0.64, 0.46], [0.64, 0.50], [0.96, 0.50], [0.96, 0.46]],
    "E_through": [[0.64, 0.41], [0.64, 0.46], [0.96, 0.46], [0.96, 0.41]],
    "S_left": [[0.50, 0.64], [0.54, 0.64], [0.54, 0.96], [0.50, 0.96]],
    "S_through": [[0.54, 0.64], [0.59, 0.64], [0.59, 0.96], [0.54, 0.96]],
    "W_left": [[0.36, 0.50], [0.36, 0.54], [0.04, 0.54], [0.04, 0.50]],
    "W_through": [[0.36, 0.54], [0.36, 0.59], [0.04, 0.59], [0.04, 0.54]],
}


@dataclass
class LaneGeometry:
    """Calibrated pixel polygon and perspective homography for a single lane."""

    lane_id: str
    approach: str
    movement: str
    pixel_polygon: np.ndarray  # shape (4, 2), float32
    homography: np.ndarray  # shape (3, 3), float64 (px -> meters)
    inv_homography: np.ndarray  # shape (3, 3), float64 (meters -> px)


class IntersectionCalibrator:
    """Maps image-space lane polygons to a 75m longitudinal traffic frame."""

    def __init__(
        self,
        config_path: str | Path = "configs/video_lanes_default.json",
        segment_length: float = 75.0,
        lane_width: float = 3.5,
    ) -> None:
        """Initialize the intersection calibrator.

        Args:
            config_path: Path to JSON lane polygon configuration.
            segment_length: Upstream longitudinal distance in meters (default: 75.0).
            lane_width: Nominal lane width in meters (default: 3.5).
        """
        self.config_path = Path(config_path)
        self.segment_length = segment_length
        self.lane_width = lane_width
        self.normalized_polygons: dict[str, list[list[float]]] = self._load_or_default()
        self._lanes: dict[str, LaneGeometry] = {}
        self._frame_size: tuple[int, int] | None = None

    def _load_or_default(self) -> dict[str, list[list[float]]]:
        """Load normalized polygons from JSON or fall back to default layout."""
        if self.config_path.exists():
            with self.config_path.open("r", encoding="utf-8") as f:
                data = json.load(f)
            return {k: v for k, v in data.items() if k in LANE_ORDER}
        return {k: [list(pt) for pt in v] for k, v in DEFAULT_NORMALIZED_POLYGONS.items()}

    def save_config(self, path: str | Path | None = None) -> Path:
        """Persist normalized lane polygons to JSON."""
        out_path = Path(path) if path is not None else self.config_path
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as f:
            json.dump(self.normalized_polygons, f, indent=2)
        return out_path

    @staticmethod
    def _polygon_area(pts: np.ndarray) -> float:
        """Compute polygon area using the Shoelace formula."""
        x = pts[:, 0]
        y = pts[:, 1]
        return float(0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))

    @staticmethod
    def _has_distinct_points(pts: np.ndarray, min_dist: float) -> bool:
        """Return True if all 4 vertices are pairwise separated by at least min_dist."""
        if pts.shape != (4, 2):
            return False
        for i in range(4):
            for j in range(i + 1, 4):
                if float(np.linalg.norm(pts[i] - pts[j])) < min_dist:
                    return False
        return True

    def _compute_homographies(
        self,
        cv2_mod: Any,
        norm_poly: list[list[float]],
        dst_pts: np.ndarray,
        width: int,
        height: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        """Validate polygon and return (src_pts, H, H_inv), or None if degenerate."""
        if len(norm_poly) != 4:
            return None
        norm_arr = np.array(norm_poly, dtype=np.float64)
        if not np.isfinite(norm_arr).all() or self._polygon_area(norm_arr) <= 1e-5:
            return None

        src_pts = np.array(
            [[pt[0] * width, pt[1] * height] for pt in norm_poly],
            dtype=np.float32,
        )
        if not self._has_distinct_points(src_pts, min_dist=2.0):
            return None
        if self._polygon_area(src_pts.astype(np.float64)) <= 25.0:
            return None

        try:
            homography = cv2_mod.getPerspectiveTransform(src_pts, dst_pts)
            if not np.isfinite(homography).all() or abs(float(np.linalg.det(homography))) <= 1e-10:
                return None
            inv_homography = np.linalg.inv(homography)
            if not np.isfinite(inv_homography).all():
                return None
        except (cv2_mod.error, np.linalg.LinAlgError):
            return None

        return src_pts, homography, inv_homography

    def build_for_frame(self, width: int, height: int) -> dict[str, LaneGeometry]:
        """Compute pixel polygons and perspective transforms for a video resolution."""
        cv2_mod = _require_cv2()
        if self._frame_size == (width, height) and self._lanes:
            return self._lanes

        dst_pts = np.array(
            [
                [0.0, 0.0],
                [self.lane_width, 0.0],
                [self.lane_width, self.segment_length],
                [0.0, self.segment_length],
            ],
            dtype=np.float32,
        )

        lanes: dict[str, LaneGeometry] = {}
        for lane_id in LANE_ORDER:
            norm_poly = self.normalized_polygons.get(
                lane_id, DEFAULT_NORMALIZED_POLYGONS[lane_id]
            )
            res = self._compute_homographies(cv2_mod, norm_poly, dst_pts, width, height)
            if res is None:
                print(
                    f"[LaneCalibrator] Warning: degenerate polygon for '{lane_id}', "
                    "falling back to default quad"
                )
                fallback_poly = DEFAULT_NORMALIZED_POLYGONS[lane_id]
                self.normalized_polygons[lane_id] = [list(pt) for pt in fallback_poly]
                res = self._compute_homographies(cv2_mod, fallback_poly, dst_pts, width, height)
                assert res is not None

            src_pts, homography, inv_homography = res
            approach, movement = lane_id.split("_", maxsplit=1)
            lanes[lane_id] = LaneGeometry(
                lane_id=lane_id,
                approach=approach,
                movement=movement,
                pixel_polygon=src_pts,
                homography=homography,
                inv_homography=inv_homography,
            )

        self._lanes = lanes
        self._frame_size = (width, height)
        return lanes

    def map_point(
        self, px: float, py: float, width: int, height: int
    ) -> tuple[str, float] | None:
        """Map an image pixel (x, y) to (lane_id, dist_from_stop_m) if inside a lane."""
        cv2_mod = _require_cv2()
        lanes = self.build_for_frame(width, height)
        pt = (float(px), float(py))

        for lane_id in LANE_ORDER:
            geom = lanes[lane_id]
            inside = cv2_mod.pointPolygonTest(geom.pixel_polygon, pt, False)
            if inside >= 0:
                src = np.array([[[px, py]]], dtype=np.float32)
                mapped = cv2_mod.perspectiveTransform(src, geom.homography)[0][0]
                dist_m = float(np.clip(mapped[1], 0.0, self.segment_length))
                return lane_id, dist_m
        return None

    def cell_polygon_pixels(
        self, lane_id: str, cell_idx: int, cell_length: float, width: int, height: int
    ) -> np.ndarray:
        """Project a longitudinal DTSE cell [c*5m, (c+1)*5m] back to image pixels."""
        cv2_mod = _require_cv2()
        lanes = self.build_for_frame(width, height)
        geom = lanes[lane_id]
        d0 = cell_idx * cell_length
        d1 = (cell_idx + 1) * cell_length
        world_pts = np.array(
            [[[0.0, d0], [self.lane_width, d0], [self.lane_width, d1], [0.0, d1]]],
            dtype=np.float32,
        )
        px_pts = cv2_mod.perspectiveTransform(world_pts, geom.inv_homography)[0]
        return px_pts.astype(np.int32)

    def calibrate_interactive(
        self,
        video_path: str | Path,
        save_path: str | Path | None = None,
        calib_sec: float = 2.0,
    ) -> Path:
        """Launch interactive ROI calibration on a non-dark frame (OpenCV/Matplotlib)."""
        cv2_mod = _require_cv2()
        cap = cv2_mod.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise FileNotFoundError(f"Could not open video file: {video_path}")

        if calib_sec > 0.0:
            cap.set(cv2_mod.CAP_PROP_POS_MSEC, float(calib_sec) * 1000.0)

        frame: np.ndarray | None = None
        last_valid: np.ndarray | None = None
        for _ in range(150):
            ok, candidate = cap.read()
            if not ok or candidate is None:
                break
            last_valid = candidate
            if float(candidate.mean()) > 20.0:
                frame = candidate
                break
        cap.release()

        if frame is None:
            frame = last_valid
        if frame is None:
            raise RuntimeError(f"Could not read a valid frame from: {video_path}")

        win_name = "Lane ROI Calibration (Click 4 pts: stop-L, stop-R, up-R, up-L)"
        try:
            cv2_mod.namedWindow(win_name, cv2_mod.WINDOW_NORMAL)
        except cv2_mod.error:
            return self._calibrate_matplotlib(frame, save_path=save_path)

        height, width = frame.shape[:2]
        clicked_pts: list[tuple[int, int]] = []

        def _on_mouse(event: int, x: int, y: int, flags: int, param: Any) -> None:
            _ = flags, param
            if event == cv2_mod.EVENT_LBUTTONDOWN and len(clicked_pts) < 4:
                if clicked_pts:
                    px, py = clicked_pts[-1]
                    if ((x - px) ** 2 + (y - py) ** 2) ** 0.5 < 5.0:
                        return
                clicked_pts.append((x, y))

        cv2_mod.setMouseCallback(win_name, _on_mouse)

        try:
            for lane_id in LANE_ORDER:
                clicked_pts.clear()
                while True:
                    canvas = frame.copy()
                    for prev_id, norm_poly in self.normalized_polygons.items():
                        pts = np.array(
                            [[int(p[0] * width), int(p[1] * height)] for p in norm_poly],
                            dtype=np.int32,
                        )
                        color = (255, 200, 0) if prev_id == lane_id else (100, 140, 160)
                        cv2_mod.polylines(canvas, [pts], True, color, 2)

                    for i, pt in enumerate(clicked_pts):
                        cv2_mod.circle(canvas, pt, 6, (0, 255, 0), -1)
                        cv2_mod.putText(
                            canvas,
                            str(i + 1),
                            (pt[0] + 8, pt[1] - 6),
                            cv2_mod.FONT_HERSHEY_SIMPLEX,
                            0.6,
                            (0, 255, 0),
                            2,
                        )

                    msg = (
                        f"Lane [{lane_id}] ({len(clicked_pts)}/4 pts) | "
                        "ENTER=confirm, r=reset, s=keep default, q=save&exit"
                    )
                    cv2_mod.rectangle(canvas, (0, 0), (width, 36), (15, 23, 42), -1)
                    cv2_mod.putText(
                        canvas,
                        msg,
                        (12, 24),
                        cv2_mod.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (240, 248, 255),
                        2,
                    )
                    cv2_mod.imshow(win_name, canvas)
                    key = cv2_mod.waitKey(30) & 0xFF

                    if key == ord("r"):
                        clicked_pts.clear()
                    elif key == ord("s"):
                        break
                    elif key == ord("q"):
                        return self.save_config(save_path)
                    elif key in (13, 10) and len(clicked_pts) == 4:
                        self.normalized_polygons[lane_id] = [
                            [round(px / width, 4), round(py / height, 4)]
                            for px, py in clicked_pts
                        ]
                        break
        finally:
            cv2_mod.destroyAllWindows()

        self._lanes.clear()
        return self.save_config(save_path)

    def _calibrate_matplotlib(
        self, frame: np.ndarray, save_path: str | Path | None = None
    ) -> Path:
        """Interactive Matplotlib fallback when OpenCV HighGUI is unavailable."""
        cv2_mod = _require_cv2()
        import matplotlib.pyplot as plt

        if plt.get_backend().lower() == "agg":
            print(
                "Warning: OpenCV HighGUI and Matplotlib GUI backends are unavailable. "
                "Saving default lane polygons; edit the JSON file directly if needed."
            )
            return self.save_config(save_path)

        rgb = cv2_mod.cvtColor(frame, cv2_mod.COLOR_BGR2RGB)
        height, width = rgb.shape[:2]

        for lane_id in LANE_ORDER:
            fig, ax = plt.subplots(figsize=(11, 7))
            ax.imshow(rgb)
            for prev_id, norm_poly in self.normalized_polygons.items():
                xs = [p[0] * width for p in norm_poly] + [norm_poly[0][0] * width]
                ys = [p[1] * height for p in norm_poly] + [norm_poly[0][1] * height]
                color = "#f59e0b" if prev_id == lane_id else "#38bdf8"
                ax.plot(xs, ys, color=color, linewidth=1.8, alpha=0.8)

            ax.set_title(
                f"Lane [{lane_id}] — Click 4 corners (stop-L, stop-R, up-R, up-L) "
                "| Close window to skip/keep default",
                fontsize=11,
            )
            pts = plt.ginput(4, timeout=0)
            plt.close(fig)

            if len(pts) == 4:
                deduped: list[tuple[float, float]] = []
                for px, py in pts:
                    if not deduped or ((px - deduped[-1][0]) ** 2 + (py - deduped[-1][1]) ** 2) ** 0.5 >= 5.0:
                        deduped.append((float(px), float(py)))
                if len(deduped) == 4:
                    self.normalized_polygons[lane_id] = [
                        [round(px / width, 4), round(py / height, 4)]
                        for px, py in deduped
                    ]

        self._lanes.clear()
        return self.save_config(save_path)
