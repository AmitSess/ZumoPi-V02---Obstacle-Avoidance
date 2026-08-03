from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

MIN_OBJECT_AREA = 3000
MAX_MISSING_FRAMES = 12
MAX_MATCH_DISTANCE_PX = 120
MAX_MISSED_MATCH_DISTANCE_PX = 190
MAX_VISIBLE_MISSING_FRAMES = 5
MASK_KERNEL = np.ones((5, 5), dtype=np.uint8)
BALL_SPLIT_PADDING_PX = 3
BALL_SPLIT_MIN_PEAK_RATIO = 0.45
GENERIC_DUPLICATE_IOU = 0.25

# Increased vertical kernel height from 21 to 60 to help bridge 
# larger gaps when cones are close to the camera.
VERTICAL_CONE_KERNEL = np.ones((60, 9), dtype=np.uint)


@dataclass
class DetectedObject:
    track_id: int
    label: str
    bbox: Tuple[int, int, int, int]
    centroid: Tuple[int, int]
    color: Tuple[int, int, int]
    area_px: float
    age: int = 1
    missed_frames: int = 0
    velocity: Tuple[float, float] = (0.0, 0.0)


def _bbox_iou(box_a: Tuple[int, int, int, int], box_b: Tuple[int, int, int, int]) -> float:
    ax, ay, aw, ah = box_a
    bx, by, bw, bh = box_b

    x1 = max(ax, bx)
    y1 = max(ay, by)
    x2 = min(ax + aw, bx + bw)
    y2 = min(ay + ah, by + bh)

    inter_w = max(0, x2 - x1)
    inter_h = max(0, y2 - y1)
    intersection = inter_w * inter_h
    if intersection <= 0:
        return 0.0

    union = (aw * ah) + (bw * bh) - intersection
    if union <= 0:
        return 0.0
    return float(intersection / union)


def _bbox_intersection_area(box_a: Tuple[int, int, int, int], box_b: Tuple[int, int, int, int]) -> int:
    ax, ay, aw, ah = box_a
    bx, by, bw, bh = box_b

    x1 = max(ax, bx)
    y1 = max(ay, by)
    x2 = min(ax + aw, bx + bw)
    y2 = min(ay + ah, by + bh)

    return max(0, x2 - x1) * max(0, y2 - y1)


def _contour_centroid(contour: np.ndarray) -> Tuple[int, int]:
    moments = cv2.moments(contour)
    if moments["m00"] == 0:
        x, y, w, h = cv2.boundingRect(contour)
        return (x + (w // 2), y + (h // 2))
    return (int(moments["m10"] / moments["m00"]), int(moments["m01"] / moments["m00"]))


def _predicted_centroid(track: DetectedObject) -> Tuple[float, float]:
    prediction_frames = min(track.missed_frames + 1, 3)
    return (
        track.centroid[0] + (track.velocity[0] * prediction_frames),
        track.centroid[1] + (track.velocity[1] * prediction_frames),
    )


def _track_detection_distance(track: DetectedObject, detection: Dict[str, object]) -> float:
    det_centroid = detection["centroid"]
    predicted_x, predicted_y = _predicted_centroid(track)
    predicted_distance = float(np.hypot(predicted_x - det_centroid[0], predicted_y - det_centroid[1]))
    last_distance = float(
        np.hypot(
            track.centroid[0] - det_centroid[0],
            track.centroid[1] - det_centroid[1],
        )
    )
    return min(predicted_distance, last_distance)


def _square_bbox(
    x: int,
    y: int,
    w: int,
    h: int,
    frame_shape: Tuple[int, int, int],
) -> Tuple[int, int, int, int]:
    frame_h, frame_w = frame_shape[:2]
    side = min(max(w, h), frame_w, frame_h)
    center_x = x + (w // 2)
    center_y = y + (h // 2)
    square_x = max(0, min(frame_w - side, center_x - (side // 2)))
    square_y = max(0, min(frame_h - side, center_y - (side // 2)))
    return (int(square_x), int(square_y), int(side), int(side))


def _is_duplicate_detection(
    bbox: Tuple[int, int, int, int],
    detections: List[Dict[str, object]],
) -> bool:
    for detection in detections:
        det_bbox = detection["bbox"]
        det_area = det_bbox[2] * det_bbox[3]
        if det_area <= 0:
            continue

        if _bbox_iou(bbox, det_bbox) >= GENERIC_DUPLICATE_IOU:
            return True
        if _bbox_intersection_area(bbox, det_bbox) / float(det_area) >= 0.55:
            return True

    return False


def _build_color_mask(hsv: np.ndarray) -> np.ndarray:
    bright_mask = cv2.inRange(hsv, np.array([0, 50, 50]), np.array([180, 255, 255]))

    orange_mask = cv2.inRange(hsv, np.array([5, 80, 60]), np.array([25, 255, 255]))
    yellow_mask = cv2.inRange(hsv, np.array([20, 70, 70]), np.array([40, 255, 255]))
    green_mask = cv2.inRange(hsv, np.array([35, 60, 50]), np.array([90, 255, 255]))
    blue_mask = cv2.inRange(hsv, np.array([90, 60, 50]), np.array([135, 255, 255]))
    red_mask_1 = cv2.inRange(hsv, np.array([0, 80, 60]), np.array([10, 255, 255]))
    red_mask_2 = cv2.inRange(hsv, np.array([170, 80, 60]), np.array([180, 255, 255]))
    
    # Added white mask to catch the reflective stripes on close-up cones
    white_mask = cv2.inRange(hsv, np.array([0, 0, 150]), np.array([180, 40, 255]))

    combined = bright_mask & (
        orange_mask | yellow_mask | green_mask | blue_mask | red_mask_1 | red_mask_2 | white_mask
    )
    combined = cv2.morphologyEx(combined, cv2.MORPH_OPEN, MASK_KERNEL)
    combined = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, MASK_KERNEL)
    return cv2.dilate(combined, MASK_KERNEL, iterations=1)


def _build_ball_mask(hsv: np.ndarray) -> np.ndarray:
    bright_mask = cv2.inRange(hsv, np.array([0, 45, 45]), np.array([180, 255, 255]))

    orange_mask = cv2.inRange(hsv, np.array([5, 70, 55]), np.array([25, 255, 255]))
    yellow_mask = cv2.inRange(hsv, np.array([18, 60, 60]), np.array([42, 255, 255]))
    green_mask = cv2.inRange(hsv, np.array([35, 50, 45]), np.array([95, 255, 255]))
    blue_mask = cv2.inRange(hsv, np.array([88, 50, 45]), np.array([140, 255, 255]))
    red_mask_1 = cv2.inRange(hsv, np.array([0, 70, 55]), np.array([12, 255, 255]))
    red_mask_2 = cv2.inRange(hsv, np.array([168, 70, 55]), np.array([180, 255, 255]))

    combined = bright_mask & (
        orange_mask | yellow_mask | green_mask | blue_mask | red_mask_1 | red_mask_2
    )
    combined = cv2.morphologyEx(combined, cv2.MORPH_OPEN, MASK_KERNEL)
    combined = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, MASK_KERNEL)
    return cv2.dilate(combined, MASK_KERNEL, iterations=1)


def _build_cone_mask(hsv: np.ndarray) -> np.ndarray:
    base_mask = _build_color_mask(hsv)
    # Multi-color cones often appear as separate stacked blobs.
    # A tall closing kernel merges those layers into one candidate object.
    merged = cv2.morphologyEx(base_mask, cv2.MORPH_CLOSE, VERTICAL_CONE_KERNEL)
    merged = cv2.dilate(merged, MASK_KERNEL, iterations=1)
    return merged


def _classify_ball_contour(contour: np.ndarray) -> Optional[str]:
    area = cv2.contourArea(contour)
    if area < MIN_OBJECT_AREA:
        return None

    perimeter = cv2.arcLength(contour, True)
    if perimeter <= 0:
        return None

    x, y, w, h = cv2.boundingRect(contour)
    if w <= 0 or h <= 0:
        return None

    aspect_ratio = w / float(h)
    circularity = (4.0 * np.pi * area) / (perimeter * perimeter)
    fill_ratio = area / float(w * h)
    (_, _), radius = cv2.minEnclosingCircle(contour)
    circle_area = np.pi * radius * radius if radius > 0 else 0.0
    circle_fill = area / circle_area if circle_area > 0 else 0.0

    if (
        0.62 <= circularity <= 1.20
        and 0.75 <= aspect_ratio <= 1.25
        and fill_ratio >= 0.50
        and circle_fill >= 0.55
    ):
        return "BALL"

    return None


def _offset_contour(contour: np.ndarray, offset_x: int, offset_y: int) -> np.ndarray:
    return contour + np.array([[[offset_x, offset_y]]], dtype=contour.dtype)


def _split_touching_ball_contour(ball_mask: np.ndarray, contour: np.ndarray) -> List[np.ndarray]:
    x, y, w, h = cv2.boundingRect(contour)
    if w <= 0 or h <= 0:
        return [contour]

    x1 = max(0, x - BALL_SPLIT_PADDING_PX)
    y1 = max(0, y - BALL_SPLIT_PADDING_PX)
    x2 = min(ball_mask.shape[1], x + w + BALL_SPLIT_PADDING_PX)
    y2 = min(ball_mask.shape[0], y + h + BALL_SPLIT_PADDING_PX)
    roi_mask = ball_mask[y1:y2, x1:x2]
    if roi_mask.size == 0:
        return [contour]

    distance = cv2.distanceTransform(roi_mask, cv2.DIST_L2, 5)
    max_distance = float(distance.max())
    if max_distance <= 0.0:
        return [contour]

    _, sure_foreground = cv2.threshold(
        distance,
        BALL_SPLIT_MIN_PEAK_RATIO * max_distance,
        255,
        cv2.THRESH_BINARY,
    )
    sure_foreground = sure_foreground.astype(np.uint8)
    num_labels, markers = cv2.connectedComponents(sure_foreground)
    if num_labels <= 2:
        return [contour]

    sure_background = cv2.dilate(roi_mask, MASK_KERNEL, iterations=2)
    unknown = cv2.subtract(sure_background, sure_foreground)
    markers = markers + 1
    markers[unknown > 0] = 0

    watershed_input = cv2.cvtColor(roi_mask, cv2.COLOR_GRAY2BGR)
    cv2.watershed(watershed_input, markers)

    split_contours: List[np.ndarray] = []
    for label in range(2, num_labels + 1):
        separated_mask = np.zeros_like(roi_mask)
        separated_mask[(markers == label) & (roi_mask > 0)] = 255
        separated_contours, _ = cv2.findContours(
            separated_mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )
        if not separated_contours:
            continue

        best_contour = max(separated_contours, key=cv2.contourArea)
        if cv2.contourArea(best_contour) < MIN_OBJECT_AREA:
            continue
        split_contours.append(_offset_contour(best_contour, x1, y1))

    return split_contours if len(split_contours) >= 2 else [contour]


def _find_ball_contours(ball_mask: np.ndarray) -> List[np.ndarray]:
    contours, _ = cv2.findContours(ball_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    ball_contours: List[np.ndarray] = []

    for contour in contours:
        if _classify_ball_contour(contour) is not None:
            ball_contours.append(contour)
            continue

        ball_contours.extend(_split_touching_ball_contour(ball_mask, contour))

    return ball_contours


def _classify_cone_contour(contour: np.ndarray) -> Optional[str]:
    area = cv2.contourArea(contour)
    if area < MIN_OBJECT_AREA:
        return None

    perimeter = cv2.arcLength(contour, True)
    if perimeter <= 0:
        return None

    # 1. Simplify the shape to count vertices
    approx = cv2.approxPolyDP(contour, 0.04 * perimeter, True)
    num_vertices = len(approx)

    # 2. Calculate Solidity (Area vs Convex Hull Area)
    hull = cv2.convexHull(contour)
    hull_area = cv2.contourArea(hull)
    solidity = float(area) / hull_area if hull_area > 0 else 0

    # 3. Check bounding box proportions
    x, y, w, h = cv2.boundingRect(contour)
    if w <= 0 or h <= 0:
        return None

    # Cone logic: 3 to 4 vertices (triangle-ish), highly solid, and taller than it is wide
    if 3 <= num_vertices <= 4 and solidity > 0.85:
        if h > w * 1.1:
            return "CONE"

    return None


def _classify_generic_obstacle_contour(contour: np.ndarray) -> Optional[str]:
    area = cv2.contourArea(contour)
    if area < MIN_OBJECT_AREA:
        return None

    x, y, w, h = cv2.boundingRect(contour)
    if w <= 0 or h <= 0:
        return None

    fill_ratio = area / float(w * h)
    if fill_ratio < 0.25:
        return None

    return "OBSTACLE"


class FrameObjectTracker:
    def __init__(self) -> None:
        self.next_track_id = 1
        self.tracks: Dict[int, DetectedObject] = {}

    def _extract_detections(self, frame: np.ndarray) -> List[Dict[str, object]]:
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        color_mask = _build_color_mask(hsv)
        ball_mask = _build_ball_mask(hsv)
        cone_mask = _build_cone_mask(hsv)

        detections: List[Dict[str, object]] = []
        for contour in _find_ball_contours(ball_mask):
            if _classify_ball_contour(contour) is None:
                continue

            x, y, w, h = cv2.boundingRect(contour)
            roi_mask = ball_mask[y:y + h, x:x + w]
            roi_frame = frame[y:y + h, x:x + w]
            if roi_mask.size == 0 or roi_frame.size == 0:
                continue

            pixels = roi_frame[roi_mask > 0]
            if pixels.size == 0:
                continue

            color = tuple(int(v) for v in np.median(pixels, axis=0).astype(np.uint8).tolist())
            detections.append(
                {
                    "label": "BALL",
                    "bbox": (x, y, w, h),
                    "centroid": _contour_centroid(contour),
                    "color": color,
                    "area_px": float(cv2.contourArea(contour)),
                }
            )

        cone_contours, _ = cv2.findContours(cone_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in cone_contours:
            if _classify_cone_contour(contour) is None:
                continue

            x, y, w, h = cv2.boundingRect(contour)
            roi_mask = cone_mask[y:y + h, x:x + w]
            roi_frame = frame[y:y + h, x:x + w]
            if roi_mask.size == 0 or roi_frame.size == 0:
                continue

            pixels = roi_frame[roi_mask > 0]
            if pixels.size == 0:
                continue

            color = tuple(int(v) for v in np.median(pixels, axis=0).astype(np.uint8).tolist())
            detections.append(
                {
                    "label": "CONE",
                    "bbox": (x, y, w, h),
                    "centroid": _contour_centroid(contour),
                    "color": color,
                    "area_px": float(cv2.contourArea(contour)),
                }
            )

        generic_contours, _ = cv2.findContours(color_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in generic_contours:
            if _classify_generic_obstacle_contour(contour) is None:
                continue

            x, y, w, h = cv2.boundingRect(contour)
            bbox = _square_bbox(x, y, w, h, frame.shape)
            if _is_duplicate_detection(bbox, detections):
                continue

            roi_mask = color_mask[y:y + h, x:x + w]
            roi_frame = frame[y:y + h, x:x + w]
            if roi_mask.size == 0 or roi_frame.size == 0:
                continue

            pixels = roi_frame[roi_mask > 0]
            if pixels.size == 0:
                continue

            color = tuple(int(v) for v in np.median(pixels, axis=0).astype(np.uint8).tolist())
            detections.append(
                {
                    "label": "OBSTACLE",
                    "bbox": bbox,
                    "centroid": _contour_centroid(contour),
                    "color": color,
                    "area_px": float(cv2.contourArea(contour)),
                }
            )

        return detections

    def _match_score(self, track: DetectedObject, detection: Dict[str, object]) -> float:
        det_bbox = detection["bbox"]
        centroid_distance = _track_detection_distance(track, detection)
        bbox_iou = _bbox_iou(track.bbox, det_bbox)
        return centroid_distance + ((1.0 - bbox_iou) * 60.0)

    def _update_tracks(self, detections: List[Dict[str, object]]) -> List[DetectedObject]:
        updated_track_ids = set()
        unmatched_detections = set(range(len(detections)))
        candidate_matches = []

        for track_id, track in self.tracks.items():
            for det_idx, detection in enumerate(detections):
                if track.label != detection["label"]:
                    continue

                centroid_distance = _track_detection_distance(track, detection)
                max_match_distance = (
                    MAX_MATCH_DISTANCE_PX
                    if track.missed_frames == 0
                    else MAX_MISSED_MATCH_DISTANCE_PX
                )
                if centroid_distance > max_match_distance:
                    continue

                candidate_matches.append((self._match_score(track, detection), track_id, det_idx))

        for _, track_id, det_idx in sorted(candidate_matches, key=lambda item: item[0]):
            if track_id in updated_track_ids or det_idx not in unmatched_detections:
                continue

            detection = detections[det_idx]
            track = self.tracks[track_id]
            old_centroid = track.centroid
            track.bbox = detection["bbox"]
            track.centroid = detection["centroid"]
            track.color = detection["color"]
            track.area_px = detection["area_px"]
            measured_velocity = (
                track.centroid[0] - old_centroid[0],
                track.centroid[1] - old_centroid[1],
            )
            track.velocity = (
                (track.velocity[0] * 0.6) + (measured_velocity[0] * 0.4),
                (track.velocity[1] * 0.6) + (measured_velocity[1] * 0.4),
            )
            track.age += 1
            track.missed_frames = 0

            updated_track_ids.add(track_id)
            unmatched_detections.remove(det_idx)

        for track_id in list(self.tracks.keys()):
            if track_id in updated_track_ids:
                continue
            self.tracks[track_id].missed_frames += 1
            self.tracks[track_id].velocity = (
                self.tracks[track_id].velocity[0] * 0.75,
                self.tracks[track_id].velocity[1] * 0.75,
            )
            if self.tracks[track_id].missed_frames > MAX_MISSING_FRAMES:
                del self.tracks[track_id]

        for det_idx in unmatched_detections:
            detection = detections[det_idx]
            self.tracks[self.next_track_id] = DetectedObject(
                track_id=self.next_track_id,
                label=detection["label"],
                bbox=detection["bbox"],
                centroid=detection["centroid"],
                color=detection["color"],
                area_px=detection["area_px"],
            )
            self.next_track_id += 1

        return sorted(self.tracks.values(), key=lambda track: track.track_id)

    def _draw_tracks(self, frame: np.ndarray, tracks: List[DetectedObject]) -> np.ndarray:
        annotated = frame.copy()

        for track in tracks:
            if track.missed_frames > MAX_VISIBLE_MISSING_FRAMES:
                continue

            x, y, w, h = track.bbox
            draw_color = track.color
            if track.missed_frames > 0:
                draw_color = tuple(max(0, int(channel * 0.65)) for channel in track.color)

            cv2.rectangle(annotated, (x, y), (x + w, y + h), draw_color, 3)

            label = track.label
            text_size, baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            text_x = max(0, x)
            text_y = max(text_size[1] + 4, y - 10)
            box_pt1 = (text_x - 4, text_y - text_size[1] - 4)
            box_pt2 = (text_x + text_size[0] + 4, text_y + baseline)

            cv2.rectangle(annotated, box_pt1, box_pt2, (0, 0, 0), -1)
            cv2.putText(
                annotated,
                label,
                (text_x, text_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

        return annotated

    def process_frame(self, frame: np.ndarray) -> Tuple[np.ndarray, List[DetectedObject]]:
        detections = self._extract_detections(frame)
        tracks = self._update_tracks(detections)
        annotated = self._draw_tracks(frame, tracks)
        return annotated, tracks


_DEFAULT_TRACKER = FrameObjectTracker()


def annotate_detected_objects(frame: np.ndarray) -> Tuple[np.ndarray, List[DetectedObject]]:
    return _DEFAULT_TRACKER.process_frame(frame)
