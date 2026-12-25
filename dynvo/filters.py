"""Independent optical-flow and semantic keep-mask generators."""

import cv2
import numpy as np


class OpticalFlow:
    def __init__(self, camera, options):
        f_x, f_y, c_x, c_y = (camera[f"Camera1.{key}"] for key in ("fx", "fy", "cx", "cy"))
        self.matrix = np.array([[f_x, 0, c_x], [0, f_y, c_y], [0, 0, 1]], dtype=np.float64)
        self.distortion = np.array([camera.get("Camera1." + key, 0)
                                    for key in ("k1", "k2", "p1", "p2", "k3")], dtype=np.float64)
        self.scale = camera["RGBD.DepthMapFactor"]
        self.options = options
        self.previous = None

    def __call__(self, rgb, depth, timestamp):
        gray = cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY)
        previous, self.previous = self.previous, (gray, depth, timestamp)
        keep = np.full(gray.shape, 255, dtype=np.uint8)
        options = self.options
        if previous is None:
            return keep, "first_frame"
        prev_gray, prev_depth, prev_time = previous
        if timestamp - prev_time > options["max_frame_gap_s"]:
            return keep, "frame_gap"
        corners = cv2.goodFeaturesToTrack(
            prev_gray, maxCorners=options["max_corners"], qualityLevel=0.01, minDistance=7,
            mask=(prev_depth > 0).astype(np.uint8), blockSize=7,
        )
        minimum = options["min_inliers"]
        if corners is None or len(corners) < minimum:
            return keep, "too_few_corners"

        lk = dict(winSize=(21, 21), maxLevel=3)
        tracked, status, _ = cv2.calcOpticalFlowPyrLK(prev_gray, gray, corners, None, **lk)
        if tracked is None:
            return keep, "too_few_tracks"
        forward = status.ravel().astype(bool) & np.isfinite(tracked.reshape(-1, 2)).all(axis=1)
        corners, tracked = corners[forward], tracked[forward]
        if len(corners) < minimum:
            return keep, "too_few_tracks"
        back, status, _ = cv2.calcOpticalFlowPyrLK(gray, prev_gray, tracked, None, **lk)
        if back is None:
            return keep, "too_few_tracks"
        src = corners.reshape(-1, 2)
        dst = tracked.reshape(-1, 2)
        height, width = gray.shape
        good = status.ravel().astype(bool)
        good &= np.linalg.norm(src - back.reshape(-1, 2), axis=1) <= options["fb_px"]
        good &= (dst[:, 0] >= 0) & (dst[:, 0] < width) & (dst[:, 1] >= 0) & (dst[:, 1] < height)
        src, dst = src[good], dst[good]
        if len(src) < minimum:
            return keep, "too_few_tracks"
        x, y = np.rint(src).astype(int).T
        z = prev_depth[y.clip(0, height - 1), x.clip(0, width - 1)] / self.scale
        supported = np.isfinite(z) & (z > 0)
        src, dst, z = src[supported], dst[supported], z[supported]
        if len(src) < minimum:
            return keep, "too_few_depth_tracks"

        xy = cv2.undistortPoints(src, self.matrix, self.distortion).reshape(-1, 2)
        points = np.column_stack((xy, np.ones(len(xy)))) * z[:, None]
        try:
            ok, rotation, translation, inliers = cv2.solvePnPRansac(
                points, dst, self.matrix, self.distortion, iterationsCount=150,
                reprojectionError=options["pnp_px"], confidence=0.995, flags=cv2.SOLVEPNP_EPNP,
            )
        except cv2.error:
            return keep, "pnp_failure"
        if not ok or inliers is None or len(inliers) < max(minimum, options["min_inlier_ratio"] * len(points)):
            return keep, "weak_camera_motion"
        indexes = inliers.ravel()
        hull = cv2.convexHull(dst[indexes])
        if cv2.contourArea(hull) < options["min_inlier_coverage"] * width * height:
            return keep, "narrow_inlier_support"

        projected, _ = cv2.projectPoints(points, rotation, translation, self.matrix, self.distortion)
        local_rotation, _ = cv2.Rodrigues(rotation)
        positive_depth = (points @ local_rotation.T + translation.ravel())[:, 2] > 0
        residual = np.linalg.norm(projected.reshape(-1, 2) - dst, axis=1)
        if (not np.isfinite(residual).all() or not positive_depth[indexes].all()
                or np.median(residual[indexes]) > options["pnp_px"]):
            return keep, "weak_camera_motion"

        dynamic = positive_depth & (residual > options["residual_px"])
        for point in np.rint(dst[dynamic]).astype(int):
            cv2.circle(keep, tuple(point), options["mask_radius_px"], 0, -1)
        for point in np.rint(dst[indexes]).astype(int):
            cv2.circle(keep, tuple(point), options["protect_radius_px"], 255, -1)
        return keep, "ok"


class Semantic:
    def __init__(self, options, checkpoint, device):
        import torch
        from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor

        self.torch = torch
        self.device = torch.device("cuda" if device == "auto" and torch.cuda.is_available()
                                   else "cpu" if device == "auto" else device)
        path = checkpoint or options["model"]
        source = {"local_files_only": True} if checkpoint else {"revision": options["revision"]}
        self.processor = SegformerImageProcessor.from_pretrained(path, **source)
        self.model = SegformerForSemanticSegmentation.from_pretrained(
            path, use_safetensors=True, **source,
        ).to(self.device).eval()
        labels = {label.strip().casefold(): int(index) for index, label in self.model.config.id2label.items()}
        static_classes = [label.strip().casefold() for label in options["static_classes"]]
        unknown = set(static_classes) - labels.keys()
        if unknown:
            raise ValueError(f"Unknown ADE20K labels: {', '.join(sorted(unknown))}")
        if not static_classes:
            raise ValueError("Specify at least one static ADE20K class")
        self.keep_ids = [labels[label] for label in static_classes]

    def __call__(self, rgb, _depth, _timestamp):
        torch = self.torch
        rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)
        with torch.inference_mode():
            encoded = self.processor(images=rgb, return_tensors="pt")
            output = self.model(pixel_values=encoded.pixel_values.to(self.device))
            labels = self.processor.post_process_semantic_segmentation(
                output, target_sizes=[rgb.shape[:2]],
            )[0].cpu().numpy()
        return np.isin(labels, self.keep_ids).astype(np.uint8) * 255, "ok"
