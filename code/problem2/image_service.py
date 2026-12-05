"""Image service: lens undistortion and capture quality checks (blur & exposure)."""
import cv2
import numpy as np

from .models import CameraCalibration, ImageQualityReport


def undistort_image(img: np.ndarray, calib: CameraCalibration) -> tuple[np.ndarray, np.ndarray]:
    """Remove lens distortion using calibrated intrinsics and return (undistorted, new_K)."""
    h, w = img.shape[:2]
    K, D = calib.K, calib.D
    new_K, _ = cv2.getOptimalNewCameraMatrix(K, D, (w, h), alpha=0.0, newImgSize=(w, h))
    undist = cv2.undistort(img, K, D, None, new_K)
    return undist, new_K


def check_image_quality(
    img: np.ndarray,
    min_blur_var: float = 45.0,
    min_luma: float = 35.0,
    max_luma: float = 225.0,
    max_clip_frac: float = 0.18,
) -> ImageQualityReport:
    """Verify sharpness (Laplacian variance) and exposure bounds before measurement."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    mean_luma = float(gray.mean())
    clipped_low = float((gray <= 3).mean())
    clipped_high = float((gray >= 252).mean())

    reasons: list[str] = []
    if lap_var < min_blur_var:
        reasons.append(f"blurry image (Laplacian var {lap_var:.1f} < {min_blur_var:.1f})")
    if mean_luma < min_luma:
        reasons.append(f"underexposed (mean luma {mean_luma:.1f} < {min_luma:.1f})")
    elif mean_luma > max_luma:
        reasons.append(f"overexposed (mean luma {mean_luma:.1f} > {max_luma:.1f})")
    if clipped_low > max_clip_frac:
        reasons.append(f"excessive dark clipping ({clipped_low:.1%} > {max_clip_frac:.1%})")
    if clipped_high > max_clip_frac:
        reasons.append(f"excessive highlight clipping ({clipped_high:.1%} > {max_clip_frac:.1%})")

    return ImageQualityReport(
        passed=len(reasons) == 0,
        laplacian_var=round(lap_var, 2),
        mean_luma=round(mean_luma, 2),
        clipped_low_frac=round(clipped_low, 4),
        clipped_high_frac=round(clipped_high, 4),
        reasons=reasons,
    )
