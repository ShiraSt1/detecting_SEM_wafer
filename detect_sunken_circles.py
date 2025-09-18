#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
איתור 'עיגולים שקועים' (כהים) בלבד בעזרת OpenCV.
מייצא:
1) *_circles_frame.png  – מסגרת על התמונה
2) *_circles_filled.png – מילוי על התמונה
3) *_circles_mask.png   – מסכת שחור/לבן

תלויות: pip install opencv-python numpy
"""

import argparse
import os
import cv2 as cv
import numpy as np


# ---------- עזר ----------
def ensure_gray(img):
    return cv.cvtColor(img, cv.COLOR_BGR2GRAY) if img.ndim == 3 else img

def preprocess_gray(gray, clahe=False, blur_ksize=0):
    """קדם-עיבוד עדין. ברירת מחדל: בלי CLAHE ובלי blur (נבצע חיזוק ייעודי בהמשך)."""
    g = gray.copy()
    if clahe:
        c = cv.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        g = c.apply(g)
    if blur_ksize and blur_ksize >= 3 and blur_ksize % 2 == 1:
        g = cv.GaussianBlur(g, (blur_ksize, blur_ksize), 0)
    return g

def normalize_01(img):
    imgf = img.astype(np.float32)
    mn, mx = imgf.min(), imgf.max()
    if mx - mn < 1e-6:
        return np.zeros_like(imgf)
    return (imgf - mn) / (mx - mn)


# ---------- חיזוק שקועים (העיקר) ----------
def enhance_sunken(gray, r_pix, bg_sigma=21, dog_low=0.6, dog_high=1.2, median_ksize=3):
    """
    מחזק 'שקועים' כהים ברדיוס r_pix:
    1) הסרת רקע איטי (Gaussian רחב)
    2) Black-hat אליפטי ~ קוטר היעד
    3) DoG סביב r_pix (הופך את השקועים לבהירים)
    מחזיר תמונת uint8 בטווח 0..255.
    """
    g = gray.astype(np.float32)

    # (1) הסרת רקע איטי
    bg = cv.GaussianBlur(g, (0, 0), bg_sigma)
    flat = g - bg

    # (2) Black-hat לפי קוטר משוער
    k = max(3, 2 * int(round(r_pix)) * 2 + 1)   # ~ פי 2 מהקוטר, אי-זוגי
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (k, k))
    blackhat = cv.morphologyEx(flat, cv.MORPH_BLACKHAT, kernel)

    # (3) Difference of Gaussians ממוקד
    sig1 = max(0.8, r_pix * dog_low)
    sig2 = max(sig1 + 0.5, r_pix * dog_high)
    g1 = cv.GaussianBlur(blackhat, (0, 0), sig1)
    g2 = cv.GaussianBlur(blackhat, (0, 0), sig2)
    dog = g1 - g2  # עבור 'שקוע' כהה -> dog חיובי

    enh = (normalize_01(dog) * 255.0).astype(np.uint8)
    if median_ksize >= 3 and median_ksize % 2 == 1:
        enh = cv.medianBlur(enh, median_ksize)
    return enh


# ---------- Hough (אופציונלי על תמונת החיזוק) ----------
def detect_circles_hough(gray, dp=1.2, min_dist=24, param1=100, param2=18,
                         min_radius=4, max_radius=24):
    circles = cv.HoughCircles(gray, cv.HOUGH_GRADIENT,
                              dp=dp, minDist=min_dist,
                              param1=param1, param2=param2,
                              minRadius=min_radius, maxRadius=max_radius)
    if circles is None:
        return []
    circles = np.round(circles[0, :]).astype(int)
    return [(int(x), int(y), int(r)) for (x, y, r) in circles]


# ---------- Blob (נחפש בהיר כי השקועים ב-enh בהירים) ----------
def create_blob_detector_sunken(min_area=20.0, max_area=200.0,
                                min_circularity=0.82, min_inertia=0.25, min_convexity=0.75):
    params = cv.SimpleBlobDetector_Params()
    params.filterByArea = True
    params.minArea = float(min_area)
    params.maxArea = float(max_area)

    params.filterByCircularity = True
    params.minCircularity = float(min_circularity)

    params.filterByInertia = True
    params.minInertiaRatio = float(min_inertia)

    params.filterByConvexity = True
    params.minConvexity = float(min_convexity)

    params.filterByColor = True
    params.blobColor = 255  # בהיר ב-enh

    return cv.SimpleBlobDetector_create(params)

def detect_points_blobs(gray, detector):
    kps = detector.detect(gray)
    circles = []
    for kp in kps:
        x, y = kp.pt
        r = max(2, int(round(kp.size / 2.0)))
        circles.append((int(round(x)), int(round(y)), r))
    return circles


# ---------- בדיקת פולריות (לוודא שקוע) ----------
def keep_if_sunken(gray, x, y, r, ring=3, margin=2, delta=6):
    """
    True אם מרכז כהה מהטבעת/הרקע סביבו לפחות ב-delta (0..255).
    נעשית על התמונה המוקדמת (לא על enh) כדי לוודא פולריות אמיתית.
    """
    H, W = gray.shape
    rr = max(2, r)
    Y, X = np.ogrid[:H, :W]
    dist = np.sqrt((X - x) ** 2 + (Y - y) ** 2)

    center_mask = dist <= rr - 1
    ring_mask = (dist >= rr + margin) & (dist <= rr + margin + ring)
    if not center_mask.any() or not ring_mask.any():
        return False

    center_mean = gray[center_mask].mean()
    ring_mean = gray[ring_mask].mean()
    return (ring_mean - center_mean) >= delta


# ---------- ציור תוצרים ----------
def draw_outputs(img_bgr, circles_all, color_frame=(0, 255, 0), color_fill=(0, 0, 255)):
    H, W = img_bgr.shape[:2]
    frame_img = img_bgr.copy()
    fill_layer = np.zeros_like(img_bgr, dtype=np.uint8)
    mask_bw = np.zeros((H, W), dtype=np.uint8)

    for (x, y, r) in circles_all:
        cv.circle(frame_img, (x, y), r, color_frame, 2, cv.LINE_AA)
        cv.circle(mask_bw, (x, y), r, 255, -1, cv.LINE_AA)
        cv.circle(fill_layer, (x, y), r, color_fill, -1, cv.LINE_AA)

    filled_img = cv.addWeighted(img_bgr, 1.0, fill_layer, 0.55, 0.0)
    return frame_img, filled_img, mask_bw


# ---------- main ----------
def main():
    ap = argparse.ArgumentParser(
        description="איתור עיגולים שקועים בלבד (כהים) + חיזוק ממוקד-גודל ויצוא תוצרים")
    ap.add_argument("--image", "-i", required=True, help="נתיב לתמונה (png/jpg)")
    ap.add_argument("--outdir", default="outputs", help="תיקיית יצוא")

    # קדם-עיבוד בסיסי
    ap.add_argument("--no-clahe", action="store_true", help="כיבוי CLAHE")
    ap.add_argument("--blur", type=int, default=0, help="Gaussian blur (אי-זוגי; 0 לביטול)")

    # פרמטרי חיזוק
    ap.add_argument("--r-est", type=float, default=8.0, help="רדיוס משוער של העיגולים (בפיקסלים)")
    ap.add_argument("--bg-sigma", type=float, default=21.0, help="סטיית תקן להסרת רקע איטי")
    ap.add_argument("--dog-low", type=float, default=0.6, help="יחס סיגמא נמוך ל-DoG (x*r)")
    ap.add_argument("--dog-high", type=float, default=1.2, help="יחס סיגמא גבוה ל-DoG (x*r)")
    ap.add_argument("--median", type=int, default=3, help="Median blur על תמונת החיזוק (אי-זוגי; 0 לביטול)")

    # Blob (על תמונת החיזוק)
    ap.add_argument("--blob-min-circ", type=float, default=0.82, help="עגילות מינימלית")
    ap.add_argument("--blob-min-inertia", type=float, default=0.25, help="אינרציה מינימלית")
    ap.add_argument("--blob-min-convex", type=float, default=0.75, help="קמירות מינימלית")

    # Hough (אופציונלי על החיזוק)
    ap.add_argument("--use-hough", action="store_true", help="להוסיף גם Hough על תמונת החיזוק")
    ap.add_argument("--param1", type=float, default=100.0, help="Canny upper (ל-Hough על החיזוק)")
    ap.add_argument("--param2", type=float, default=18.0, help="סף הצבעה (ל-Hough על החיזוק)")

    # סינון פולריות סופי
    ap.add_argument("--ring", type=int, default=3, help="רוחב טבעת למדידת רקע")
    ap.add_argument("--margin", type=int, default=2, help="רווח בין העיגול לטבעת")
    ap.add_argument("--delta", type=float, default=6.0, help="פער מינ׳ בבהירות (רקע-מרכז)")

    args = ap.parse_args()

    # טעינה והכנה
    img = cv.imread(args.image)
    if img is None:
        raise SystemExit(f"לא הצלחתי לפתוח את התמונה: {args.image}")
    gray = ensure_gray(img)
    gray_p = preprocess_gray(gray, clahe=not args.no_clahe, blur_ksize=args.blur)

    # חיזוק שקועים
    enh = enhance_sunken(gray_p, r_pix=args.r_est,
                         bg_sigma=args.bg_sigma, dog_low=args.dog_low,
                         dog_high=args.dog_high, median_ksize=args.median)
    # cv.imwrite("debug_enh.png", enh)  # אופציונלי: לראות את החיזוק

    # Blob: טווחי שטח מחושבים מהערכה r_est
    min_area = float(np.pi * (args.r_est * 0.6)**2)
    max_area = float(np.pi * (args.r_est * 1.6)**2)
    blob_det = create_blob_detector_sunken(
        min_area=min_area, max_area=max_area,
        min_circularity=args.blob_min_circ,
        min_inertia=args.blob_min_inertia,
        min_convexity=args.blob_min_convex
    )
    circles_b = detect_points_blobs(enh, blob_det)

    # Hough (אופציונלי) על החיזוק
    circles_h = []
    if args.use_hough:
        circles_h = detect_circles_hough(
            enh, dp=1.2, min_dist=max(8, int(args.r_est*2.5)),
            param1=args.param1, param2=args.param2,
            min_radius=int(args.r_est*0.6), max_radius=int(args.r_est*1.6)
        )

    # איחוד ומיון כפולים (פשוט: לפי קרבה)
    candidates = circles_b + circles_h
    uniq = []
    for (x, y, r) in candidates:
        if all((x-x2)**2 + (y-y2)**2 > (min(r, r2))**2 for (x2, y2, r2) in uniq):
            uniq.append((x, y, r))

    # סינון פולריות על התמונה המוקדמת (מרכז כהה מהטבעת)
    sunken = [(x, y, r) for (x, y, r) in uniq
              if keep_if_sunken(gray_p, x, y, r,
                                ring=args.ring, margin=args.margin, delta=args.delta)]

    frame_img, filled_img, mask_bw = draw_outputs(
        img_bgr=img,
        circles_all=sunken,
        color_frame=(255,0,0),   # כחול (BGR)
        color_fill=(0,165,255)   # כתום (BGR)
)

    os.makedirs(args.outdir, exist_ok=True)
    base = os.path.splitext(os.path.basename(args.image))[0]
    cv.imwrite(os.path.join(args.outdir, f"{base}_circles_frame.png"), frame_img)
    cv.imwrite(os.path.join(args.outdir, f"{base}_circles_filled.png"), filled_img)
    cv.imwrite(os.path.join(args.outdir, f"{base}_circles_mask.png"), mask_bw)

    print("Saved to:", args.outdir)
    print("Detected sunken circles:", len(sunken))


if __name__ == "__main__":
    main()


#python detect_sunken_circles.py --image "C:\Users\shiri\Desktop\BootCamp\Applied_Materials\segmentation\images\your_image.jpg" --outdir outputs
#python detect_sunken_circles.py -i "C:\Users\shiri\Desktop\BootCamp\Applied_Materials\segmentation\images\your_image.jpg" --no-clahe --blur 0