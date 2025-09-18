#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
איתור עיגולים ונקודות עם OpenCV (ללא כיתובים), ויצוא 3 תוצרים:
1) *_circles_frame.png  – מסגרת/קווי מתאר על גבי המקור
2) *_circles_filled.png – מילוי צבעוני על גבי המקור
3) *_circles_mask.png   – מסכה שחור-לבן (עיגולים/נקודות=לבן, רקע=שחור)

זיהוי "עיגולים": HoughCircles
זיהוי "נקודות": SimpleBlobDetector עם סינון לפי שטח/עגילות

שימוש לדוגמה (Windows/PowerShell):
python opencv_circles_points.py --image "C:\\path\\to\\image.jpg" --outdir outputs ^
  --min-radius 6 --max-radius 120 --blob-min-area 6 --blob-max-area 200
"""

import argparse
import os
import cv2 as cv
import numpy as np

def ensure_gray(img):
    return cv.cvtColor(img, cv.COLOR_BGR2GRAY) if img.ndim == 3 else img

def preprocess_gray(gray, clahe=True, blur_ksize=5):
    g = gray.copy()
    if clahe:
        c = cv.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        g = c.apply(g)
    if blur_ksize and blur_ksize >= 3 and blur_ksize % 2 == 1:
        g = cv.GaussianBlur(g, (blur_ksize, blur_ksize), 0)
    return g

def detect_circles_hough(gray,
                         dp=1.2,
                         min_dist=15,
                         param1=120,
                         param2=20,
                         min_radius=6,
                         max_radius=0):
    circles = cv.HoughCircles(gray, cv.HOUGH_GRADIENT, dp=dp, minDist=min_dist,
                              param1=param1, param2=param2,
                              minRadius=min_radius, maxRadius=max_radius)
    if circles is None:
        return []
    circles = np.round(circles[0, :]).astype(int)  # (x,y,r)
    return [(int(x), int(y), int(r)) for (x, y, r) in circles]

def create_blob_detector(min_area=6.0, max_area=200.0,
                         min_circularity=0.6, min_inertia=0.2, min_convexity=0.6):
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

    params.filterByColor = False  # לא מחייב צבע ספציפי במסכה בינארית
    detector = cv.SimpleBlobDetector_create(params)
    return detector

def detect_points_blobs(gray, detector):
    # אפשר להריץ על גרסה מעט מוחלקת כדי לייצב רעש
    kps = detector.detect(gray)
    # כל נקודת blob נטפל כ"עיגול קטן": (x,y,r) עם רדיוס לפי sqrt(area/pi)
    circles = []
    for kp in kps:
        x, y = kp.pt
        area = kp.size * kp.size / 4.0 * np.pi / np.pi  # גס; נעדיף אומדן רדיוס מ-size
        r = max(2, int(round(kp.size / 2.0)))
        circles.append((int(round(x)), int(round(y)), r))
    return circles

def draw_outputs(img_bgr, circles_all, color_frame=(0,255,0), color_fill=(0,0,255)):
    """
    יוצר:
      - frame_img: ציור קווי מתאר של כל מעגל/נקודה על המקור
      - filled_img: מילוי צבעוני של המעגלים/נקודות על המקור (overlay)
      - mask_bw: מסכה בינארית (255 בעיגולים/נקודות, 0 רקע)
    """
    H, W = img_bgr.shape[:2]
    frame_img = img_bgr.copy()
    fill_layer = np.zeros_like(img_bgr, dtype=np.uint8)
    mask_bw = np.zeros((H, W), dtype=np.uint8)

    for (x, y, r) in circles_all:
        # קווי מתאר (מסגרת)
        cv.circle(frame_img, (x, y), r, color_frame, thickness=2, lineType=cv.LINE_AA)
        # מילוי למסכה
        cv.circle(mask_bw, (x, y), r, 255, thickness=-1, lineType=cv.LINE_AA)
        # שכבת מילוי צבעונית
        cv.circle(fill_layer, (x, y), r, color_fill, thickness=-1, lineType=cv.LINE_AA)

    # יצירת אוברליי למילוי
    filled_img = cv.addWeighted(img_bgr, 1.0, fill_layer, 0.55, 0.0)
    return frame_img, filled_img, mask_bw

def main():
    ap = argparse.ArgumentParser(description="איתור עיגולים ונקודות ויצוא תוצרים (מסגרת/מילוי/מסכה)") 
    ap.add_argument("--image", "-i", required=True, help="נתיב לתמונה (png/jpg)") 
    ap.add_argument("--outdir", default="outputs", help="תיקיית יצוא") # קדם-עיבוד 
    ap.add_argument("--no-clahe", action="store_true", help="כיבוי CLAHE") 
    ap.add_argument("--blur", type=int, default=5, help="גודל Gauss blur (אי-זוגי; 0 לביטול)") 
    # פרמטרי HoughCircles 
    ap.add_argument("--dp", type=float, default=1.2, help="יחס רזולוציה ל-Hough") 
    ap.add_argument("--min-dist", type=float, default=40.0, help="מרחק מינימלי בין מרכזי עיגולים") 
    ap.add_argument("--param1", type=float, default=180.0, help="Canny upper threshold") 
    ap.add_argument("--param2", type=float, default=90.0, help="סף מציאת מרכז (גבוה=פחות תגליות)") 
    ap.add_argument("--min-radius", type=int, default= 8, help="רדיוס מינימלי") 
    ap.add_argument("--max-radius", type=int, default=24, help="רדיוס מקסימלי (0=ללא הגבלה)") 
    # פרמטרי Blob (נקודות קטנות) 
    ap.add_argument("--blob-min-area", type=float, default=20.0, help="שטח מינימלי ל-blob") 
    ap.add_argument("--blob-max-area", type=float, default=200.0, help="שטח מקסימלי ל-blob") 
    ap.add_argument("--blob-min-circ", type=float, default=0.85, help="עגילות מינימלית") 
    ap.add_argument("--blob-min-inertia", type=float, default=0.2, help="אינרציה מינימלית") 
    ap.add_argument("--blob-min-convex", type=float, default=0.6, help="קמירות מינימלית")
    args = ap.parse_args()

    img = cv.imread(args.image)
    if img is None:
        raise SystemExit(f"לא הצלחתי לפתוח את התמונה: {args.image}")

    gray = ensure_gray(img)
    gray_p = preprocess_gray(gray, clahe=not args.no_clahe, blur_ksize=args.blur)

    # עיגולים (גדולים/בינוניים)
    circles_h = detect_circles_hough(
        gray_p,
        dp=args.dp,
        min_dist=args.min_dist,
        param1=args.param1,
        param2=args.param2,
        min_radius=args.min_radius,
        max_radius=args.max_radius
    )

    # נקודות/עיגולים קטנים (blobs)
    blob_det = create_blob_detector(
        min_area=args.blob_min_area,
        max_area=args.blob_max_area,
        min_circularity=args.blob_min_circ,
        min_inertia=args.blob_min_inertia,
        min_convexity=args.blob_min_convex
    )
    circles_b = detect_points_blobs(gray_p, blob_det)

    # איחוד התגליות (אפשר לסנן כפילויות אם צריך; נשאיר פשוט)
    circles_all = circles_h + circles_b

    frame_img, filled_img, mask_bw = draw_outputs(
        img_bgr=img,
        circles_all=circles_all,
        color_frame=(0, 255, 0),   # מסגרת ירוקה
        color_fill=(0, 0, 255)     # מילוי אדום
    )

    os.makedirs(args.outdir, exist_ok=True)
    base = os.path.splitext(os.path.basename(args.image))[0]
    p_frame = os.path.join(args.outdir, f"{base}_circles_frame.png")
    p_filled = os.path.join(args.outdir, f"{base}_circles_filled.png")
    p_mask = os.path.join(args.outdir, f"{base}_circles_mask.png")

    cv.imwrite(p_frame, frame_img)
    cv.imwrite(p_filled, filled_img)
    cv.imwrite(p_mask, mask_bw)

    print("Saved:")
    print(" ", p_frame)
    print(" ", p_filled)
    print(" ", p_mask)
    print(f"Detected circles/points: {len(circles_all)}")

if __name__ == "__main__":
    main()

# python detect_circles.py --image "C:\Users\shiri\Desktop\BootCamp\Applied_Materials\segmentation\images\your_image.jpg" --outdir outputs --min-radius 6 --max-radius 120 --blob-min-area 20 --blob-max-area 200
