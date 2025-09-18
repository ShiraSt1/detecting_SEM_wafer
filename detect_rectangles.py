#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
זיהוי מלבנים בתמונות SEM.
תכונות:
- פולריות: bright (מלבן בהיר) או dark (מלבן כהה).
- פדינג: מאפשר לזהות מלבנים שנחתכים בקצה הפריים.
- בינאריזציה דו-סקאלית (שני גדלי Closing).
- סינון פסים דקים (עובי קטן/יחס-צלעות עצום) + אופציה להסרה מורפולוגית עדינה.
- דרישות min-width/min-height בנוסף ל-min-area/min-thickness.
- אימות צורה (ארבע פינות ~90°) + אימות ניגודיות פנימית מול טבעת סביבתית.
- שליטה בצבעים ושקיפות; מצב DEBUG לשמירת שלבי ביניים.

דרישות: pip install opencv-python numpy
"""

import argparse
import os
import cv2 as cv
import numpy as np


# ---------- כלי עזר בסיסיים ----------
def ensure_gray(img):
    return cv.cvtColor(img, cv.COLOR_BGR2GRAY) if img.ndim == 3 else img

def parse_color(s: str):
    """'#RRGGBB' או 'R,G,B' -> BGR ל-OpenCV."""
    s = s.strip()
    if s.startswith("#") and len(s) == 7:
        r = int(s[1:3], 16); g = int(s[3:5], 16); b = int(s[5:7], 16)
        return (b, g, r)
    parts = [int(p) for p in s.split(",")]
    if len(parts) != 3:
        raise ValueError("צבע לא חוקי. השתמש/י ב-#RRGGBB או R,G,B")
    r, g, b = parts
    return (b, g, r)

def draw_outputs(img_bgr, rects, color_frame, color_fill, alpha):
    """ציור קווי מתאר, מילוי ומסכה. rects הם (cx,cy,w,h,angle) בקואורדינטות המקור."""
    H, W = img_bgr.shape[:2]
    frame = img_bgr.copy()
    fill_layer = np.zeros_like(img_bgr, np.uint8)
    mask = np.zeros((H, W), np.uint8)

    for (cx, cy, w, h, angle) in rects:
        if not np.isfinite([cx, cy, w, h, angle]).all() or w <= 1 or h <= 1:
            continue
        box = cv.boxPoints(((float(cx), float(cy)), (float(w), float(h)), float(angle)))
        cnt = np.array(box, dtype=np.int32).reshape((-1, 1, 2))
        cv.drawContours(frame, [cnt], 0, color_frame, 2, cv.LINE_AA)
        cv.fillPoly(fill_layer, [cnt], color_fill, lineType=cv.LINE_AA)
        cv.fillPoly(mask, [cnt], 255, lineType=cv.LINE_AA)

    filled = cv.addWeighted(img_bgr, 1.0, fill_layer, float(alpha), 0.0)
    return frame, filled, mask


# ---------- קדם-עיבוד ----------
def pad_image(gray, pad=30):
    """פדינג שחור מסביב – עוזר לזהות מלבנים שנחתכים בקצה."""
    gpad = cv.copyMakeBorder(gray, pad, pad, pad, pad, cv.BORDER_CONSTANT, value=0)
    return gpad, pad

def remove_slow_background(gray, sigma=21):
    """הסרת רקע איטי (גרדיאנטים/פסים רחבים) בעזרת Gaussian רחב."""
    g = gray.astype(np.float32)
    bg = cv.GaussianBlur(g, (0, 0), sigmaX=sigma, sigmaY=sigma)
    flat = cv.normalize(g - bg, None, 0, 255, cv.NORM_MINMAX).astype(np.uint8)
    return flat

def binarize_multiscale(flat, open_ksize=3, close_ksizes=(9, 13), invert=False):
    """Otsu + Opening קטן + שני Closing שונים; מחזיר רשימת מסכות."""
    thresh_type = cv.THRESH_BINARY_INV if invert else cv.THRESH_BINARY
    _, base = cv.threshold(flat, 0, 255, thresh_type + cv.THRESH_OTSU)
    if open_ksize > 0:
        se = cv.getStructuringElement(cv.MORPH_RECT, (open_ksize, open_ksize))
        base = cv.morphologyEx(base, cv.MORPH_OPEN, se)
    outs = []
    for ck in close_ksizes:
        if ck > 0:
            se = cv.getStructuringElement(cv.MORPH_RECT, (ck, ck))
            outs.append(cv.morphologyEx(base, cv.MORPH_CLOSE, se))
        else:
            outs.append(base.copy())
    return outs

def remove_thin_horizontal_lines(bw, line_len=100, line_thick=3, dilate=0):
    """הסרת קווים אופקיים דקים (Opening אופקי עדין)."""
    k_open = cv.getStructuringElement(cv.MORPH_RECT, (int(line_len), int(line_thick)))
    lines = cv.morphologyEx(bw, cv.MORPH_OPEN, k_open)
    if dilate > 0:
        k_d = cv.getStructuringElement(cv.MORPH_RECT, (int(dilate), int(dilate)))
        lines = cv.dilate(lines, k_d)
    return cv.bitwise_and(bw, cv.bitwise_not(lines))


# ---------- עזר לזיהוי ----------
def touches_edge(stats_bbox, H, W):
    x, y, w, h = stats_bbox
    eps = 1
    return (y <= eps, (y + h) >= (H - 1 - eps), x <= eps, (x + w) >= (W - 1 - eps))

def valid_edge_rule(t, b, l, r):
    """מותר לגעת ב-0/1/2 גבולות, אך לא בשתי שפות נגדיות יחד."""
    if (t and b) or (l and r): return False
    return True

def is_thin_long_stripe(w, h, W, max_thick_px, min_len_frac, ar_for_sure_stripe):
    """פס דק: עובי קטן מהסף + אורך יחסי גדול, או יחס-צלעות קיצוני."""
    thickness = min(w, h)
    length = max(w, h)
    aspect = length / max(1.0, thickness)
    return (thickness <= max_thick_px and length >= W * min_len_frac) or (aspect >= ar_for_sure_stripe)

def is_rect_like(cnt, angle_tol=20):
    """ארבע פינות עם זוויות קרובות ל-90° (בקירוב פוליגון)."""
    peri = cv.arcLength(cnt, True)
    approx = cv.approxPolyDP(cnt, 0.02 * peri, True)
    if len(approx) != 4:
        return False
    pts = approx.reshape(-1, 2)
    def ang(a, b, c):
        ba = a - b; bc = c - b
        cosang = np.dot(ba, bc) / (np.linalg.norm(ba)*np.linalg.norm(bc) + 1e-6)
        return np.degrees(np.arccos(np.clip(cosang, -1, 1)))
    angs = [ang(pts[(i-1)%4], pts[i], pts[(i+1)%4]) for i in range(4)]
    return all(abs(a - 90) <= angle_tol for a in angs)

def keep_if_polarity_rect(gray_flat, rect, polarity="dark", ring=6, margin=3, delta=8):
    """
    אמת פנימי: לפי פולריות.
    - bright: פנים בהיר מהטבעת לפחות ב-delta
    - dark:   פנים כהה מהטבעת לפחות ב-delta
    """
    (cx, cy, w, h, ang) = rect
    H, W = gray_flat.shape
    box = cv.boxPoints(((float(cx), float(cy)), (float(w), float(h)), float(ang)))
    inner = np.zeros((H, W), np.uint8)
    cv.fillPoly(inner, [np.int32(box)], 255)

    k_outer  = cv.getStructuringElement(cv.MORPH_RECT, (max(3, ring),   max(3, ring)))
    k_margin = cv.getStructuringElement(cv.MORPH_RECT, (max(3, margin), max(3, margin)))
    outer = cv.dilate(inner, k_outer)
    inner_m = cv.dilate(inner, k_margin)
    ring_mask = cv.subtract(outer, inner_m)

    if not (inner>0).any() or not (ring_mask>0).any(): 
        return False
    inner_mean = float(gray_flat[inner>0].mean())
    ring_mean  = float(gray_flat[ring_mask>0].mean())
    diff = inner_mean - ring_mean
    return (diff >= delta) if polarity == "bright" else (diff <= -delta)


# ---------- זיהוי מלבנים ----------
def detect_rectangles(gray,
                      # קדם-עיבוד
                      bg_sigma=21,
                      open_ksize=3,
                      close_ksize=9,
                      close_ksize2=None,          # אם None -> close_ksize+4
                      polarity="dark",            # 'bright' או 'dark'
                      use_line_removal=False,     # הדלק רק אם יש פסים מציקים
                      rm_line_len=100,
                      rm_line_thick=3,
                      rm_line_dilate=0,
                      # מסננים גיאומטריים
                      min_area=700,
                      min_thickness=10,
                      max_aspect_ratio=12.0,
                      rectangularity_min=0.75,
                      min_width=40,
                      min_height=12,
                      # פס דק – סף נוסף
                      stripe_thick_max=8,
                      stripe_len_frac=0.65,
                      stripe_ar_hard=20.0,
                      # אימות צורה/ניגודיות
                      angle_tol=20,
                      ring=6, margin=3, delta=10,
                      # DEBUG
                      debug=False, debug_dir="outputs",
                      # פדינג
                      pad_px=30):
    """
    מחזיר מלבנים כ-(cx, cy, w, h, angle) בקואורדינטות המקור.
    """
    # פדינג
    gpad, off = pad_image(gray, pad=pad_px)

    # הסרת רקע + בינאריזציה דו-סקאלית עם פולריות
    flat = remove_slow_background(gpad, sigma=bg_sigma)
    if close_ksize2 is None:
        close_ksize2 = max(7, close_ksize + 4)
    invert_binary = (polarity == "dark")
    bws = binarize_multiscale(flat, open_ksize=open_ksize,
                              close_ksizes=(close_ksize, close_ksize2),
                              invert=invert_binary)

    if debug:
        os.makedirs(debug_dir, exist_ok=True)
        cv.imwrite(os.path.join(debug_dir, "debug_flat.png"), flat)

    all_rects = []
    H, W = gpad.shape

    for idx, bw0 in enumerate(bws):
        bw = (remove_thin_horizontal_lines(bw0, rm_line_len, rm_line_thick, rm_line_dilate)
              if use_line_removal else bw0)

        if debug:
            cv.imwrite(os.path.join(debug_dir, f"debug_bw{idx}_raw.png"), bw0)
            cv.imwrite(os.path.join(debug_dir, f"debug_bw{idx}_nolines.png"), bw)

        num, labels, stats, _ = cv.connectedComponentsWithStats(bw, connectivity=8)

        for i in range(1, num):
            x, y, w, h, area = stats[i, 0], stats[i, 1], stats[i, 2], stats[i, 3], stats[i, 4]
            if area < min_area:
                continue

            # פס דק? דחה
            if is_thin_long_stripe(w, h, W, stripe_thick_max, stripe_len_frac, stripe_ar_hard):
                continue

            comp = (labels == i).astype(np.uint8) * 255
            cnts, _ = cv.findContours(comp, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
            if not cnts:
                continue
            cnt = max(cnts, key=cv.contourArea)

            # צורה: ארבע פינות ~90°
            if not is_rect_like(cnt, angle_tol=angle_tol):
                continue

            (cx, cy), (rw, rh), ang = cv.minAreaRect(cnt)
            if not np.isfinite([cx, cy, rw, rh, ang]).all() or rw <= 1 or rh <= 1:
                continue

            # גאומטריה
            thickness = min(rw, rh)
            length = max(rw, rh)
            aspect = length / max(1.0, thickness)
            width = length; height = thickness
            if thickness < min_thickness:    # מסנן פסים דקים
                continue
            if aspect > max_aspect_ratio:    # רצועות ארוכות מדי
                continue
            if width < min_width or height < min_height:
                continue

            # מלבניות (מילוי יחסית ל- minAreaRect)
            rect_area = rw * rh
            if rect_area <= 0:
                continue
            rectangularity = float(area) / float(rect_area)
            if rectangularity < rectangularity_min:
                continue

            # כלל גבולות
            t, b, l, r = touches_edge((x, y, w, h), H, W)
            if not valid_edge_rule(t, b, l, r):
                continue

            # אימות ניגודיות לפי פולריות
            rect_pad = (cx, cy, rw, rh, ang)
            if not keep_if_polarity_rect(flat, rect_pad, polarity=polarity, ring=ring, margin=margin, delta=delta):
                continue

            # המרה מהפדינג חזרה למקור
            all_rects.append((int(round(cx - off)), int(round(cy - off)),
                              float(rw), float(rh), float(ang)))

    # מיזוג כפולים (לפי מרחק מרכזים)
    rects = []
    for (cx, cy, w, h, a) in all_rects:
        if all((cx - cx2)**2 + (cy - cy2)**2 > (min(w, h) + min(w2, h2))**2
               for (cx2, cy2, w2, h2, a2) in rects):
            rects.append((cx, cy, w, h, a))

    return rects


# ---------- main ----------
def main():
    ap = argparse.ArgumentParser(description="זיהוי מלבנים (SEM) עם פולריות, פדינג ובינאריזציה דו-סקאלית")
    ap.add_argument("--image", "-i", required=True, help="נתיב לתמונה (png/jpg)")
    ap.add_argument("--outdir", default="outputs", help="תיקיית יצוא")

    # קדם-עיבוד
    ap.add_argument("--bg-sigma", type=float, default=21.0, help="Gaussian σ להסרת רקע איטי")
    ap.add_argument("--open", type=int, default=3, help="Opening ksize להסרת רעש קטן (0 לביטול)")
    ap.add_argument("--close", type=int, default=9, help="Closing ksize ראשון")
    ap.add_argument("--close2", type=int, default=0, help="Closing ksize שני (0=close+4)")
    ap.add_argument("--polarity", choices=["bright","dark"], default="dark",
                    help="bright=מלבן בהיר, dark=מלבן כהה (מומלץ אצלך)")

    # הסרת קווים דקים (אופציונלי)
    ap.add_argument("--use-line-removal", action="store_true", help="להפעיל הסרת קווים אופקיים דקים")
    ap.add_argument("--rm-line-len", type=int, default=100, help="אורך מינ׳ לקו להסרה (פיקסלים)")
    ap.add_argument("--rm-line-thick", type=int, default=3, help="עובי קו להסרה")
    ap.add_argument("--rm-line-dilate", type=int, default=0, help="דילול אחרי Opening (0..3)")

    # סינון/הפרדה מלבנים מפסים
    ap.add_argument("--min-area", type=int, default=700, help="שטח מינימלי למלבן (פיקסלים)")
    ap.add_argument("--min-thickness", type=int, default=10, help="עובי מינימלי (פיקסלים)")
    ap.add_argument("--max-ar", type=float, default=12.0, help="יחס צלעות מקסימלי (למלבנים ארוכים)")
    ap.add_argument("--rect-min", type=float, default=0.75, help="מלבניות מינימלית area/rect_area")
    ap.add_argument("--min-width", type=int, default=40, help="רוחב מינימלי למלבן (פיקסלים)")
    ap.add_argument("--min-height", type=int, default=12, help="גובה מינימלי למלבן (פיקסלים)")

    # פס דק – ספים נוספים
    ap.add_argument("--stripe-thick-max", type=int, default=8, help="עובי מרבי כדי להיחשב 'פס'")
    ap.add_argument("--stripe-len-frac", type=float, default=0.65, help="אורך מינ׳ כאחוז מרוחב הפריים כדי להיחשב 'פס'")
    ap.add_argument("--stripe-ar-hard", type=float, default=20.0, help="יחס צלעות שבו זה בוודאות פס")

    # אימות צורה/ניגודיות
    ap.add_argument("--angle-tol", type=int, default=20, help="סטיית זווית מ-90° בארבע הפינות")
    ap.add_argument("--ring", type=int, default=6, help="עובי טבעת לניגודיות")
    ap.add_argument("--margin", type=int, default=3, help="רווח בין המלבן לטבעת")
    ap.add_argument("--delta", type=int, default=10, help="פער בהירות מינ׳ (פנים-טבעת)")

    # DEBUG + פדינג
    ap.add_argument("--debug", action="store_true", help="שמירת debug_flat ו-debug_bw* לניתוח ביניים")
    ap.add_argument("--pad-px", type=int, default=30, help="פדינג שחור סביב התמונה (פיקסלים)")

    # צבעים ושקיפות
    ap.add_argument("--frame-color", default="#FFFFFF", help="צבע מסגרת (#RRGGBB או R,G,B)")
    ap.add_argument("--fill-color",  default="#6EB5FF", help="צבע מילוי (#RRGGBB או R,G,B)")
    ap.add_argument("--alpha", type=float, default=0.85, help="שקיפות מילוי (0..1)")

    args = ap.parse_args()

    img = cv.imread(args.image)
    if img is None:
        raise SystemExit(f"לא הצלחתי לפתוח את התמונה: {args.image}")
    gray = ensure_gray(img)

    close2 = None if args.close2 == 0 else args.close2
    rects = detect_rectangles(
        gray,
        bg_sigma=args.bg_sigma,
        open_ksize=args.open,
        close_ksize=args.close,
        close_ksize2=close2,
        polarity=args.polarity,
        use_line_removal=args.use_line_removal,
        rm_line_len=args.rm_line_len,
        rm_line_thick=args.rm_line_thick,
        rm_line_dilate=args.rm_line_dilate,
        min_area=args.min_area,
        min_thickness=args.min_thickness,
        max_aspect_ratio=args.max_ar,
        rectangularity_min=args.rect_min,
        min_width=args.min_width,
        min_height=args.min_height,
        stripe_thick_max=args.stripe_thick_max,
        stripe_len_frac=args.stripe_len_frac,
        stripe_ar_hard=args.stripe_ar_hard,
        angle_tol=args.angle_tol,
        ring=args.ring, margin=args.margin, delta=args.delta,
        debug=args.debug, debug_dir=args.outdir,
        pad_px=args.pad_px
    )

    frame_color = parse_color(args.frame_color)
    fill_color  = parse_color(args.fill_color)
    frame_img, filled_img, mask_bw = draw_outputs(img, rects, frame_color, fill_color, args.alpha)

    os.makedirs(args.outdir, exist_ok=True)
    base = os.path.splitext(os.path.basename(args.image))[0]
    cv.imwrite(os.path.join(args.outdir, f"{base}_rects_frame.png"), frame_img)
    cv.imwrite(os.path.join(args.outdir, f"{base}_rects_filled.png"), filled_img)
    cv.imwrite(os.path.join(args.outdir, f"{base}_rects_mask.png"), mask_bw)

    print(f"Rectangles detected: {len(rects)}")
    print("Saved to:", args.outdir)


if __name__ == "__main__":
    main()


# python detect_rectangles.py -i "images\your_image.jpg" --outdir outputs --polarity dark --pad-px 40 --open 3 --close 11 --close2 18 --min-area 400 --min-thickness 12 --min-width 30 --min-height 10 --max-ar 14 --rect-min 0.65 --angle-tol 25 --delta 6

# python detect_rectangles.py -i "images\your_image.jpg" --outdir outputs --polarity dark --pad-px 40 --open 3 --close 13 --close2 19 --min-area 800 --min-thickness 12 --min-width 60 --min-height 12 --max-ar 20 --rect-min 0.68 --angle-tol 30 --delta 6 --stripe-thick-max 6 --stripe-len-frac 0.75 --stripe-ar-hard 22 --debug

# python detect_rectangles.py -i images/your_image.jpg --outdir outputs --polarity dark --pad-px 40 --open 3 --close 13 --close2 19 --min-area 800 --min-thickness 12 --min-width 60 --min-height 12 --max-ar 20 --rect-min 0.68 --angle-tol 30 --delta 6 --use-line-removal --rm-line-len 90 --rm-line-thick 2 --rm-line-dilate 0 --stripe-thick-max 6 --stripe-len-frac 0.75 --stripe-ar-hard 22 --debug
