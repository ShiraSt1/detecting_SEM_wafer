#111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111
# #!/usr/bin/env python3
# # -*- coding: utf-8 -*-
# """
# כלי עיבוד תמונה עם OpenCV:
# 1) קלאסטרינג (K-Means) כדי לבצע קוונטיזציית צבעים ולייצר מפת סגמנטציה לפי צבע.
# 2) סגמנטציית אובייקטים בשיטת Watershed (ללא מודלים), כולל מסיכות, קונטורים ותיבות תוחמות.
# 3) שמירת תוצרים לקבצים.

# תלויות: opencv-python, numpy
# pip install opencv-python numpy
# """
# import argparse
# import os
# import cv2 as cv
# import numpy as np
# from datetime import datetime

# def kmeans_color_segmentation(img_bgr, k=5, attempts=10):
#     """
#     קלאסטרינג על מרחב Lab (לרוב יציב יותר מצבעי BGR)
#     מחזיר:
#       - label_map בגודל (H,W) עם מספר אשכול לכל פיקסל
#       - quantized_img: תמונה "מקוונטת" לפי מרכזי האשכולות ב-Lab, מוחזרת ל-BGR
#     """
#     img_lab = cv.cvtColor(img_bgr, cv.COLOR_BGR2LAB)
#     h, w = img_lab.shape[:2]
#     data = img_lab.reshape((-1, 3)).astype(np.float32)

#     criteria = (cv.TERM_CRITERIA_EPS + cv.TERM_CRITERIA_MAX_ITER, 50, 0.2)
#     compactness, labels, centers = cv.kmeans(data, k, None, criteria, attempts, cv.KMEANS_PP_CENTERS)
#     labels = labels.reshape((h, w))
#     centers = centers.astype(np.uint8)

#     # בניית תמונה מקוונטת לפי מרכזי האשכולות
#     quant_lab = centers[labels]
#     quant_bgr = cv.cvtColor(quant_lab, cv.COLOR_LAB2BGR)

#     return labels, quant_bgr

# def colorize_labels(label_map):
#     """
#     צביעה אקראית של כל אשכול לצורך ויזואליזציה נוחה.
#     """
#     h, w = label_map.shape[:2]
#     unique = np.unique(label_map)
#     lut = np.zeros((unique.max()+1, 3), dtype=np.uint8)
#     rng = np.random.default_rng(42)
#     for u in unique:
#         lut[u] = rng.integers(0, 255, size=3, dtype=np.uint8)
#     color = lut[label_map]
#     return color

# def watershed_object_segmentation(img_bgr):
#     """
#     סגמנטציה של אובייקטים באמצעות Watershed:
#     - המרה לגווני אפור והחלקה
#     - סף (אוטסו) ליצירת בינריזציה
#     - ניקוי רעשים מורפולוגי
#     - Distance Transform ליצירת "גרעינים" (sure foreground)
#     - markers + watershed
#     מחזיר:
#       - markers אחרי Watershed (מספר לכל אובייקט; -1 הם הגבולות)
#       - mask בינארית (האיחוד של כל האובייקטים)
#     """
#     gray = cv.cvtColor(img_bgr, cv.COLOR_BGR2GRAY)
#     gray = cv.medianBlur(gray, 5)

#     # סף אוטומטי (ייתכן שתצטרך לשחק עם invert=True/False בהתאם לתמונות)
#     _, thresh = cv.threshold(gray, 0, 255, cv.THRESH_BINARY + cv.THRESH_OTSU)
#     # נוודא שה"אובייקטים" לבנים עבור distance transform (אם הרקע יצא לבן נהפוך)
#     white_ratio = (thresh == 255).mean()
#     if white_ratio > 0.5:
#         thresh = cv.bitwise_not(thresh)

#     # ניקוי רעשים
#     kernel = np.ones((3,3), np.uint8)
#     opening = cv.morphologyEx(thresh, cv.MORPH_OPEN, kernel, iterations=2)

#     # רקע בטוח
#     sure_bg = cv.dilate(opening, kernel, iterations=3)

#     # קדמה בטוחה (גרעינים)
#     dist = cv.distanceTransform(opening, cv.DIST_L2, 3)
#     # סף יחסי מהשיא (0.4 עובד לא רע בהרבה מקרים; ניתן לכוונן בפרמטר)
#     _, sure_fg = cv.threshold((dist / dist.max() * 255).astype(np.uint8), 0, 255, cv.THRESH_BINARY + cv.THRESH_OTSU)

#     # אזור לא בטוח
#     unknown = cv.subtract(sure_bg, sure_fg)

#     # מרקרים
#     num_labels, markers = cv.connectedComponents(sure_fg)
#     # נגדיל ב-1 כדי שהרקע יהיה 1..N והלא ידוע 0
#     markers = markers + 1
#     markers[unknown == 255] = 0

#     markers = cv.watershed(img_bgr, markers)

#     # מסכה בינארית של כל האזורים החיוביים (מלבד רקע וגבולות)
#     mask = (markers > 1).astype(np.uint8) * 255
#     return markers, mask

# def draw_instances(img_bgr, markers):
#     """
#     ציור קונטורים ותיבות תוחמות לכל אובייקט שה- watershed זיהה (מספרי מרקר >1).
#     מחזיר תמונה עם קונטורים + רשימת תיבות תוחמות [(id, x,y,w,h), ...]
#     """
#     vis = img_bgr.copy()
#     ids = np.unique(markers)
#     boxes = []
#     for mid in ids:
#         if mid <= 1:  # 0=unknown קודם ל-WS, 1=רקע אחרי העתקה, -1=גבולות; בפועל אחרי watershed: רקע הוא 1, גבולות -1
#             continue
#         mask = (markers == mid).astype(np.uint8) * 255
#         cnts, _ = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
#         if not cnts:
#             continue
#         # קונטור הגדול ביותר לכל מזהה
#         c = max(cnts, key=cv.contourArea)
#         area = cv.contourArea(c)
#         if area < 50:  # לסנן שאריות קטנות מאוד
#             continue
#         x, y, w, h = cv.boundingRect(c)
#         boxes.append((int(mid), int(x), int(y), int(w), int(h)))
#         cv.rectangle(vis, (x, y), (x+w, y+h), (0, 255, 0), 2)
#         cv.drawContours(vis, [c], -1, (255, 0, 0), 2)
#         cv.putText(vis, f"id:{mid}", (x, y-5), cv.FONT_HERSHEY_SIMPLEX, 0.5, (36,255,12), 1, cv.LINE_AA)
#     return vis, boxes

# def overlay_mask(img_bgr, mask, alpha=0.5):
#     """
#     אוברליי שקוף של מסיכת אובייקטים על התמונה המקורית.
#     """
#     color = np.zeros_like(img_bgr)
#     color[:, :] = (0, 0, 255)  # אדום לאובייקטים
#     mask3 = cv.cvtColor(mask, cv.COLOR_GRAY2BGR)
#     blended = cv.addWeighted(img_bgr, 1.0, (color & mask3), alpha, 0)
#     return blended

# def save_outputs(out_dir, base, **images):
#     os.makedirs(out_dir, exist_ok=True)
#     saved = {}
#     for name, img in images.items():
#         path = os.path.join(out_dir, f"{base}_{name}.png")
#         cv.imwrite(path, img)
#         saved[name] = path
#     return saved

# def main():
#     parser = argparse.ArgumentParser(description="קלאסטרינג + סגמנטציית אובייקטים עם OpenCV (KMeans + Watershed)")
#     parser.add_argument("--image", "-i", required=True, help="נתיב לתמונה קלט (jpg/png וכו')")
#     parser.add_argument("--k", type=int, default=5, help="מספר אשכולות ל-KMeans (ברירת מחדל: 5)")
#     parser.add_argument("--outdir", default="outputs", help="תיקיית יצוא (ברירת מחדל: outputs)")
#     args = parser.parse_args()

#     img = cv.imread(args.image)
#     if img is None:
#         raise SystemExit(f"לא הצלחתי לקרוא את התמונה: {args.image}")

#     # --- שלב 1: קלאסטרינג צבעוני ---
#     label_map, quant_bgr = kmeans_color_segmentation(img, k=args.k)
#     label_viz = colorize_labels(label_map).astype(np.uint8)

#     # --- שלב 2: סגמנטציית אובייקטים ---
#     markers, obj_mask = watershed_object_segmentation(img)
#     instances_vis, boxes = draw_instances(img, markers)
#     overlay = overlay_mask(img, obj_mask, alpha=0.5)

#     # --- מיזוג נוסף: הדגשת גבולות ה-Watershed על התמונה ---
#     borders = (markers == -1).astype(np.uint8) * 255
#     borders_bgr = cv.cvtColor(borders, cv.COLOR_GRAY2BGR)
#     borders_overlay = cv.addWeighted(img, 1.0, borders_bgr, 0.7, 0)

#     # שמירה
#     stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
#     base = f"seg_{stamp}"

#     saved = save_outputs(
#         args.outdir, base,
#         input=img,
#         kmeans_quantized=quant_bgr,
#         kmeans_labels_viz=label_viz,
#         watershed_mask=obj_mask,
#         watershed_instances=instances_vis,
#         watershed_overlay=overlay,
#         watershed_borders=borders_overlay,
#     )

#     # הדפסת קופסאות
#     print("Bounding boxes (id, x, y, w, h):")
#     for b in boxes:
#         print(b)

#     print("\nקבצים נשמרו:")
#     for k, v in saved.items():
#         print(f"{k}: {v}")

# if __name__ == "__main__":
#     main()


#22222222222222222222222222222222222222222222222222222222222222222222222222222222222222222222222222222
# #!/usr/bin/env python3
# # -*- coding: utf-8 -*-
# """
# סגמנטציה מדויקת לאובייקטים מחוברים/צמודים (ללא מודלים) עם OpenCV.

# השיטה:
# 1) CLAHE לחיזוק ניגודיות + Gaussian blur קל להסרת רעש.
# 2) בינריזציה אדפטיבית (Gaussian) עם היפוך, כך שהאובייקטים יהיו לבנים.
# 3) ניקוי מורפולוגי + הרחבות לצורך רקע בטוח.
# 4) Distance Transform ליצירת קדמה בטוחה (markers) + Watershed.
# 5) Post-processing: סינון רכיבים קטנים, אופציה למיזוג אזורים קרובים.
# 6) יצוא: מסכה, אוברליי, קונטורים, ותיבות תוחמות (CSV).

# שימוש:
# python opencv_segmentation_improved.py --image path/to/img.png --min-area 200 --dist-th 0.35 --dilate 4 --open 2 --debug
# """
# import argparse
# import os
# import csv
# from typing import List, Tuple
# import numpy as np
# import cv2 as cv

# def ensure_gray(bgr):
#     if len(bgr.shape) == 3:
#         return cv.cvtColor(bgr, cv.COLOR_BGR2GRAY)
#     return bgr

# def segment_improved(
#     img_bgr: np.ndarray,
#     block_size: int = 25,
#     C: int = 2,
#     open_iter: int = 2,
#     dilate_iter: int = 4,
#     dist_thresh: float = 0.35,
#     min_area: int = 200,
#     merge_gap: int = 0,
#     debug: bool = False
# ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[Tuple[int,int,int,int]]]:
#     """
#     מפיק:
#       - mask: מסכה בינארית של האובייקטים
#       - overlay: אוברליי אדום על המקור
#       - contours_img: קונטורים + תיבות תוחמות
#       - boxes: רשימת תיבות תוחמות [(x,y,w,h), ...]
#     """
#     img = img_bgr.copy()
#     gray = ensure_gray(img)

#     # 1) שיפור ניגודיות + החלקה קלה
#     clahe = cv.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
#     gray = clahe.apply(gray)
#     gray = cv.GaussianBlur(gray, (3,3), 0)

#     # 2) בינריזציה אדפטיבית (האובייקטים לבנים)
#     # block_size חייב להיות אי-זוגי ו>=3
#     if block_size % 2 == 0:
#         block_size += 1
#     if block_size < 3:
#         block_size = 3
#     thresh = cv.adaptiveThreshold(gray, 255, cv.ADAPTIVE_THRESH_GAUSSIAN_C,
#                                   cv.THRESH_BINARY_INV, block_size, C)

#     # 3) ניקוי מורפולוגי
#     kernel = np.ones((3,3), np.uint8)
#     opening = cv.morphologyEx(thresh, cv.MORPH_OPEN, kernel, iterations=open_iter)

#     # רקע בטוח
#     sure_bg = cv.dilate(opening, kernel, iterations=dilate_iter)

#     # 4) קדמה בטוחה מדיסטנס
#     dist = cv.distanceTransform(opening, cv.DIST_L2, 3)
#     if dist.max() > 0:
#         dist = dist / dist.max()
#     _, sure_fg = cv.threshold(dist, dist_thresh, 1.0, cv.THRESH_BINARY)
#     sure_fg = np.uint8(sure_fg * 255)

#     # אזורים לא בטוחים
#     unknown = cv.subtract(sure_bg, sure_fg)

#     # 5) Watershed עם מרקרים נקיים
#     num_labels, markers = cv.connectedComponents(sure_fg)
#     markers = markers + 1
#     markers[unknown == 255] = 0
#     markers = cv.watershed(img, markers)

#     # מסכה ראשונית
#     mask = np.zeros(gray.shape, dtype=np.uint8)
#     mask[markers > 1] = 255

#     # 6) Post-processing: סינון רכיבים קטנים
#     cnts, _ = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
#     clean = np.zeros_like(mask)
#     kept_cnts = []
#     for c in cnts:
#         if cv.contourArea(c) >= min_area:
#             kept_cnts.append(c)
#             cv.drawContours(clean, [c], -1, 255, -1)

#     # אופציונלי: מיזוג רכיבים קרובים (dilation עדין)
#     if merge_gap > 0:
#         k_merge = cv.getStructuringElement(cv.MORPH_RECT, (2*merge_gap+1, 2*merge_gap+1))
#         merged = cv.morphologyEx(clean, cv.MORPH_CLOSE, k_merge, iterations=1)
#         clean = merged

#     # יצירת אוברליי וקונטורים
#     overlay = img_bgr.copy()
#     overlay[clean == 255] = (0, 0, 255)

#     contours_img = img_bgr.copy()
#     cnts_final, _ = cv.findContours(clean, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
#     boxes = []
#     for idx, c in enumerate(cnts_final, start=1):
#         x, y, w, h = cv.boundingRect(c)
#         boxes.append((x,y,w,h))
#         cv.rectangle(contours_img, (x,y), (x+w, y+h), (0,255,0), 2)
#         cv.drawContours(contours_img, [c], -1, (255,0,0), 2)
#         cv.putText(contours_img, f"id:{idx}", (x, max(0,y-5)), cv.FONT_HERSHEY_SIMPLEX, 0.5, (36,255,12), 1, cv.LINE_AA)

#     if debug:
#         # שמירת מפות ביניים לעזרה בכיול
#         cv.imwrite("debug_thresh.png", thresh)
#         cv.imwrite("debug_opening.png", opening)
#         cv.imwrite("debug_sure_bg.png", sure_bg)
#         cv.imwrite("debug_sure_fg.png", sure_fg)
#         cv.imwrite("debug_unknown.png", unknown)
#         dist_vis = (dist*255).astype(np.uint8)
#         cv.imwrite("debug_dist.png", dist_vis)

#     return clean, overlay, contours_img, boxes

# def save_boxes_csv(path: str, boxes: List[Tuple[int,int,int,int]]):
#     with open(path, "w", newline="", encoding="utf-8") as f:
#         writer = csv.writer(f)
#         writer.writerow(["id","x","y","w","h"])
#         for i,(x,y,w,h) in enumerate(boxes, start=1):
#             writer.writerow([i,x,y,w,h])

# def main():
#     ap = argparse.ArgumentParser(description="סגמנטציה מדויקת לאובייקטים מחוברים עם OpenCV (CLAHE + Adaptive + Watershed)")
#     ap.add_argument("--image","-i", required=True, help="נתיב לתמונה (png/jpg)")
#     ap.add_argument("--block-size", type=int, default=25, help="חלון לאדפטיב (אי-זוגי, >=3)")
#     ap.add_argument("--C", type=int, default=2, help="היסט לאדפטיב")
#     ap.add_argument("--open", dest="open_iter", type=int, default=2, help="איטרציות פתיחה מורפולוגית")
#     ap.add_argument("--dilate", dest="dilate_iter", type=int, default=4, help="איטרציות דילציה לרקע בטוח")
#     ap.add_argument("--dist-th", type=float, default=0.35, help="סף ל-distance transform (0..1)")
#     ap.add_argument("--min-area", type=int, default=200, help="סינון אובייקטים קטנים (פיקסלים)")
#     ap.add_argument("--merge-gap", type=int, default=0, help="מיזוג רכיבים קרובים (רדיוס פיקסלים)")
#     ap.add_argument("--outdir", default="outputs", help="תיקיית יצוא")
#     ap.add_argument("--debug", action="store_true", help="שמור תמונות ביניים לכיול")
#     args = ap.parse_args()

#     img = cv.imread(args.image)
#     if img is None:
#         raise SystemExit(f"לא הצלחתי לפתוח את התמונה: {args.image}")

#     mask, overlay, contours_img, boxes = segment_improved(
#         img,
#         block_size=args.block_size,
#         C=args.C,
#         open_iter=args.open_iter,
#         dilate_iter=args.dilate_iter,
#         dist_thresh=args.dist_th,
#         min_area=args.min_area,
#         merge_gap=args.merge_gap,
#         debug=args.debug
#     )

#     os.makedirs(args.outdir, exist_ok=True)
#     base = os.path.splitext(os.path.basename(args.image))[0]
#     p_mask = os.path.join(args.outdir, f"{base}_mask.png")
#     p_overlay = os.path.join(args.outdir, f"{base}_overlay.png")
#     p_contours = os.path.join(args.outdir, f"{base}_contours.png")
#     p_csv = os.path.join(args.outdir, f"{base}_boxes.csv")

#     cv.imwrite(p_mask, mask)
#     cv.imwrite(p_overlay, overlay)
#     cv.imwrite(p_contours, contours_img)
#     save_boxes_csv(p_csv, boxes)

#     print(f"Saved:\n  {p_mask}\n  {p_overlay}\n  {p_contours}\n  {p_csv}")
#     print(f"Detected objects: {len(boxes)}")

# if __name__ == "__main__":
#     main()

#33333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333

# #!/usr/bin/env python3
# # -*- coding: utf-8 -*-
# """
# זיהוי סופר-מדויק של מלבנים (פסים אופקיים/פדים) בתמונות אפורות (למשל SEM) בעזרת OpenCV – ללא מודלים.

# Pipeline:
# 1) CLAHE לשיפור ניגודיות + GaussianBlur קל.
# 2) סף אדפטיבי INV כך שהאובייקטים לבנים.
# 3) סגירה מורפולוגית אופקית (kernel רחב ונמוך) כדי למלא מלבנים ולפרק חורים דקים.
# 4) ניקוי רעשים קטנים.
# 5) קונטורים → סינון לפי מלבניות (area/minAreaRect), זווית קרובה לאופק, יחס ממדים ושטח מינימלי.
# 6) יצוא: מסכה, אוברליי, ציור תיבות (כולל מלבנים מסובבים) וקובץ CSV.

# שימוש (דוגמה):
# python opencv_rectangles_segmentation.py --image path/to/img.jpg --outdir outputs_rects \
#   --block-size 31 --C 2 --hclose 13 --open 1 --min-area 600 --rect-th 0.8 --max-angle 7 --min-ar 1.4 --debug
# """
# import argparse
# import os
# import csv
# from typing import List, Tuple
# import numpy as np
# import cv2 as cv

# def ensure_gray(img):
#     if len(img.shape) == 3:
#         return cv.cvtColor(img, cv.COLOR_BGR2GRAY)
#     return img

# def adaptive_binary(gray, block_size=31, C=2):
#     # block_size חייב להיות אי-זוגי ו>=3
#     if block_size % 2 == 0:
#         block_size += 1
#     if block_size < 3:
#         block_size = 3
#     return cv.adaptiveThreshold(gray, 255, cv.ADAPTIVE_THRESH_GAUSSIAN_C,
#                                 cv.THRESH_BINARY_INV, block_size, C)

# def rect_mask_pipeline(img_bgr, block_size=31, C=2, hclose=11, open_iter=1, min_area=600, debug=False):
#     """
#     יוצר מסכת מועמדים למלבנים באמצעות בינריזציה + סגירה מורפולוגית אופקית + סילוק רכיבים קטנים.
#     """
#     gray = ensure_gray(img_bgr)

#     # 1) שיפור ניגודיות והחלקה עדינה
#     clahe = cv.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
#     gray = clahe.apply(gray)
#     gray = cv.GaussianBlur(gray, (3,3), 0)

#     # 2) בינריזציה אדפטיבית
#     bin_adapt = adaptive_binary(gray, block_size=block_size, C=C)

#     # 3) סגירה מורפולוגית אופקית (ממלאת חורים ושברים לאורך האופק)
#     kx = max(3, int(hclose))  # רוחב הגרעין האופקי
#     kernelH = cv.getStructuringElement(cv.MORPH_RECT, (kx, 3))
#     closed = cv.morphologyEx(bin_adapt, cv.MORPH_CLOSE, kernelH, iterations=1)

#     # 4) פתיחה קלה להסרת רעש
#     kernel = np.ones((3,3), np.uint8)
#     opened = cv.morphologyEx(closed, cv.MORPH_OPEN, kernel, iterations=open_iter)

#     # 5) הסרת רכיבים זעירים מאוד לפי שטח
#     nb, labels, stats, _ = cv.connectedComponentsWithStats(opened, connectivity=8)
#     mask = np.zeros_like(opened)
#     for i in range(1, nb):
#         if stats[i, cv.CC_STAT_AREA] >= min_area:
#             mask[labels == i] = 255

#     if debug:
#         cv.imwrite("debug_bin_adapt.png", bin_adapt)
#         cv.imwrite("debug_closed.png", closed)
#         cv.imwrite("debug_opened.png", opened)
#         cv.imwrite("debug_cc_mask.png", mask)

#     return mask

# def angle_abs_deg(minrect):
#     # OpenCV מחזיר זווית ב-(-90, 0]; ננרמל לסטייה מהאופק
#     angle = minrect[2]
#     if minrect[1][0] < minrect[1][1]:  # אם הגובה גדול מהרוחב, הזווית אפקטיבית היא angle+90
#         angle = angle + 90
#     return abs(angle)

# def rectangularity_score(contour, minrect):
#     # יחס שטח הקונטור לשטח המלבן המינימלי המקיף (ככל שקרוב יותר ל-1 → יותר מלבני)
#     area_cnt = cv.contourArea(contour)
#     box_w, box_h = minrect[1]
#     if box_w <= 0 or box_h <= 0:
#         return 0.0
#     box_area = box_w * box_h
#     return float(area_cnt) / float(box_area)

# def aspect_ratio(minrect):
#     w, h = minrect[1]
#     if h == 0 or w == 0:
#         return 0.0
#     return max(w, h) / min(w, h)

# def detect_rectangles(img_bgr, mask, rect_th=0.78, max_angle=8.0, min_ar=1.3):
#     """
#     מסנן קונטורים למלבנים לפי:
#     - rectangularity >= rect_th
#     - זווית |angle| <= max_angle מעלות
#     - יחס ממדים max(w,h)/min(w,h) >= min_ar
#     """
#     cnts, _ = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
#     rects = []  # (box_points, minrect, score, area)

#     for c in cnts:
#         if cv.contourArea(c) < 1:
#             continue
#         minrect = cv.minAreaRect(c)  # ((cx,cy),(w,h),angle)
#         score = rectangularity_score(c, minrect)
#         ang = angle_abs_deg(minrect)
#         ar = aspect_ratio(minrect)

#         if score >= rect_th and ang <= max_angle and ar >= min_ar:
#             box = cv.boxPoints(minrect)
#             box = np.intp(box)
#             rects.append((box, minrect, score, cv.contourArea(c)))

#     return rects

# def draw_results(img_bgr, rects):
#     """
#     מצייר את המלבנים שנבחרו, יוצר מסכה, אוברליי, ורשומות CSV.
#     """
#     overlay = img_bgr.copy()
#     mask_rects = np.zeros(ensure_gray(img_bgr).shape, dtype=np.uint8)
#     drawn = img_bgr.copy()
#     boxes_csv = []
#     for i,(box, minrect, score, area) in enumerate(rects, start=1):
#         cv.drawContours(mask_rects, [box], -1, 255, -1)
#         cv.drawContours(drawn, [box], -1, (0,255,0), 2)
#         (cx,cy),(w,h),angle = minrect
#         cv.putText(drawn, f"id:{i}", (int(cx), int(cy)), cv.FONT_HERSHEY_SIMPLEX, 0.5, (36,255,12), 1, cv.LINE_AA)
#         boxes_csv.append([i,int(cx),int(cy),float(w),float(h),float(angle),float(score),int(area)])
#         overlay[mask_rects==255] = (0,0,255)
#     return mask_rects, overlay, drawn, boxes_csv

# def main():
#     ap = argparse.ArgumentParser(description="זיהוי מדויק של מלבנים עם OpenCV (CLAHE + Adaptive + Morph + minAreaRect)")
#     ap.add_argument("--image","-i", required=True, help="נתיב לתמונה (png/jpg)")
#     ap.add_argument("--outdir", default="outputs_rects", help="תיקיית יצוא")
#     ap.add_argument("--block-size", type=int, default=31, help="חלון לאדפטיב (אי-זוגי, >=3)")
#     ap.add_argument("--C", type=int, default=2, help="היסט לאדפטיב")
#     ap.add_argument("--hclose", type=int, default=11, help="רוחב גרעין אופקי לסגירה מורפולוגית")
#     ap.add_argument("--open", dest="open_iter", type=int, default=1, help="איטרציות פתיחה מורפולוגית")
#     ap.add_argument("--min-area", type=int, default=600, help="סינון רכיבים קטנים")
#     ap.add_argument("--rect-th", type=float, default=0.78, help="סף מלבניות (area / minAreaRect area)")
#     ap.add_argument("--max-angle", type=float, default=8.0, help="זווית מקסימלית מהמישור האופקי (מעלות)")
#     ap.add_argument("--min-ar", type=float, default=1.3, help="יחס ממדים מינימלי (max(w,h)/min(w,h))")
#     ap.add_argument("--debug", action="store_true", help="שמור תמונות ביניים לכיול")
#     args = ap.parse_args()

#     img = cv.imread(args.image)
#     if img is None:
#         raise SystemExit(f"לא הצלחתי לפתוח את התמונה: {args.image}")

#     mask = rect_mask_pipeline(img,
#                               block_size=args.block_size,
#                               C=args.C,
#                               hclose=args.hclose,
#                               open_iter=args.open_iter,
#                               min_area=args.min_area,
#                               debug=args.debug)

#     rects = detect_rectangles(img, mask,
#                               rect_th=args.rect_th,
#                               max_angle=args.max_angle,
#                               min_ar=args.min_ar)

#     mask_rects, overlay, drawn, boxes_csv = draw_results(img, rects)

#     os.makedirs(args.outdir, exist_ok=True)
#     base = os.path.splitext(os.path.basename(args.image))[0]
#     p_mask = os.path.join(args.outdir, f"{base}_rect_mask.png")
#     p_overlay = os.path.join(args.outdir, f"{base}_rect_overlay.png")
#     p_drawn = os.path.join(args.outdir, f"{base}_rect_drawn.png")
#     p_csv = os.path.join(args.outdir, f"{base}_rects.csv")

#     cv.imwrite(p_mask, mask_rects)
#     cv.imwrite(p_overlay, overlay)
#     cv.imwrite(p_drawn, drawn)
#     with open(p_csv, "w", newline="", encoding="utf-8") as f:
#         wr = csv.writer(f)
#         wr.writerow(["id","cx","cy","w","h","angle","rectangularity","area"])
#         wr.writerows(boxes_csv)

#     print(f"Saved:\n  {p_mask}\n  {p_overlay}\n  {p_drawn}\n  {p_csv}")
#     print(f"Detected rectangles: {len(boxes_csv)}")

# if __name__ == "__main__":
#     main()

#44444444444444444444444444444444444444444444444444444444444444444444444444444444444444444444444444444444444

# #!/usr/bin/env python3
# # -*- coding: utf-8 -*-
# """
# זיהוי צורות גיאומטריות וצביעתן לפי סוג עם OpenCV (ללא מודלים).

# Pipeline:
# 1) המרה לאפור + CLAHE לשיפור ניגודיות + GaussianBlur להסרת רעש.
# 2) סף אדפטיבי (או Canny אם רוצים) → מסיכה בינארית של אובייקטים.
# 3) ניקוי מורפולוגי להסרת רעשים קטנים.
# 4) findContours → approxPolyDP → סיווג צורה:
#    - 3 קודקודים → משולש
#    - 4 קודקודים → ריבוע/מלבן (לפי יחס ממדים)
#    - 5/6/7… → פוליגונים כלליים
#    - ללא פוליגון ברור → בדיקת "עגילות" (circularity) או HoughCircles לגיבוי → עיגול/אליפסה
# 5) צביעה אחידה לכל סוג צורה + אוברליי + CSV.

# שימוש:
# python opencv_shape_segmentation.py --image path/to/img.jpg --outdir outputs_shapes --min-area 200 --method adaptive --debug
# """
# import argparse
# import os
# import csv
# from typing import List, Tuple, Dict
# import numpy as np
# import cv2 as cv

# # צבעים לכל סוג צורה (B,G,R)
# SHAPE_COLORS: Dict[str, Tuple[int,int,int]] = {
#     "circle":   (0, 0, 255),
#     "ellipse":  (0, 128, 255),
#     "square":   (0, 255, 0),
#     "rectangle":(80, 255, 80),
#     "triangle": (255, 0, 0),
#     "pentagon": (255, 0, 255),
#     "hexagon":  (180, 0, 255),
#     "polygon":  (255, 255, 0),
#     "unknown":  (200, 200, 200),
# }

# def ensure_gray(img):
#     if len(img.shape) == 3:
#         return cv.cvtColor(img, cv.COLOR_BGR2GRAY)
#     return img

# def preprocess(gray: np.ndarray):
#     # שיפור קונטרסט והחלקה עדינה
#     clahe = cv.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
#     gray = clahe.apply(gray)
#     gray = cv.GaussianBlur(gray, (3,3), 0)
#     return gray

# def binarize(gray: np.ndarray, method: str = "adaptive"):
#     if method == "adaptive":
#         # אובייקטים לבנים, רקע שחור
#         return cv.adaptiveThreshold(gray, 255, cv.ADAPTIVE_THRESH_GAUSSIAN_C,
#                                     cv.THRESH_BINARY_INV, 31, 2)
#     elif method == "otsu":
#         _, th = cv.threshold(gray, 0, 255, cv.THRESH_BINARY_INV + cv.THRESH_OTSU)
#         return th
#     elif method == "canny":
#         edges = cv.Canny(gray, 50, 120)
#         return edges
#     else:
#         raise ValueError("method must be one of: adaptive, otsu, canny")

# def morphology_clean(bin_img: np.ndarray, open_iter=1, close_iter=1):
#     kernel = np.ones((3,3), np.uint8)
#     cleaned = bin_img.copy()
#     if close_iter > 0:
#         cleaned = cv.morphologyEx(cleaned, cv.MORPH_CLOSE, kernel, iterations=close_iter)
#     if open_iter > 0:
#         cleaned = cv.morphologyEx(cleaned, cv.MORPH_OPEN, kernel, iterations=open_iter)
#     return cleaned

# def circularity(cnt: np.ndarray) -> float:
#     # 4πA / P^2 (קרוב ל-1 = עגול)
#     A = cv.contourArea(cnt)
#     P = cv.arcLength(cnt, True)
#     if P == 0:
#         return 0.0
#     return float(4.0 * np.pi * A / (P * P))

# def classify_polygon(approx: np.ndarray, cnt: np.ndarray) -> str:
#     n = len(approx)
#     if n == 3:
#         return "triangle"
#     if n == 4:
#         # הבחנה ריבוע/מלבן לפי יחס ממדים של minAreaRect
#         rect = cv.minAreaRect(cnt)  # ((cx,cy),(w,h),angle)
#         (w, h) = rect[1]
#         if w == 0 or h == 0:
#             return "rectangle"
#         ar = max(w, h) / min(w, h)
#         return "square" if ar < 1.15 else "rectangle"
#     if n == 5:
#         return "pentagon"
#     if n == 6:
#         return "hexagon"
#     # פוליגון כללי
#     return "polygon"

# def classify_shape(cnt: np.ndarray, use_hough=False) -> str:
#     # נסו קודם פוליגון
#     peri = cv.arcLength(cnt, True)
#     approx = cv.approxPolyDP(cnt, 0.02 * peri, True)

#     # מוסר חורים/קמירות לא דרך approx? אין בעיה – עדיין משתמשים במבחני עגילות
#     if 3 <= len(approx) <= 10:
#         shape_poly = classify_polygon(approx, cnt)
#         # אם זה פוליגון עם הרבה קודקודים, ייתכן שזה עיגול – נבדוק עגילות
#         if shape_poly == "polygon":
#             circ = circularity(cnt)
#             if circ > 0.82:
#                 return "circle"
#         return shape_poly

#     # המקרה הלא־פוליגונלי: עגול/אליפטי או לא ידוע
#     circ = circularity(cnt)
#     if circ > 0.8:
#         return "circle"
#     if 0.65 < circ <= 0.8:
#         return "ellipse"

#     if use_hough:
#         # גיבוי: HoughCircles (עובד טוב כשיש קצוות חדים)
#         # נדרשת תמונה אפורה; המשתמש יכול להפעיל לפי הצורך.
#         pass

#     return "unknown"

# def draw_and_collect(img_bgr: np.ndarray, contours: List[np.ndarray], min_area=200):
#     H, W = img_bgr.shape[:2]
#     mask_color = np.zeros((H, W, 3), dtype=np.uint8)   # מסכה צבעונית לפי סוג
#     drawn = img_bgr.copy()
#     rows = []  # ל-CSV

#     idx = 1
#     for cnt in contours:
#         area = cv.contourArea(cnt)
#         if area < min_area:
#             continue

#         # סיווג
#         shape = classify_shape(cnt)

#         # תיבה ומרכז
#         rect = cv.minAreaRect(cnt)
#         (cx, cy), (w, h), angle = rect
#         color = SHAPE_COLORS.get(shape, SHAPE_COLORS["unknown"])

#         # צביעה במילוי אחיד לפי הצורה
#         cv.drawContours(mask_color, [cnt], -1, color, thickness=-1)
#         cv.drawContours(drawn, [cnt], -1, color, thickness=2)
#         cv.putText(drawn, f"{shape}:{idx}", (int(cx), max(0, int(cy)-5)),
#                    cv.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1, cv.LINE_AA)

#         rows.append([idx, shape, int(cx), int(cy), float(w), float(h), float(angle), int(area)])
#         idx += 1

#     # אוברליי: ערבוב המסכה על המקור
#     overlay = cv.addWeighted(img_bgr, 1.0, mask_color, 0.55, 0)
#     return mask_color, overlay, drawn, rows

# def main():
#     ap = argparse.ArgumentParser(description="זיהוי וצביעת צורות גיאומטריות עם OpenCV")
#     ap.add_argument("--image","-i", required=True, help="נתיב לתמונה (png/jpg)")
#     ap.add_argument("--outdir", default="outputs_shapes", help="תיקיית יצוא")
#     ap.add_argument("--method", choices=["adaptive","otsu","canny"], default="adaptive",
#                     help="שיטת בינריזציה/קצוות")
#     ap.add_argument("--open", type=int, default=1, help="איטרציות פתיחה (ניקוי רעש)")
#     ap.add_argument("--close", type=int, default=1, help="איטרציות סגירה (סגירת חורים קטנים)")
#     ap.add_argument("--min-area", type=int, default=200, help="שטח מינימלי לצורה (פיקסלים)")
#     ap.add_argument("--debug", action="store_true", help="שמור תמונות ביניים לכיול")
#     args = ap.parse_args()

#     img = cv.imread(args.image)
#     if img is None:
#         raise SystemExit(f"לא הצלחתי לפתוח את התמונה: {args.image}")

#     gray = ensure_gray(img)
#     gray = preprocess(gray)
#     bin_img = binarize(gray, method=args.method)
#     bin_clean = morphology_clean(bin_img, open_iter=args.open, close_iter=args.close)

#     mode = cv.RETR_EXTERNAL  # אם יש צורות בתוך צורות—שקלי cv.RETR_TREE
#     cnts, _ = cv.findContours(bin_clean, mode, cv.CHAIN_APPROX_SIMPLE)

#     mask_color, overlay, drawn, rows = draw_and_collect(img, cnts, min_area=args.min_area)

#     os.makedirs(args.outdir, exist_ok=True)
#     base = os.path.splitext(os.path.basename(args.image))[0]
#     p_bin = os.path.join(args.outdir, f"{base}_bin.png")
#     p_clean = os.path.join(args.outdir, f"{base}_bin_clean.png")
#     p_mask = os.path.join(args.outdir, f"{base}_shapes_mask_color.png")
#     p_overlay = os.path.join(args.outdir, f"{base}_shapes_overlay.png")
#     p_drawn = os.path.join(args.outdir, f"{base}_shapes_drawn.png")
#     p_csv = os.path.join(args.outdir, f"{base}_shapes.csv")

#     if args.debug:
#         cv.imwrite(p_bin, bin_img)
#         cv.imwrite(p_clean, bin_clean)

#     cv.imwrite(p_mask, mask_color)
#     cv.imwrite(p_overlay, overlay)
#     cv.imwrite(p_drawn, drawn)
#     with open(p_csv, "w", newline="", encoding="utf-8") as f:
#         wr = csv.writer(f)
#         wr.writerow(["id","shape","cx","cy","w","h","angle","area"])
#         wr.writerows(rows)

#     print(f"Saved:\n  {p_mask}\n  {p_overlay}\n  {p_drawn}\n  {p_csv}")
#     print(f"Detected shapes: {len(rows)}")

# if __name__ == "__main__":
#     main()

#55555555555555555555555555555555555555555555555555555555555555555555555555555555555555555555555

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
זיהוי וצביעת צורות גיאומטריות לפי בהירות (Intensity Prior) עם OpenCV – ללא מודלים.

Pipeline:
1) אפור + CLAHE + GaussianBlur.
2) בינריזציה לפי בהירות: Otsu / סף קבוע / אחוזון (בהיר=Foreground אם bright-fg).
3) ניקוי מורפולוגי (open/close).
4) findContours + approxPolyDP + סיווג (משולש/ריבוע/מלבן/עיגול/אליפסה/פוליגון).
5) צביעה אחידה לכל סוג + יצוא overlay/mask/CSV.

הרצה (דוגמה):
python opencv_shape_segmentation_intensity.py --image path/to/img.jpg --outdir outputs_shapes --int-mode otsu --bright-fg --open 1 --close 1 --min-area 200 --debug
"""
import argparse
import os
import csv
from typing import List, Tuple, Dict
import numpy as np
import cv2 as cv

# צבעים לכל סוג צורה (B,G,R)
SHAPE_COLORS: Dict[str, Tuple[int,int,int]] = {
    "circle":   (0, 0, 255),
    "ellipse":  (0, 128, 255),
    "square":   (0, 255, 0),
    "rectangle":(80, 255, 80),
    "triangle": (255, 0, 0),
    "pentagon": (255, 0, 255),
    "hexagon":  (180, 0, 255),
    "polygon":  (255, 255, 0),
    "unknown":  (200, 200, 200),
}

def ensure_gray(img):
    if len(img.shape) == 3:
        return cv.cvtColor(img, cv.COLOR_BGR2GRAY)
    return img

def preprocess(gray: np.ndarray):
    # שיפור קונטרסט והחלקה עדינה
    clahe = cv.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    gray = clahe.apply(gray)
    gray = cv.GaussianBlur(gray, (3,3), 0)
    return gray

def foreground_by_intensity(gray: np.ndarray, mode="otsu", thresh=180, percentile=75, bright_foreground=True):
    """
    מסכה בינארית לפי בהירות.
    bright_foreground=True => בהיר=אובייקט; False => כהה=אובייקט.
    mode: "otsu" | "fixed" | "percentile"
    """
    g = cv.normalize(gray, None, 0, 255, cv.NORM_MINMAX)
    if mode == "otsu":
        _, t = cv.threshold(g, 0, 255, cv.THRESH_BINARY + cv.THRESH_OTSU)
    elif mode == "fixed":
        t = thresh
    elif mode == "percentile":
        t = np.percentile(g, percentile)
    else:
        raise ValueError("mode must be: otsu | fixed | percentile")

    if bright_foreground:
        _, bin_img = cv.threshold(g, t, 255, cv.THRESH_BINARY)      # בהיר = לבן = צורה
    else:
        _, bin_img = cv.threshold(g, t, 255, cv.THRESH_BINARY_INV)  # כהה = לבן = צורה

    return bin_img

def morphology_clean(bin_img: np.ndarray, open_iter=1, close_iter=1):
    kernel = np.ones((3,3), np.uint8)
    cleaned = bin_img.copy()
    if close_iter > 0:
        cleaned = cv.morphologyEx(cleaned, cv.MORPH_CLOSE, kernel, iterations=close_iter)
    if open_iter > 0:
        cleaned = cv.morphologyEx(cleaned, cv.MORPH_OPEN, kernel, iterations=open_iter)
    return cleaned

def circularity(cnt: np.ndarray) -> float:
    # 4πA / P^2 (קרוב ל-1 = עגול)
    A = cv.contourArea(cnt)
    P = cv.arcLength(cnt, True)
    if P == 0:
        return 0.0
    return float(4.0 * np.pi * A / (P * P))

def classify_polygon(approx: np.ndarray, cnt: np.ndarray) -> str:
    n = len(approx)
    if n == 3:
        return "triangle"
    if n == 4:
        rect = cv.minAreaRect(cnt)
        (w, h) = rect[1]
        if w == 0 or h == 0:
            return "rectangle"
        ar = max(w, h) / min(w, h)
        return "square" if ar < 1.15 else "rectangle"
    if n == 5:
        return "pentagon"
    if n == 6:
        return "hexagon"
    return "polygon"

def classify_shape(cnt: np.ndarray) -> str:
    # נסה פוליגון
    peri = cv.arcLength(cnt, True)
    approx = cv.approxPolyDP(cnt, 0.02 * peri, True)

    if 3 <= len(approx) <= 10:
        shape_poly = classify_polygon(approx, cnt)
        if shape_poly == "polygon":
            # יתכן עיגול אמיתי עם הרבה קודקודים → בדיקת עגילות
            circ = circularity(cnt)
            if circ > 0.82:
                return "circle"
        return shape_poly

    # לא פוליגון ברור: בדיקת עגילות
    circ = circularity(cnt)
    if circ > 0.8:
        return "circle"
    if 0.65 < circ <= 0.8:
        return "ellipse"
    return "unknown"

def draw_and_collect(img_bgr: np.ndarray, contours: List[np.ndarray], min_area=200):
    H, W = img_bgr.shape[:2]
    mask_color = np.zeros((H, W, 3), dtype=np.uint8)   # מסכה צבעונית לפי סוג
    drawn = img_bgr.copy()
    rows = []  # ל-CSV
    idx = 1
    for cnt in contours:
        area = cv.contourArea(cnt)
        if area < min_area:
            continue

        shape = classify_shape(cnt)
        rect = cv.minAreaRect(cnt)
        (cx, cy), (w, h), angle = rect
        color = SHAPE_COLORS.get(shape, SHAPE_COLORS["unknown"])

        # צביעה לפי סוג
        cv.drawContours(mask_color, [cnt], -1, color, thickness=-1)
        cv.drawContours(drawn, [cnt], -1, color, thickness=2)
        cv.putText(drawn, f"{shape}:{idx}", (int(cx), max(0, int(cy)-5)),
                   cv.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1, cv.LINE_AA)

        rows.append([idx, shape, int(cx), int(cy), float(w), float(h), float(angle), int(area)])
        idx += 1

    overlay = cv.addWeighted(img_bgr, 1.0, mask_color, 0.55, 0)
    return mask_color, overlay, drawn, rows

def main():
    ap = argparse.ArgumentParser(description="זיהוי וצביעת צורות גיאומטריות לפי בהירות (Intensity Prior) עם OpenCV")
    ap.add_argument("--image","-i", required=True, help="נתיב לתמונה (png/jpg)")
    ap.add_argument("--outdir", default="outputs_shapes", help="תיקיית יצוא")

    # פרמטרים לבהירות
    ap.add_argument("--int-mode", choices=["otsu","fixed","percentile"], default="otsu",
                    help="שיטת סף לפי בהירות: otsu/fixed/percentile")
    ap.add_argument("--int-thresh", type=int, default=180, help="סף קבוע (fixed)")
    ap.add_argument("--int-perc", type=int, default=75, help="אחוזון (percentile)")
    ap.add_argument("--bright-fg", action="store_true", help="בהיר=Foreground (צורות), כהה=רקע")

    # ניקוי וצמצום רעש
    ap.add_argument("--open", type=int, default=1, help="איטרציות פתיחה (ניקוי רעש קטן)")
    ap.add_argument("--close", type=int, default=1, help="איטרציות סגירה (סגירת חורים קטנים)")

    ap.add_argument("--min-area", type=int, default=200, help="שטח מינימלי לצורה (פיקסלים)")
    ap.add_argument("--debug", action="store_true", help="שמור תמונות ביניים (bin/clean)")

    args = ap.parse_args()

    img = cv.imread(args.image)
    if img is None:
        raise SystemExit(f"לא הצלחתי לפתוח את התמונה: {args.image}")

    gray = ensure_gray(img)
    gray = preprocess(gray)

    # בינריזציה לפי בהירות (Way #1)
    bin_img = foreground_by_intensity(
        gray,
        mode=args.int_mode,
        thresh=args.int_thresh,
        percentile=args.int_perc,
        bright_foreground=args.bright_fg
    )

    bin_clean = morphology_clean(bin_img, open_iter=args.open, close_iter=args.close)

    mode = cv.RETR_EXTERNAL  # אם יש צורות בתוך צורות—ניתן להחליף ל-RETR_TREE
    cnts, _ = cv.findContours(bin_clean, mode, cv.CHAIN_APPROX_SIMPLE)

    mask_color, overlay, drawn, rows = draw_and_collect(img, cnts, min_area=args.min_area)

    os.makedirs(args.outdir, exist_ok=True)
    base = os.path.splitext(os.path.basename(args.image))[0]
    p_bin = os.path.join(args.outdir, f"{base}_bin.png")
    p_clean = os.path.join(args.outdir, f"{base}_bin_clean.png")
    p_mask = os.path.join(args.outdir, f"{base}_shapes_mask_color.png")
    p_overlay = os.path.join(args.outdir, f"{base}_shapes_overlay.png")
    p_drawn = os.path.join(args.outdir, f"{base}_shapes_drawn.png")
    p_csv = os.path.join(args.outdir, f"{base}_shapes.csv")

    if args.debug:
        cv.imwrite(p_bin, bin_img)
        cv.imwrite(p_clean, bin_clean)

    cv.imwrite(p_mask, mask_color)
    cv.imwrite(p_overlay, overlay)
    cv.imwrite(p_drawn, drawn)
    with open(p_csv, "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["id","shape","cx","cy","w","h","angle","area"])
        wr.writerows(rows)

    print(f"Saved:\n  {p_mask}\n  {p_overlay}\n  {p_drawn}\n  {p_csv}")
    print(f"Detected shapes: {len(rows)}")

if __name__ == "__main__":
    main()
