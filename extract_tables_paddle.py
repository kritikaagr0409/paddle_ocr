import cv2
import numpy as np
import json
import re
import os
from collections import defaultdict
import argparse

from paddleocr import PaddleOCR

# ---------------------------------------------------------------
# INITIALIZE PADDLEOCR
# ---------------------------------------------------------------
ocr = PaddleOCR(
    lang="en",
    use_textline_orientation=True    # replaces deprecated use_angle_cls
)



# ---------------------------------------------------------------
# BASIC UTILITIES
# ---------------------------------------------------------------
def load_image(path):
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(f"Image not found: {path}")
    return img

def to_gray(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

def preprocess_for_ocr(img):
    gray = to_gray(img)
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    _, th = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return th


# ---------------------------------------------------------------
# CONVERT PADDLE OCR OUTPUT → WORDS
# ---------------------------------------------------------------
def words_from_paddle(image_path, conf_threshold=0.5):
    print(f"[DEBUG] Running PaddleOCR on {image_path}")

    result = ocr.ocr(image_path)

    if not result or not result[0]:
        print("[ERROR] PaddleOCR returned no results.")
        return []

    raw = result[0]

    # PaddleOCR>=3.0 returns an OCRResult(dict-like) instead of list
    if isinstance(raw, dict):
        if "data" in raw:
            lines = raw["data"]
        elif "rec_texts" in raw:
            polys = raw.get("rec_polys") or raw.get("rec_boxes") or []
            texts = raw.get("rec_texts") or []
            scores = raw.get("rec_scores") or [1.0] * len(texts)
            lines = []
            for box, text, score in zip(polys, texts, scores):
                if hasattr(box, "tolist"):
                    box = box.tolist()
                lines.append({
                    "points": box,
                    "transcription": text,
                    "score": float(score)
                })
        else:
            lines = []
    else:
        lines = raw

    print(f"[DEBUG] Lines detected: {len(lines)}")

    words = []

    for line in lines:
        # Case 1: dict
        if isinstance(line, dict):
            box = line.get("points") or line.get("box") or line.get("bbox")
            text = line.get("transcription") or line.get("text") or ""
            score = float(line.get("score", 1.0))

        # Case 2: list
        elif isinstance(line, (list, tuple)):
            # [box, (text, score)]
            if len(line) == 2 and isinstance(line[1], (list, tuple)):
                box, ts = line
                text, score = ts

            # [box, text, score]
            elif len(line) == 3:
                box, text, score = line

            else:
                print(f"[DEBUG] Unknown line format {line}")
                continue

        else:
            continue

        # Confidence filter
        try:
            score = float(score)
        except:
            score = 1.0

        if score < conf_threshold:
            continue

        text = text.strip()
        if not text:
            continue

        xs = [p[0] for p in box]
        ys = [p[1] for p in box]
        left, right = min(xs), max(xs)
        top, bottom = min(ys), max(ys)
        w = right - left
        h = bottom - top
        cy = top + h / 2

        # Split into word-level tokens
        tokens = text.split()
        n_tokens = len(tokens)

        for i, token in enumerate(tokens):
            seg_left = left + (w * i) / n_tokens
            seg_right = left + (w * (i + 1)) / n_tokens
            seg_w = seg_right - seg_left
            cx = seg_left + seg_w / 2

            words.append({
                "text": token,
                "left": int(seg_left),
                "top": int(top),
                "w": int(seg_w),
                "h": int(h),
                "cx": cx,
                "cy": cy,
                "conf": score * 100
            })

    print(f"[DEBUG] Total tokens extracted: {len(words)}")
    return sorted(words, key=lambda x: (x["cy"], x["cx"]))


# ---------------------------------------------------------------
# ROW GROUPING
# ---------------------------------------------------------------
def cluster_rows(words, y_tol=12):
    rows = []
    for w in words:
        if not rows:
            rows.append([w])
            continue
        avg_y = sum(x["cy"] for x in rows[-1]) / len(rows[-1])
        if abs(w["cy"] - avg_y) <= y_tol:
            rows[-1].append(w)
        else:
            rows.append([w])

    for r in rows:
        r.sort(key=lambda x: x["cx"])

    print(f"[DEBUG] Rows formed: {len(rows)}")
    return rows


# ---------------------------------------------------------------
# HEADER IDENTIFICATION
# ---------------------------------------------------------------
def find_header_row(rows):
    month_tokens = {'jan','feb','mar','apr','may','jun','jul','aug','sep','oct','nov','dec'}
    date_pattern = re.compile(r"\d{1,2}[-/]\d{1,2}")

    for idx, row in enumerate(rows[:6]):
        text = " ".join(w["text"] for w in row).lower()
        if "name" in text or date_pattern.search(text) or any(m in text for m in month_tokens):
            print(f"[DEBUG] Header found at row {idx}")
            return idx

    print("[DEBUG] Header defaulting to row 0")
    return 0


# ---------------------------------------------------------------
# COLUMN BOUNDARIES
# ---------------------------------------------------------------
def build_column_boundaries(header_row, img_width):
    centers = sorted(w["cx"] for w in header_row)
    if not centers:
        return [(0, img_width)]

    boundaries = []
    prev = None

    for i, c in enumerate(centers):
        if i == 0:
            right = (c + centers[i + 1]) / 2 if len(centers) > 1 else img_width
            boundaries.append((0, right))
            prev = c
        elif i < len(centers) - 1:
            left = (prev + c) / 2
            right = (c + centers[i + 1]) / 2
            boundaries.append((left, right))
            prev = c
        else:
            left = (prev + c) / 2
            boundaries.append((left, img_width))

    return boundaries


# ---------------------------------------------------------------
# ASSIGN WORDS → COLUMNS
# ---------------------------------------------------------------
def assign_words_to_columns(row_words, boundaries):
    col_texts = defaultdict(list)

    for w in row_words:
        x = w["cx"]
        assigned = False

        for idx, (l, r) in enumerate(boundaries):
            if l <= x <= r:
                col_texts[idx].append(w["text"])
                assigned = True
                break

        if not assigned:
            dists = [abs(x - ((l+r)/2)) for (l, r) in boundaries]
            best = np.argmin(dists)
            col_texts[best].append(w["text"])

    return {k: " ".join(v) for k, v in col_texts.items()}


# ---------------------------------------------------------------
# NORMALIZE ATTENDANCE MARKS
# ---------------------------------------------------------------
def normalize_att_mark(s):
    s = (s or "").strip().upper()
    if "A" in s:
        return "A"
    return "P"


# ---------------------------------------------------------------
# ATTENDANCE PARSER
# ---------------------------------------------------------------
def parse_attendance_paddle(image_path, out_json_path=None, conf_threshold=0.5):
    img = load_image(image_path)
    h, w = img.shape[:2]

    words = words_from_paddle(image_path, conf_threshold)
    if not words:
        print("[ERROR] No text found.")
        return []

    rows = cluster_rows(words)

    header_idx = find_header_row(rows)
    header_row = rows[header_idx]

    boundaries = build_column_boundaries(header_row, w)
    header_cols = assign_words_to_columns(header_row, boundaries)

    name_col = None
    date_cols = []

    for cidx, text in header_cols.items():
        txt = text.lower()
        if "name" in txt or "roll" in txt:
            name_col = cidx
        elif re.search(r"\d", txt) or re.search(r"(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)", txt):
            date_cols.append((cidx, text))

    if name_col is None:
        name_col = 0

       # Pre-compute normalized date headers (fix "10" → "10-11-2025" style cases)
    date_cols_sorted = sorted(date_cols, key=lambda x: x[0])

    # Try to infer suffix (like "-11-2025") from the first full date header
    date_suffix = None
    if date_cols_sorted:
        first_hdr = date_cols_sorted[0][1].strip()
        m = re.match(r'(\d{1,2})([-/].+)$', first_hdr)  # captures day + rest
        if m:
            date_suffix = m.group(2)  # e.g. "-11-2025"

    output = []
    roll = 1

    for ridx, r in enumerate(rows):
        if ridx <= header_idx:
            continue

        cols = assign_words_to_columns(r, boundaries)
        name = cols.get(name_col, "").strip()
        if not name:
            continue

        attendance = {}
        for cidx, header in date_cols_sorted:
            header_text_norm = (header or "").strip()

            # If header is just a day number like "10" and we know the suffix, fill it in
            if re.fullmatch(r"\d{1,2}", header_text_norm) and date_suffix:
                day = int(header_text_norm)
                header_text_norm = f"{day:02d}{date_suffix}"

            mark_raw = cols.get(cidx, "")
            mark = normalize_att_mark(mark_raw)
            attendance[header_text_norm] = mark

        output.append({
            "roll_no": roll,
            "name": name,
            "attendance": attendance
        })
        roll += 1


    if out_json_path:
        with open(out_json_path, "w") as f:
            json.dump(output, f, indent=2)

    return output


# ---------------------------------------------------------------
# EXAM SCORES PARSER
# ---------------------------------------------------------------
SUBJECTS = ["Maths", "English", "Hindi", "Science", "Social Studies"]
# ---------------------------------------------------------------
# GENERIC NAME CLEANER (no dataset-specific fixes)
# ---------------------------------------------------------------
def clean_student_name(name: str) -> str:
    """
    Generic cleanup:
    - strip spaces
    - remove 'Name' prefix if header text leaked into the cell
    - collapse multiple spaces
    """
    name = (name or "").strip()
    if not name:
        return ""

    # Remove leading "Name", "NAME:", "Name -" etc if present
    m = re.match(r'(?i)\s*name[:\-]?\s+(.*)$', name)
    if m:
        name = m.group(1).strip()

    # Collapse multiple spaces
    name = re.sub(r'\s+', ' ', name)
    return name



# ---------------------------------------------------------------
# EXAM SCORES PARSER (multi-month, per-month JSON)
# ---------------------------------------------------------------
SUBJECTS = ["Maths", "English", "Hindi", "Science", "Social Studies"]

# ---------------------------------------------------------------
# EXAM SCORES PARSER (multi-month, per-month JSON)
# ---------------------------------------------------------------
SUBJECTS = ["Maths", "English", "Hindi", "Science", "Social Studies"]

def parse_scores_paddle(image_path, out_json_path=None, conf_threshold=0.5):
    words = words_from_paddle(image_path, conf_threshold)
    if not words:
        return []

    rows = cluster_rows(words)
    lines = [" ".join(w["text"] for w in r) for r in rows]

    # ---- 1. Detect month like "Nov-2025" or "Nov 2025" ----
    month_pattern = re.compile(r"[A-Za-z]{3,}\s*[-/]?\s*\d{4}")
    months = []

    for line in lines[:5]:
        match = month_pattern.search(line)
        if match:
            months.append(match.group(0).strip())

    if not months:
        months = ["Unknown"]

    # ---- 2. Parse student lines ----
    output = []

    HEADER_KEYWORDS = [
        "name", "subject", "subjects", "total",
        "grand", "average", "avg", "marks", "%", "roll"
    ]

    for line in lines:
        low = line.lower()

        # skip header / footer / total rows
        if any(kw in low for kw in HEADER_KEYWORDS):
            continue

        # extract all numbers and keep only valid marks (0–100)
        nums_all = re.findall(r"\d{1,3}", line)
        nums = [int(n) for n in nums_all if 0 <= int(n) <= 100]

        if len(nums) < len(SUBJECTS):
            continue

        # name is the text before the first digit
        first_num_match = re.search(r"\d", line)
        if not first_num_match:
            continue
        name_raw = line[:first_num_match.start()].strip()
        name = clean_student_name(name_raw)
        if not name:
            continue

        # take first N marks for our fixed subject list
        scores = nums[:len(SUBJECTS)]
        total = sum(scores)
        percentage = round(total / (len(scores) * 100) * 100, 1)

        output.append({
            "name": name,
            "month": months[0],
            "scores": {subj: sc for subj, sc in zip(SUBJECTS, scores)},
            "total": total,
            "percentage": percentage
        })

    if out_json_path:
        with open(out_json_path, "w", encoding="utf-8") as f:
            json.dump(output, f, indent=2, ensure_ascii=False)

    return output

# ---------------------------------------------------------------
# CLI HANDLER
# ---------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["attendance", "scores"])
    parser.add_argument("image")
    parser.add_argument("--out")
    parser.add_argument("--conf", type=float, default=0.5)
    args = parser.parse_args()

    if args.mode == "attendance":
        parse_attendance_paddle(args.image, args.out, args.conf)
    else:
        parse_scores_paddle(args.image, args.out, args.conf)


if __name__ == "__main__":
    main()
