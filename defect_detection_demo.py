import pyrealsense2 as rs
import numpy as np
import cv2
import urllib.request
import time

# --- CONFIGURATION ---
REFERENCE_WIDTH_MM = 20.0
MIN_DISTANCE = 0.2
MAX_DISTANCE = 1.2
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
FRAME_FPS = 30
WINDOW_NAME = "Industrial Inspection"
DISPLAY_SCALE = 1.0
CAMERA_DISTANCE_M = 0.78
MEASUREMENT_LOCK_SECONDS = 5.0

# ─── PRODUCT GEOMETRY: STEEL RULER / SCALE ───────────────────────────────────
# Measurement-only check (no hole / feature detection). Just length and width
# of the steel scale, compared against the reference dimensions below.
BODY_LENGTH_MM = 965.0     # 101 cm
BODY_WIDTH_MM  = 50.0       # 3.3 cm

# Length tolerance: live length must be within this many mm of the reference
# length in EITHER direction to PASS. Outside this band (too long OR too
# short) is flagged as DAMAGE.
LENGTH_TOLERANCE_MM = 5.0

# Width tolerance, same logic, used for the body-shape/width sanity check.
WIDTH_TOLERANCE_MM = 5.0

MIN_OBJECT_AREA_PX = 5000
ALU_SAT_MAX = 110
ALU_VAL_MIN = 40
ALU_VAL_MAX = 255
TABLE_GREEN_LOW  = np.array([35, 20, 15],   dtype=np.uint8)
TABLE_GREEN_HIGH = np.array([100, 255, 210], dtype=np.uint8)
OBJECT_CONTOUR_COLOR    = (0, 255, 0)
FEATURE_CONTOUR_COLOR   = (0, 255, 0)
CANDIDATE_CONTOUR_COLOR = (0, 220, 255)
INFO_TEXT_COLOR         = (255, 255, 255)
SLOT_CONTOUR_THICKNESS  = 1
BODY_CONTOUR_THICKNESS  = 1

# --- REFERENCE IMAGE MATCHING CONFIGURATION ---
REFERENCE_MATCH_RATIO    = 0.28
REFERENCE_HIST_SIMILARITY = 0.35
REFERENCE_TOP_MATCHES    = 30
REFERENCE_CONFIRM_FRAMES = 3

# --- REFERENCE IMAGE PATH ---
# Point this at the photo of the steel ruler/scale you want to use as the
# master reference.
REFERENCE_IMAGE_SOURCE = r"C:\Users\Admin\Downloads\steel_ruler_reference.png"

# ─── DAMAGE DETECTION CONFIGURATION ────────────────────────────────────────
DAMAGE_CONFIRM_FRAMES  = 3        # frames that must agree before verdict locks
PASS_COLOR             = (0,  255,  60)   # bright green
DAMAGE_COLOR           = (30,  30, 255)   # red
DAMAGE_FEATURE_COLOR   = (30,  30, 255)
PASS_FEATURE_COLOR     = (0,  230,  60)

# ─── Reference image state ───────────────────────────────────────────────────
reference_image      = None
reference_kp         = None
reference_desc       = None
reference_hist       = None
reference_mask_roi   = None
recent_match_results = []

orb        = cv2.ORB_create(nfeatures=500)
bf_matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)

# ─── Reference feature profile ───────────────────────────────────────────────
# Simplified for the ruler: only overall body length/width are tracked.
# No holes, slots, or other features for this product — pass/fail is based
# purely on whether live length and width match the reference within
# tolerance.
reference_feature_profile = {
    "body_length_mm":    BODY_LENGTH_MM,
    "body_width_mm":     BODY_WIDTH_MM,
}

damage_verdict_buffer  = []   # rolling True/False (True = PASS)
current_damage_reasons = []


# ─── HSV histogram ───────────────────────────────────────────────────────────
def compute_hist(image_bgr):
    hsv  = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [36, 32], [0, 180, 0, 256])
    cv2.normalize(hist, hist, 0, 1, cv2.NORM_MINMAX)
    return hist


# ─── capture_reference ───────────────────────────────────────────────────────
def capture_reference(color_image, object_mask, object_contour):
    global reference_image, reference_kp, reference_desc
    global reference_hist, reference_mask_roi, reference_feature_profile

    if object_contour is None or object_mask is None:
        return False

    x, y, w, h = cv2.boundingRect(object_contour)
    pad = 10
    x1 = max(0, x - pad);  y1 = max(0, y - pad)
    x2 = min(color_image.shape[1], x + w + pad)
    y2 = min(color_image.shape[0], y + h + pad)

    crop      = color_image[y1:y2, x1:x2].copy()
    mask_crop = object_mask[y1:y2, x1:x2].copy()
    if crop.size == 0:
        return False

    gray_crop = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    kp, desc  = orb.detectAndCompute(gray_crop, mask_crop)
    if desc is None or len(kp) < 8:
        return False

    reference_image    = crop
    reference_kp       = kp
    reference_desc     = desc
    reference_hist     = compute_hist(crop)
    reference_mask_roi = (x1, y1, x2 - x1, y2 - y1)

    # Build feature profile so damage detection knows what to expect.
    # (No hole/slot features tracked for this product — length/width only.)
    reference_feature_profile["body_length_mm"] = BODY_LENGTH_MM
    reference_feature_profile["body_width_mm"]  = BODY_WIDTH_MM

    print(f"[INFO] Reference profile: "
          f"length={reference_feature_profile['body_length_mm']}mm, "
          f"width={reference_feature_profile['body_width_mm']}mm")
    return True


# ─── Load helpers ────────────────────────────────────────────────────────────
def load_reference_from_file(path):
    img_bgr = cv2.imread(path)
    if img_bgr is None:
        raise ValueError(f"Could not load image: {path}")
    mask = np.ones(img_bgr.shape[:2], dtype=np.uint8) * 255
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        raise ValueError("No contour in reference image.")
    if not capture_reference(img_bgr, mask, cnts[0]):
        raise ValueError("capture_reference failed — too few features.")
    print(f"[INFO] Reference loaded from file: {path}")
    return True


def load_reference_from_url(url):
    with urllib.request.urlopen(url) as resp:
        arr = np.asarray(bytearray(resp.read()), dtype=np.uint8)
    img_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise ValueError(f"Could not decode URL image: {url}")
    mask = np.ones(img_bgr.shape[:2], dtype=np.uint8) * 255
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        raise ValueError("No contour in reference image.")
    if not capture_reference(img_bgr, mask, cnts[0]):
        raise ValueError("capture_reference failed — too few features.")
    print(f"[INFO] Reference loaded from URL: {url}")
    return True


def load_reference_auto(source):
    if source.lower().startswith(("http://", "https://")):
        return load_reference_from_url(source)
    return load_reference_from_file(source)


# ─── Reference matching ──────────────────────────────────────────────────────
def is_reference_match(color_image, object_mask, object_contour):
    if reference_desc is None or object_contour is None:
        return False
    x, y, w, h = cv2.boundingRect(object_contour)
    pad = 10
    x1 = max(0, x - pad);  y1 = max(0, y - pad)
    x2 = min(color_image.shape[1], x + w + pad)
    y2 = min(color_image.shape[0], y + h + pad)
    crop      = color_image[y1:y2, x1:x2].copy()
    mask_crop = object_mask[y1:y2, x1:x2].copy()
    if crop.size == 0:
        return False
    gray_crop = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    kp, desc  = orb.detectAndCompute(gray_crop, mask_crop)

    feat_score = 0.0
    if desc is not None and len(kp) >= 4:
        try:
            matches = sorted(bf_matcher.match(reference_desc, desc),
                             key=lambda m: m.distance)
            top = matches[:REFERENCE_TOP_MATCHES]
            if matches:
                feat_score = len([m for m in top if m.distance < 55]) / max(
                    len(reference_kp), len(kp), 1)
        except cv2.error:
            pass

    hist_score = 0.0
    if reference_hist is not None:
        hist_score = max(0.0, float(
            cv2.compareHist(reference_hist, compute_hist(crop), cv2.HISTCMP_CORREL)))

    return (feat_score >= REFERENCE_MATCH_RATIO) or (hist_score >= REFERENCE_HIST_SIMILARITY)


def rolling_match(current_result):
    recent_match_results.append(current_result)
    if len(recent_match_results) > REFERENCE_CONFIRM_FRAMES:
        recent_match_results.pop(0)
    return all(recent_match_results) and len(recent_match_results) == REFERENCE_CONFIRM_FRAMES


# ═══════════════════════════════════════════════════════════════════════════════
#  DAMAGE DETECTION  (steel ruler / scale version)
# ═══════════════════════════════════════════════════════════════════════════════

def analyse_damage(live_length_mm=None, live_width_mm=None):
    """
    Compare live length/width measurements against the reference ruler.

    Checks:
      1. LENGTH — live length must be within ±LENGTH_TOLERANCE_MM of
                  BODY_LENGTH_MM in EITHER direction (too long or too
                  short both fail) -> DAMAGE
      2. WIDTH  — live width must be within ±WIDTH_TOLERANCE_MM of
                  BODY_WIDTH_MM -> DAMAGE

    Returns (verdict, reasons).
      verdict : "PASS" | "DAMAGE" | "UNKNOWN"
      reasons : list[str]
    """
    reasons = []

    if live_length_mm is None and live_width_mm is None:
        return "UNKNOWN", []

    # ── LENGTH check (both directions — too long or too short fails) ────────
    if live_length_mm is not None:
        diff = live_length_mm - BODY_LENGTH_MM
        if abs(diff) > LENGTH_TOLERANCE_MM:
            direction = "LONG" if diff > 0 else "SHORT"
            reasons.append(
                f"LENGTH {live_length_mm:.1f}mm {direction} "
                f"(ref {BODY_LENGTH_MM:.0f}mm \u00b1{LENGTH_TOLERANCE_MM:.0f}mm)")

    # ── WIDTH check ────────────────────────────────────────────────────────
    if live_width_mm is not None:
        diffw = live_width_mm - BODY_WIDTH_MM
        if abs(diffw) > WIDTH_TOLERANCE_MM:
            direction = "WIDE" if diffw > 0 else "NARROW"
            reasons.append(
                f"WIDTH {live_width_mm:.1f}mm {direction} "
                f"(ref {BODY_WIDTH_MM:.0f}mm \u00b1{WIDTH_TOLERANCE_MM:.0f}mm)")

    verdict = "PASS" if not reasons else "DAMAGE"
    return verdict, reasons


def rolling_damage_verdict(is_pass):
    damage_verdict_buffer.append(is_pass)
    if len(damage_verdict_buffer) > DAMAGE_CONFIRM_FRAMES:
        damage_verdict_buffer.pop(0)
    if len(damage_verdict_buffer) < DAMAGE_CONFIRM_FRAMES:
        return "UNKNOWN"
    return "PASS" if all(damage_verdict_buffer) else "DAMAGE"


def draw_damage_verdict_banner(image, verdict, reasons):
    """Large banner at top: green PASS or red DAMAGE + reason list."""
    if verdict == "UNKNOWN":
        return
    is_pass      = (verdict == "PASS")
    bar_color    = PASS_COLOR   if is_pass else DAMAGE_COLOR
    fill_color   = (10, 50, 10) if is_pass else (10, 10, 60)
    label        = "  PASS" if is_pass else "  DAMAGE DETECTED"
    bar_h = 46

    overlay = image.copy()
    cv2.rectangle(overlay, (0, 0), (image.shape[1], bar_h), fill_color, cv2.FILLED)
    cv2.addWeighted(overlay, 0.75, image, 0.25, 0, image)
    cv2.rectangle(image, (0, 0), (image.shape[1], bar_h), bar_color, 2)

    # Tick / cross icon
    icon = "+" if is_pass else "X"
    draw_text_outlined(image, icon, (10, 32), bar_color, font_scale=0.9, thickness=2)

    # Verdict text centred
    fs  = 0.78
    tsz = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, fs, 2)[0]
    tx  = (image.shape[1] - tsz[0]) // 2
    draw_text_outlined(image, label, (tx, 31), bar_color, font_scale=fs, thickness=2)

    # Damage reasons shown below banner, right side
    if not is_pass and reasons:
        ry = bar_h + 18
        for r in reasons[:5]:
            draw_text_outlined(image, f"! {r}",
                               (image.shape[1] - 350, ry),
                               DAMAGE_COLOR, font_scale=0.40, thickness=1)
            ry += 19


# ─── Drawing helpers ─────────────────────────────────────────────────────────
def draw_text_outlined(image, text, origin, color, font_scale=0.52, thickness=1):
    cv2.putText(image, text, origin, cv2.FONT_HERSHEY_SIMPLEX, font_scale,
                (0, 0, 0), thickness + 3, cv2.LINE_AA)
    cv2.putText(image, text, origin, cv2.FONT_HERSHEY_SIMPLEX, font_scale,
                color, thickness + 1, cv2.LINE_AA)


def draw_info_panel(image, lines, top_left, width, title=None):
    if not lines and not title:
        return
    x0, y0     = top_left
    line_height = 24
    header_h   = 28 if title else 0
    panel_h    = header_h + max(1, len(lines)) * line_height + 14
    x1 = min(image.shape[1] - 10, x0 + width)
    y1 = min(image.shape[0] - 10, y0 + panel_h)
    overlay = image.copy()
    cv2.rectangle(overlay, (x0, y0), (x1, y1), (20, 20, 20), cv2.FILLED)
    cv2.rectangle(overlay, (x0, y0), (x1, y1), (90, 90, 90), 1)
    cv2.addWeighted(overlay, 0.68, image, 0.32, 0, image)
    y = y0 + 22
    if title:
        draw_text_outlined(image, title, (x0 + 10, y), (255, 255, 255),
                           font_scale=0.58, thickness=1)
        y += header_h
    for item in lines:
        text, color, fs = item if len(item) == 3 else (*item, 0.50)
        draw_text_outlined(image, text, (x0 + 10, y), color,
                           font_scale=fs, thickness=1)
        y += line_height


def draw_reference_thumbnail(image, ref_img, pos=(10, 10), size=100):
    if ref_img is None:
        return
    h_ref, w_ref = ref_img.shape[:2]
    scale = size / max(h_ref, w_ref, 1)
    tw = max(1, int(w_ref * scale));  th = max(1, int(h_ref * scale))
    thumb = cv2.resize(ref_img, (tw, th))
    x0, y0 = pos;  x1, y1 = x0 + tw, y0 + th
    if x1 > image.shape[1] or y1 > image.shape[0]:
        return
    image[y0:y1, x0:x1] = thumb
    cv2.rectangle(image, (x0, y0), (x1, y1), (0, 200, 255), 1)
    draw_text_outlined(image, "REF", (x0 + 2, y0 + 12), (0, 200, 255), font_scale=0.38)


def draw_inline_label(image, p1, p2, label, color=OBJECT_CONTOUR_COLOR):
    p1 = np.asarray(p1, dtype=np.float32)
    p2 = np.asarray(p2, dtype=np.float32)
    mid    = 0.5 * (p1 + p2)
    vec    = p2 - p1
    length = float(np.linalg.norm(vec))
    if length <= 1e-6:
        return
    unit      = vec / length
    normal    = np.array([-unit[1], unit[0]], dtype=np.float32)
    label_pos = mid + normal * 8.0
    cv2.line(image, tuple(np.round(p1).astype(int)),
             tuple(np.round(p2).astype(int)), color, 1, cv2.LINE_AA)
    draw_text_outlined(image, label, tuple(np.round(label_pos).astype(int)),
                       color, font_scale=0.45, thickness=1)


# ─── Depth helpers ───────────────────────────────────────────────────────────
def sample_depth_median(depth_frame, px, py, radius=3):
    fw, fh = int(depth_frame.get_width()), int(depth_frame.get_height())
    values = []
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            x, y = int(px + dx), int(py + dy)
            if 0 <= x < fw and 0 <= y < fh:
                d = float(depth_frame.get_distance(x, y))
                if d > 0:
                    values.append(d)
    return float(np.median(np.asarray(values, dtype=np.float32))) if values else None


def point3d_from_pixel(depth_frame, px, py, radius=2):
    d = sample_depth_median(depth_frame, px, py, radius=radius)
    if d is None:
        return None
    return np.asarray(
        rs.rs2_deproject_pixel_to_point(COLOR_INTRINSICS, [float(px), float(py)], float(d)),
        dtype=np.float32)


def distance_mm_3d(depth_frame, p1, p2, radius=2):
    a = point3d_from_pixel(depth_frame, int(round(p1[0])), int(round(p1[1])), radius)
    b = point3d_from_pixel(depth_frame, int(round(p2[0])), int(round(p2[1])), radius)
    if a is None or b is None:
        return None
    return float(np.linalg.norm(b - a) * 1000.0)


# ─── Geometry helpers ────────────────────────────────────────────────────────
def main_body_long_bounds_from_mask(object_mask, origin, axis_long, axis_short, bins=180):
    ys, xs = np.nonzero(object_mask)
    if len(xs) < 100:
        return None, None
    points     = np.column_stack((xs, ys)).astype(np.float32)
    rel        = points - origin
    proj_long  = rel @ axis_long
    proj_short = rel @ axis_short
    min_l, max_l = float(np.min(proj_long)), float(np.max(proj_long))
    if max_l <= min_l:
        return None, None
    edges  = np.linspace(min_l, max_l, bins + 1, dtype=np.float32)
    widths = np.full(bins, np.nan, dtype=np.float32)
    idx    = np.clip(np.digitize(proj_long, edges) - 1, 0, bins - 1)
    for b in range(bins):
        m = idx == b
        if np.any(m):
            widths[b] = float(np.max(proj_short[m]) - np.min(proj_short[m]))
    valid = np.isfinite(widths)
    if np.count_nonzero(valid) < 20:
        return None, None
    vi    = np.where(valid)[0]
    ws    = np.convolve(
        np.interp(np.arange(bins), vi, widths[vi]).astype(np.float32),
        np.ones(7) / 7.0, mode="same")
    cs, ce   = int(0.35 * bins), int(0.65 * bins)
    baseline = float(np.median(ws[cs:ce]))
    if baseline <= 0:
        return None, None
    stable = (ws >= baseline * 0.88) & (ws <= baseline * 1.12)
    stable = np.convolve(stable.astype(np.uint8), np.ones(5, dtype=np.uint8), mode="same") >= 3
    anc    = np.where(stable[cs:ce])[0]
    anchor = cs + int(anc[anc.size // 2]) if anc.size else bins // 2
    left, right = anchor, anchor
    while left > 0 and stable[left - 1]:       left  -= 1
    while right < bins - 1 and stable[right+1]: right += 1
    if right - left < max(20, bins // 6):
        return None, None
    return float(edges[left]), float(edges[right + 1])


def body_endpoints_from_mask(object_mask, origin, axis_long, axis_short):
    ys, xs = np.nonzero(object_mask)
    if len(xs) < 50:
        return None, None, None
    points     = np.column_stack((xs, ys)).astype(np.float32)
    rel        = points - origin
    proj_long  = rel @ axis_long
    proj_short = rel @ axis_short
    slo = float(np.percentile(proj_short, 35.0))
    shi = float(np.percentile(proj_short, 65.0))
    cm  = (proj_short >= slo) & (proj_short <= shi)
    if np.count_nonzero(cm) < 20:
        cm = np.ones(len(points), dtype=bool)
    cp, cl = points[cm], proj_long[cm]
    if len(cp) < 10:
        return None, None, None
    mlo, mhi = main_body_long_bounds_from_mask(object_mask, origin, axis_long, axis_short)
    if mlo is not None:
        mm = (cl >= mlo) & (cl <= mhi)
        if np.count_nonzero(mm) >= 20:
            cp, cl = cp[mm], cl[mm]
    nb    = min(320, max(80, len(cp) // 20))
    h, e  = np.histogram(cl, bins=nb)
    nz    = h[h > 0]
    if len(nz) > 0:
        dt = max(5, int(np.median(nz) * 0.45))
        db = h >= dt
        if np.any(db):
            db  = np.convolve(db.astype(np.uint8), np.ones(5, dtype=np.uint8), mode="same") > 0
            bid = np.clip(np.digitize(cl, e[1:-1], right=False), 0, len(h) - 1)
            dm  = db[bid]
            if np.count_nonzero(dm) >= 20:
                cp, cl = cp[dm], cl[dm]
    llo = float(np.percentile(cl, 2.0));  lhi = float(np.percentile(cl, 98.0))
    return cp[int(np.argmin(np.abs(cl - llo)))], cp[int(np.argmin(np.abs(cl - lhi)))], float(lhi - llo)


def body_width_endpoints_from_mask(object_mask, origin, axis_long, axis_short):
    ys, xs = np.nonzero(object_mask)
    if len(xs) < 50:
        return None, None, None
    points     = np.column_stack((xs, ys)).astype(np.float32)
    rel        = points - origin
    proj_long  = rel @ axis_long
    proj_short = rel @ axis_short
    llo = float(np.percentile(proj_long, 45.0));  lhi = float(np.percentile(proj_long, 55.0))
    cm  = (proj_long >= llo) & (proj_long <= lhi)
    if np.count_nonzero(cm) < 20:
        llo = float(np.percentile(proj_long, 40.0));  lhi = float(np.percentile(proj_long, 60.0))
        cm  = (proj_long >= llo) & (proj_long <= lhi)
    if np.count_nonzero(cm) < 20:
        cm = np.ones(len(points), dtype=bool)
    cp, cs_ = points[cm], proj_short[cm]
    if len(cp) < 10:
        return None, None, None
    nb    = min(120, max(40, len(cp) // 20))
    h, e  = np.histogram(cs_, bins=nb)
    nz    = h[h > 0]
    if len(nz) > 0:
        dt = max(3, int(np.median(nz) * 0.35))
        db = h >= dt
        if np.any(db):
            db  = np.convolve(db.astype(np.uint8), np.ones(3, dtype=np.uint8), mode="same") > 0