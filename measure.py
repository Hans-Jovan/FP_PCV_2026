
import argparse
import csv
import json
import os
import sys

import cv2
import numpy as np


# ------------------------------------------------------------------ sumber video
class StereoSource:
    def __init__(self, video, video_right=None, swap=False):
        self.cap = cv2.VideoCapture(video)
        if not self.cap.isOpened():
            sys.exit("Video tidak bisa dibuka: %s" % video)
        self.cap_r = None
        if video_right:
            self.cap_r = cv2.VideoCapture(video_right)
            if not self.cap_r.isOpened():
                sys.exit("Video kanan tidak bisa dibuka: %s" % video_right)
        self.swap = swap
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.fps = fps if fps and fps > 0 else 30.0

    def read(self):
        ok, f = self.cap.read()
        if not ok:
            return None
        if self.cap_r is not None:
            ok, g = self.cap_r.read()
            if not ok:
                return None
            left, right = f, g
        else:
            w = f.shape[1] // 2
            left, right = f[:, :w], f[:, w:2 * w]
        return (right, left) if self.swap else (left, right)


# ------------------------------------------------------------------ rectification
def build_maps(c):
    size = (int(c["size"][0]), int(c["size"][1]))
    m1 = cv2.initUndistortRectifyMap(c["K1"], c["D1"], c["R1"], c["P1"], size, cv2.CV_32FC1)
    m2 = cv2.initUndistortRectifyMap(c["K2"], c["D2"], c["R2"], c["P2"], size, cv2.CV_32FC1)
    return m1, m2


def rectify(img, m):
    return cv2.remap(img, m[0], m[1], cv2.INTER_LINEAR)


def orb_matches(a, b, n=400):
    orb = cv2.ORB_create(3000)
    ga, gb = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY), cv2.cvtColor(b, cv2.COLOR_BGR2GRAY)
    ka, da = orb.detectAndCompute(ga, None)
    kb, db = orb.detectAndCompute(gb, None)
    if da is None or db is None:
        return []
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    ms = sorted(bf.match(da, db), key=lambda m: m.distance)[:n]
    return [(ka[m.queryIdx].pt, kb[m.trainIdx].pt) for m in ms]


def rectification_evidence(L, R, m1, m2):
    """Bukti rectification: titik yang sama harus berada pada baris yang sama."""
    Lr, Rr = rectify(L, m1), rectify(R, m2)

    def stat(pairs):
        if not pairs:
            return float("nan"), float("nan")
        dy = np.array([abs(p[1] - q[1]) for p, q in pairs])
        return float(np.median(dy)), float(np.mean(dy <= 1.0) * 100)

    before = stat(orb_matches(L, R))
    pairs_after = orb_matches(Lr, Rr)
    after = stat(pairs_after)

    vis = cv2.hconcat([Lr, Rr])
    H, W = Lr.shape[:2]
    for y in range(0, H, max(16, H // 14)):
        cv2.line(vis, (0, y), (2 * W, y), (0, 255, 0), 1)
    good = [(p, q) for p, q in pairs_after if abs(p[1] - q[1]) <= 1.0 and p[0] - q[0] > 2]
    step = max(1, len(good) // 10)
    palette = [(0, 0, 255), (255, 0, 0), (0, 165, 255), (255, 0, 255), (0, 255, 255)]
    for i, (p, q) in enumerate(good[::step][:10]):
        col = palette[i % len(palette)]
        cv2.circle(vis, (int(p[0]), int(p[1])), 6, col, 2)
        cv2.circle(vis, (int(q[0]) + W, int(q[1])), 6, col, 2)
        cv2.line(vis, (int(p[0]), int(p[1])), (int(q[0]) + W, int(q[1])), col, 1)
    return {"median_dy_before": before[0], "pct_dy_le_1px_before": before[1],
            "median_dy_after": after[0], "pct_dy_le_1px_after": after[1]}, vis


# ------------------------------------------------------------------ disparity & 3D
def make_matcher(num_disp, block):
    num_disp = max(16, (num_disp // 16) * 16)
    block = block if block % 2 == 1 else block + 1
    return cv2.StereoSGBM_create(
        minDisparity=0, numDisparities=num_disp, blockSize=block,
        P1=8 * block * block, P2=32 * block * block, disp12MaxDiff=1,
        uniquenessRatio=10, speckleWindowSize=100, speckleRange=2,
        preFilterCap=63, mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY), num_disp


def disparity_points(matcher, Lr, Rr, Q, max_z):
    gl, gr = cv2.cvtColor(Lr, cv2.COLOR_BGR2GRAY), cv2.cvtColor(Rr, cv2.COLOR_BGR2GRAY)
    disp = matcher.compute(gl, gr).astype(np.float32) / 16.0
    pts = cv2.reprojectImageTo3D(disp, Q)           # X,Y,Z dalam cm (sistem kamera kiri ter-rectify)
    valid = (disp > 1.0) & np.isfinite(pts).all(axis=2) & (pts[:, :, 2] > 0) & (pts[:, :, 2] < max_z)
    return disp, pts, valid


# ------------------------------------------------------------------ deteksi / tracking
def detect_person(img, hog):
    h, w = img.shape[:2]
    scale = 640.0 / w if w > 640 else 1.0
    small = cv2.resize(img, None, fx=scale, fy=scale) if scale != 1.0 else img
    rects, _ = hog.detectMultiScale(small, winStride=(8, 8), padding=(8, 8), scale=1.05)
    if len(rects) == 0:
        return None
    r = max(rects, key=lambda r: r[2] * r[3])
    return tuple(int(v / scale) for v in r)


def make_tracker(frame, box):
    for name in ("TrackerCSRT_create", "TrackerKCF_create", "TrackerMIL_create"):
        f = getattr(cv2, name, None)
        if f is None:
            continue
        try:
            t = f()
            t.init(frame, tuple(int(v) for v in box))
            return t
        except Exception:
            continue
    return None


def update_box(tracker, frame, last):
    if tracker is None:
        return last
    ok, b = tracker.update(frame)
    return tuple(int(v) for v in b) if ok else last


def pick_roi(img, title):
    box = cv2.selectROI(title, img.copy(), showCrosshair=False)
    cv2.destroyWindow(title)
    return None if box[2] == 0 or box[3] == 0 else tuple(int(v) for v in box)


def clip_box(box, W, H):
    x, y, w, h = box
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(W, x + w), min(H, y + h)
    return x0, y0, x1, y1


def pick_component(mask, core):
    """Komponen terhubung terbesar di area 'core' (cy0,cy1,cx0,cx1)."""
    m = mask.astype(np.uint8) * 255
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)
    _, lab = cv2.connectedComponents(m)
    cy0, cy1, cx0, cx1 = core
    sub = lab[cy0:cy1, cx0:cx1]
    sub = sub[sub > 0]
    if sub.size == 0:
        return None
    comp = lab == np.bincount(sub).argmax()
    return comp & mask


# ------------------------------------------------------------------ pengukuran
def measure_person(pts, valid, box, thr):
    H, W = valid.shape
    x0, y0, x1, y1 = clip_box(box, W, H)
    w, h = x1 - x0, y1 - y0
    if w < 20 or h < 40:
        return None
    # inti badan (torso) untuk estimasi jarak
    cx0, cx1 = int(x0 + 0.35 * w), int(x0 + 0.65 * w)
    cy0, cy1 = int(y0 + 0.25 * h), int(y0 + 0.60 * h)
    zc = pts[cy0:cy1, cx0:cx1, 2][valid[cy0:cy1, cx0:cx1]]
    if zc.size < 50:
        return None
    zp = float(np.median(zc))
    # wilayah pencarian sedikit lebih besar dari kotak
    mx, my = int(0.25 * w), int(0.20 * h)
    rx0, ry0 = max(0, x0 - mx), max(0, y0 - my)
    rx1, ry1 = min(W, x1 + mx), min(H, y1 + my)
    ptsr, valr = pts[ry0:ry1, rx0:rx1], valid[ry0:ry1, rx0:rx1]
    mask = valr & (np.abs(ptsr[:, :, 2] - zp) < thr)
    comp = pick_component(mask, (cy0 - ry0, cy1 - ry0, cx0 - rx0, cx1 - rx0))
    if comp is None:
        return None
    rows = np.nonzero(comp.sum(axis=1) >= 3)[0]
    if rows.size < 20:
        return None
    top, bot = int(rows[0]), int(rows[-1])

    def band_point(r0, r1):
        yy, xx = np.nonzero(comp[r0:r1 + 1])
        yy = yy + r0
        return np.median(ptsr[yy, xx], axis=0), (int(np.median(xx)) + rx0, int(np.median(yy)) + ry0)

    pt_top, px_top = band_point(top, min(top + 3, bot))
    pt_bot, px_bot = band_point(max(bot - 3, top), bot)
    ys, xs = np.nonzero(comp)
    return {
        "height": float(np.linalg.norm(pt_top - pt_bot)),   # jarak 3D kepala-kaki (kebal terhadap kemiringan kamera)
        "dist": float(np.median(ptsr[comp][:, 2])),
        "top_px": px_top, "bot_px": px_bot,
        "bbox": (int(xs.min()) + rx0, int(ys.min()) + ry0, int(xs.max()) + rx0, int(ys.max()) + ry0),
        "cut_off": (ry0 + bot) >= H - 3,
    }


def measure_object(pts, valid, box, thr):
    H, W = valid.shape
    x0, y0, x1, y1 = clip_box(box, W, H)
    w, h = x1 - x0, y1 - y0
    if w < 8 or h < 8:
        return None
    ptsr, valr = pts[y0:y1, x0:x1], valid[y0:y1, x0:x1]
    cx0, cx1, cy0, cy1 = w // 4, 3 * w // 4, h // 4, 3 * h // 4
    zc = ptsr[cy0:cy1, cx0:cx1, 2][valr[cy0:cy1, cx0:cx1]]
    if zc.size < 20:
        return None
    zo = float(np.median(zc))
    mask = valr & (np.abs(ptsr[:, :, 2] - zo) < thr)
    comp = pick_component(mask, (cy0, cy1, cx0, cx1))
    if comp is None or comp.sum() < 30:
        return None
    P = ptsr[comp]
    p1, p99 = np.percentile(P, 1, axis=0), np.percentile(P, 99, axis=0)
    ys, xs = np.nonzero(comp)
    return {
        "width": float(p99[0] - p1[0]),     # sumbu X kamera (horizontal)
        "height": float(p99[1] - p1[1]),    # sumbu Y kamera (vertikal)
        "depth": float(p99[2] - p1[2]),     # sumbu Z: hanya ketebalan sisi yang terlihat kamera
        "dist": float(np.median(P[:, 2])),
        "bbox": (int(xs.min()) + x0, int(ys.min()) + y0, int(xs.max()) + x0, int(ys.max()) + y0),
    }


# ------------------------------------------------------------------ tampilan
def annotate(Lr, disp, num_disp, pres, ores, idx):
    vis = Lr.copy()
    fs = max(0.5, Lr.shape[0] / 900.0)
    th = max(1, int(round(fs * 2)))
    if pres:
        x0, y0, x1, y1 = pres["bbox"]
        cv2.rectangle(vis, (x0, y0), (x1, y1), (0, 255, 0), 2)
        cv2.circle(vis, pres["top_px"], 6, (0, 0, 255), -1)
        cv2.circle(vis, pres["bot_px"], 6, (0, 0, 255), -1)
        cv2.putText(vis, "Tinggi %.1f cm | jarak %.0f cm" % (pres["height"], pres["dist"]),
                    (x0, max(20, y0 - 10)), cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 255, 0), th)
    if ores:
        x0, y0, x1, y1 = ores["bbox"]
        cv2.rectangle(vis, (x0, y0), (x1, y1), (0, 165, 255), 2)
        cv2.putText(vis, "L %.1f x T %.1f x D %.1f cm | %.0f cm" % (
            ores["width"], ores["height"], ores["depth"], ores["dist"]),
            (x0, min(vis.shape[0] - 8, y1 + int(26 * fs))), cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 165, 255), th)
    cv2.putText(vis, "frame %d" % idx, (10, int(28 * fs)), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), th)
    d8 = np.clip(disp / num_disp * 255.0, 0, 255).astype(np.uint8)
    dvis = cv2.applyColorMap(d8, cv2.COLORMAP_JET)
    dvis[disp <= 1.0] = 0
    return cv2.hconcat([vis, dvis]), dvis


def parse_roi(s):
    v = [int(float(t)) for t in s.split(",")]
    if len(v) != 4:
        raise argparse.ArgumentTypeError("format x,y,w,h")
    return tuple(v)


def robust(vals):
    a = np.array([v for v in vals if v is not None and np.isfinite(v)], dtype=float)
    if a.size == 0:
        return float("nan"), float("nan"), 0
    return float(np.median(a)), float(np.std(a)), int(a.size)


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True, help="video stereo side-by-side (atau video kiri jika --video-right)")
    ap.add_argument("--video-right", default=None)
    ap.add_argument("--calib", default="stereo_calib.npz")
    ap.add_argument("--out", default="hasil")
    ap.add_argument("--swap", action="store_true", help="tukar kiri/kanan")
    ap.add_argument("--num-disp", type=int, default=128, help="rentang disparity (kelipatan 16)")
    ap.add_argument("--block", type=int, default=5)
    ap.add_argument("--max-z", type=float, default=800.0, help="abaikan titik lebih jauh dari ini (cm)")
    ap.add_argument("--person-thr", type=float, default=30.0, help="toleransi kedalaman segmentasi orang (cm)")
    ap.add_argument("--obj-thr", type=float, default=12.0, help="toleransi kedalaman segmentasi objek (cm)")
    ap.add_argument("--step", type=int, default=1, help="proses tiap N frame")
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--person-roi", type=parse_roi, default=None, help="x,y,w,h di gambar kiri ter-rectify")
    ap.add_argument("--manual-person", action="store_true", help="tandai orang manual di frame pertama")
    ap.add_argument("--obj-roi", type=parse_roi, default=None, help="x,y,w,h objek di gambar kiri ter-rectify")
    ap.add_argument("--no-gui", action="store_true")
    ap.add_argument("--gt-height", type=float, default=None, help="tinggi asli orang (cm)")
    ap.add_argument("--gt-obj", default=None, help="ukuran asli objek: lebar,tinggi,tebal (cm)")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    c = dict(np.load(args.calib))
    size = (int(c["size"][0]), int(c["size"][1]))
    m1, m2 = build_maps(c)
    src = StereoSource(args.video, args.video_right, args.swap)

    first = src.read()
    if first is None:
        sys.exit("Tidak ada frame di video.")
    L0, R0 = first
    if (L0.shape[1], L0.shape[0]) != size:
        sys.exit("Ukuran frame kiri %dx%d != ukuran kalibrasi %dx%d. Rekam dengan resolusi yang sama "
                 "dengan saat kalibrasi." % (L0.shape[1], L0.shape[0], size[0], size[1]))

    # ---- 2) bukti rectification
    ev, vis = rectification_evidence(L0, R0, m1, m2)
    cv2.imwrite(os.path.join(args.out, "rectification_check.png"), vis)
    print("[Rectification] median |dy| titik cocok: sebelum %.2f px -> sesudah %.2f px; "
          "titik dengan |dy|<=1px: %.0f%% -> %.0f%%" % (
              ev["median_dy_before"], ev["median_dy_after"],
              ev["pct_dy_le_1px_before"], ev["pct_dy_le_1px_after"]))
    print("  gambar bukti: %s" % os.path.join(args.out, "rectification_check.png"))

    matcher, num_disp = make_matcher(args.num_disp, args.block)
    hog = cv2.HOGDescriptor()
    hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())

    # ---- inisialisasi ROI
    Lr0 = rectify(L0, m1)
    person_box = args.person_roi
    if person_box is None and args.manual_person:
        if args.no_gui:
            sys.exit("--manual-person butuh GUI; gunakan --person-roi.")
        person_box = pick_roi(Lr0, "Pilih ORANG (ENTER = OK)")
    person_tracker = make_tracker(Lr0, person_box) if person_box else None
    person_auto = person_box is None

    obj_box = args.obj_roi
    if obj_box is None:
        if args.no_gui:
            sys.exit("Beri --obj-roi x,y,w,h bila memakai --no-gui.")
        obj_box = pick_roi(Lr0, "Pilih OBJEK yang dipegang (ENTER = OK)")
    if obj_box is None:
        sys.exit("ROI objek wajib.")
    obj_tracker = make_tracker(Lr0, obj_box)

    writer = None
    rows, last_p, last_o = [], person_box, obj_box
    idx, saved_sample = 0, False
    pending = first
    while pending is not None:
        if idx % args.step == 0:
            L, R = pending
            Lr, Rr = rectify(L, m1), rectify(R, m2)
            disp, pts, valid = disparity_points(matcher, Lr, Rr, c["Q"], args.max_z)

            if person_auto:
                b = detect_person(Lr, hog)
                last_p = b if b is not None else last_p
            else:
                last_p = update_box(person_tracker, Lr, last_p)
            last_o = update_box(obj_tracker, Lr, last_o)

            pres = measure_person(pts, valid, last_p, args.person_thr) if last_p else None
            ores = measure_object(pts, valid, last_o, args.obj_thr) if last_o else None
            rows.append({
                "frame": idx,
                "person_height_cm": pres["height"] if pres else float("nan"),
                "person_dist_cm": pres["dist"] if pres else float("nan"),
                "obj_width_cm": ores["width"] if ores else float("nan"),
                "obj_height_cm": ores["height"] if ores else float("nan"),
                "obj_depth_cm": ores["depth"] if ores else float("nan"),
                "obj_dist_cm": ores["dist"] if ores else float("nan"),
            })
            if pres and pres["cut_off"] and idx % 30 == 0:
                print("  frame %d: kaki terpotong di tepi gambar -> tinggi bisa terlalu kecil" % idx)

            full, dvis = annotate(Lr, disp, num_disp, pres, ores, idx)
            if not saved_sample and pres and ores:
                cv2.imwrite(os.path.join(args.out, "sample_annotated.png"), full[:, :Lr.shape[1]])
                cv2.imwrite(os.path.join(args.out, "sample_disparity.png"), dvis)
                saved_sample = True
            if writer is None:
                writer = cv2.VideoWriter(os.path.join(args.out, "hasil.mp4"),
                                         cv2.VideoWriter_fourcc(*"mp4v"),
                                         max(1.0, src.fps / args.step), (full.shape[1], full.shape[0]))
            writer.write(full)
            if not args.no_gui:
                show = cv2.resize(full, None, fx=min(1.0, 1500.0 / full.shape[1]), fy=min(1.0, 1500.0 / full.shape[1]))
                cv2.imshow("hasil (q = berhenti)", show)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            if idx % 30 == 0:
                print("  frame %d: tinggi=%.1f cm, jarak=%.0f cm | objek %.1f x %.1f cm" % (
                    idx, rows[-1]["person_height_cm"], rows[-1]["person_dist_cm"],
                    rows[-1]["obj_width_cm"], rows[-1]["obj_height_cm"]))
        pending = src.read()
        idx += 1
        if args.max_frames and idx >= args.max_frames:
            break
    if writer:
        writer.release()
    cv2.destroyAllWindows()
    if not rows:
        sys.exit("Tidak ada frame yang diproses.")

    # ---- ringkasan
    with open(os.path.join(args.out, "hasil_per_frame.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)

    keys = ["person_height_cm", "person_dist_cm", "obj_width_cm", "obj_height_cm", "obj_depth_cm", "obj_dist_cm"]
    summ = {k: robust([r[k] for r in rows]) for k in keys}
    print("\n=== RINGKASAN (median seluruh frame valid) ===")
    labels = {"person_height_cm": "Tinggi orang", "person_dist_cm": "Jarak orang (Z)",
              "obj_width_cm": "Objek: lebar", "obj_height_cm": "Objek: tinggi",
              "obj_depth_cm": "Objek: tebal (sisi terlihat)", "obj_dist_cm": "Jarak objek (Z)"}
    for k in keys:
        m, s, n = summ[k]
        print("%-30s %8.2f cm  (std %.2f, n=%d frame)" % (labels[k], m, s, n))

    # ---- 5) evaluasi
    evals = []
    if args.gt_height is not None:
        evals.append(("Tinggi orang", summ["person_height_cm"][0], args.gt_height))
    if args.gt_obj:
        gw, gh, gd = [float(t) for t in args.gt_obj.split(",")]
        evals += [("Objek: lebar", summ["obj_width_cm"][0], gw),
                  ("Objek: tinggi", summ["obj_height_cm"][0], gh),
                  ("Objek: tebal", summ["obj_depth_cm"][0], gd)]
    result = {"rectification": ev, "summary": {k: {"median": v[0], "std": v[1], "n": v[2]} for k, v in summ.items()},
              "evaluation": []}
    if evals:
        print("\n=== EVALUASI vs UKURAN ASLI ===")
        print("%-16s %10s %10s %10s %9s" % ("Aspek", "Program", "Asli", "Selisih", "Error %"))
        for name, pred, gt in evals:
            diff = pred - gt
            pct = abs(diff) / gt * 100.0
            print("%-16s %9.2f  %9.2f  %+9.2f  %8.2f" % (name, pred, gt, diff, pct))
            result["evaluation"].append({"aspek": name, "program_cm": pred, "asli_cm": gt,
                                         "selisih_cm": diff, "error_persen": pct})
    with open(os.path.join(args.out, "ringkasan.json"), "w") as f:
        json.dump(result, f, indent=2)
    print("\nOutput di folder '%s': hasil.mp4, hasil_per_frame.csv, ringkasan.json, "
          "rectification_check.png, sample_annotated.png, sample_disparity.png" % args.out)


if __name__ == "__main__":
    main()
