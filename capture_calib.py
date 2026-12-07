
import argparse
import os
import time

import cv2


def parse_board(s):
    c, r = s.lower().split("x")
    return int(c), int(r)


def open_source(s):
    return cv2.VideoCapture(int(s) if s.isdigit() else s)


def read_pair(cap, cap_r, swap):
    ok, f = cap.read()
    if not ok:
        return None
    if cap_r is not None:
        ok, g = cap_r.read()
        if not ok:
            return None
        left, right = f, g
    else:
        w = f.shape[1] // 2
        left, right = f[:, :w], f[:, w:2 * w]
    return (right, left) if swap else (left, right)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True, help="indeks kamera (0,1,..) atau path video")
    ap.add_argument("--source-right", default=None, help="sumber kanan jika kamera kiri/kanan terpisah")
    ap.add_argument("--board", default="9x6", help="jumlah sudut DALAM chessboard, kolom x baris (default 9x6)")
    ap.add_argument("--out", default="calib_images")
    ap.add_argument("--width", type=int, default=0, help="lebar frame kamera (total, termasuk kiri+kanan)")
    ap.add_argument("--height", type=int, default=0)
    ap.add_argument("--swap", action="store_true", help="tukar kiri/kanan")
    ap.add_argument("--auto", action="store_true", help="simpan otomatis tiap --interval detik saat terdeteksi")
    ap.add_argument("--interval", type=float, default=2.0)
    args = ap.parse_args()

    board = parse_board(args.board)
    os.makedirs(args.out, exist_ok=True)
    n = len([f for f in os.listdir(args.out) if f.startswith("left_")])

    cap = open_source(args.source)
    cap_r = open_source(args.source_right) if args.source_right else None
    if not cap.isOpened():
        raise SystemExit("Sumber tidak bisa dibuka: %s" % args.source)
    if args.width:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    if args.height:
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)

    flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_FAST_CHECK
    last_save, paused, pair = 0.0, False, None
    while True:
        if not paused or pair is None:
            pair = read_pair(cap, cap_r, args.swap)
            if pair is None:
                print("Sumber habis / gagal membaca frame.")
                break
        left, right = pair
        gl = cv2.cvtColor(left, cv2.COLOR_BGR2GRAY)
        gr = cv2.cvtColor(right, cv2.COLOR_BGR2GRAY)
        fl, cl = cv2.findChessboardCorners(gl, board, flags)
        fr, cr = cv2.findChessboardCorners(gr, board, flags)
        both = bool(fl and fr)

        vl, vr = left.copy(), right.copy()
        if fl:
            cv2.drawChessboardCorners(vl, board, cl, fl)
        if fr:
            cv2.drawChessboardCorners(vr, board, cr, fr)
        vis = cv2.hconcat([vl, vr])
        scale = min(1.0, 1400.0 / vis.shape[1])
        vis = cv2.resize(vis, None, fx=scale, fy=scale)
        color = (0, 200, 0) if both else (0, 0, 255)
        cv2.putText(vis, "tersimpan: %d | %s" % (n, "TERDETEKSI (SPASI=simpan)" if both else "tidak lengkap"),
                    (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        cv2.imshow("capture kalibrasi", vis)

        key = cv2.waitKey(1 if not paused else 30) & 0xFF
        save = False
        if key in (27, ord("q")):
            break
        if key == ord("p"):
            paused = not paused
        if key == 32:
            save = both
            if not both:
                print("Chessboard belum terdeteksi di kedua gambar, tidak disimpan.")
        if args.auto and both and time.time() - last_save > args.interval:
            save = True
        if save:
            cv2.imwrite(os.path.join(args.out, "left_%03d.png" % n), left)
            cv2.imwrite(os.path.join(args.out, "right_%03d.png" % n), right)
            n += 1
            last_save = time.time()
            print("Disimpan pasangan ke-%d" % n)

    cap.release()
    if cap_r is not None:
        cap_r.release()
    cv2.destroyAllWindows()
    print("Selesai. %d pasangan ada di folder '%s'." % (n, args.out))


if __name__ == "__main__":
    main()
