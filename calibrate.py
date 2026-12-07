
import argparse
import glob
import os
import sys

import cv2
import numpy as np


def parse_board(s):
    c, r = s.lower().split("x")
    return int(c), int(r)


def view_errors(objpoints, imgpoints, rvecs, tvecs, K, D):
    errs = []
    for op, ip, r, t in zip(objpoints, imgpoints, rvecs, tvecs):
        proj, _ = cv2.projectPoints(op, r, t, K, D)
        d = ip.reshape(-1, 2) - proj.reshape(-1, 2)
        errs.append(float(np.sqrt(np.mean(np.sum(d ** 2, axis=1)))))
    return errs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", default="calib_images")
    ap.add_argument("--board", default="9x6", help="sudut dalam: kolom x baris")
    ap.add_argument("--square", type=float, required=True, help="sisi satu kotak chessboard (cm)")
    ap.add_argument("--out", default="stereo_calib.npz")
    args = ap.parse_args()

    cols, rows = parse_board(args.board)
    board = (cols, rows)
    objp = np.zeros((cols * rows, 3), np.float32)
    objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * args.square

    lefts = sorted(glob.glob(os.path.join(args.images, "left_*.png")))
    rights = sorted(glob.glob(os.path.join(args.images, "right_*.png")))
    if not lefts or len(lefts) != len(rights):
        sys.exit("Butuh pasangan left_*.png dan right_*.png dengan jumlah sama di '%s'." % args.images)

    crit_sub = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 1e-4)
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
    objpoints, ptsL, ptsR, names = [], [], [], []
    size = None
    for fl, fr in zip(lefts, rights):
        a, b = cv2.imread(fl), cv2.imread(fr)
        ga, gb = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY), cv2.cvtColor(b, cv2.COLOR_BGR2GRAY)
        if size is None:
            size = (ga.shape[1], ga.shape[0])
        if (ga.shape[1], ga.shape[0]) != size or (gb.shape[1], gb.shape[0]) != size:
            print("  lewati (ukuran beda):", os.path.basename(fl))
            continue
        oka, ca = cv2.findChessboardCorners(ga, board, flags)
        okb, cb = cv2.findChessboardCorners(gb, board, flags)
        if not (oka and okb):
            print("  lewati (chessboard tidak terdeteksi di kedua gambar):", os.path.basename(fl))
            continue
        ca = cv2.cornerSubPix(ga, ca, (11, 11), (-1, -1), crit_sub)
        cb = cv2.cornerSubPix(gb, cb, (11, 11), (-1, -1), crit_sub)
        objpoints.append(objp)
        ptsL.append(ca)
        ptsR.append(cb)
        names.append(os.path.basename(fl))

    print("Pasangan valid: %d dari %d" % (len(objpoints), len(lefts)))
    if len(objpoints) < 10:
        sys.exit("Terlalu sedikit pasangan valid (<10). Ambil lebih banyak gambar dengan variasi posisi/sudut.")

    # ---- 1) kalibrasi tiap kamera ----
    # k3 dikunci (0): lebih stabil untuk lensa sudut sedang dan jumlah gambar terbatas
    cflags = cv2.CALIB_FIX_K3
    rmsL, K1, D1, rvL, tvL = cv2.calibrateCamera(objpoints, ptsL, size, None, None, flags=cflags)
    rmsR, K2, D2, rvR, tvR = cv2.calibrateCamera(objpoints, ptsR, size, None, None, flags=cflags)
    print("\n[Kalibrasi kamera kiri]  RMS reproyeksi = %.4f px" % rmsL)
    print("K1 =\n", np.round(K1, 3), "\nD1 =", np.round(D1.ravel(), 5))
    print("\n[Kalibrasi kamera kanan] RMS reproyeksi = %.4f px" % rmsR)
    print("K2 =\n", np.round(K2, 3), "\nD2 =", np.round(D2.ravel(), 5))

    eL = view_errors(objpoints, ptsL, rvL, tvL, K1, D1)
    eR = view_errors(objpoints, ptsR, rvR, tvR, K2, D2)
    worst = sorted(range(len(names)), key=lambda i: -(eL[i] + eR[i]))[:3]
    print("\nGambar dengan error terbesar (pertimbangkan dihapus jika > ~1 px):")
    for i in worst:
        print("  %s  kiri=%.3f px  kanan=%.3f px" % (names[i], eL[i], eR[i]))

    # ---- 2) kalibrasi stereo (intrinsik dikunci) ----
    crit_st = (cv2.TERM_CRITERIA_MAX_ITER + cv2.TERM_CRITERIA_EPS, 100, 1e-5)
    rms_st, K1, D1, K2, D2, R, T, E, F = cv2.stereoCalibrate(
        objpoints, ptsL, ptsR, K1.copy(), D1.copy(), K2.copy(), D2.copy(), size,
        criteria=crit_st, flags=cv2.CALIB_FIX_INTRINSIC)
    baseline = float(np.linalg.norm(T))
    print("\n[Kalibrasi stereo] RMS = %.4f px" % rms_st)
    print("R =\n", np.round(R, 5))
    print("T (cm) =", np.round(T.ravel(), 3), " -> baseline = %.3f cm" % baseline)
    if T[0, 0] > 0:
        print("PERINGATAN: T[0] positif; kemungkinan kamera kiri/kanan tertukar (coba --swap saat capture/measure).")

    # ---- 3) rectification ----
    R1, R2, P1, P2, Q, roi1, roi2 = cv2.stereoRectify(
        K1, D1, K2, D2, size, R, T, flags=cv2.CALIB_ZERO_DISPARITY, alpha=0)
    print("\n[Rectification]")
    print("P1 =\n", np.round(P1, 3))
    print("f rectified = %.2f px, baseline dari P2 = %.3f cm" % (P1[0, 0], -P2[0, 3] / P2[0, 0]))

    dys = []
    for a, b in zip(ptsL, ptsR):
        ua = cv2.undistortPoints(a, K1, D1, R=R1, P=P1).reshape(-1, 2)
        ub = cv2.undistortPoints(b, K2, D2, R=R2, P=P2).reshape(-1, 2)
        dys.append(np.abs(ua[:, 1] - ub[:, 1]))
    dys = np.concatenate(dys)
    print("Selisih baris titik sudut chessboard setelah rectification: rata-rata %.3f px, maks %.3f px"
          % (dys.mean(), dys.max()))

    np.savez(args.out, K1=K1, D1=D1, K2=K2, D2=D2, R=R, T=T, R1=R1, R2=R2, P1=P1, P2=P2, Q=Q,
             size=np.array(size), rms_left=rmsL, rms_right=rmsR, rms_stereo=rms_st,
             square_cm=args.square)
    print("\nTersimpan ->", args.out)


if __name__ == "__main__":
    main()
