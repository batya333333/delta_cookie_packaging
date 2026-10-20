# монтаж разниц Lnn_k - L99_k по всем позам (сдвиг кадра компенсируется фазовой корреляцией по полу)
import sys, cv2, numpy as np
sys.path.insert(0, "/Users/max/Desktop/cloude/делта-робот/delta_web/dataset/top_20261006/gt_grid")
from make_grid import grid, X0, Y0, X1, Y1
R = "/Users/max/Desktop/cloude/делта-робот/delta_web/dataset/top_20261006"
s = 0.66
def lab(a): return cv2.cvtColor(cv2.GaussianBlur(a, (5, 5), 0), cv2.COLOR_BGR2LAB).astype(np.int16)
for L in sys.argv[1:] or ["L01", "L02", "L03", "L04"]:
    tiles = []
    for k in range(9):
        a = cv2.imread(f"{R}/{L}/A_00{k}.jpg"); b = cv2.imread(f"{R}/L99/A_00{k}.jpg")
        ga = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY).astype(np.float32)
        gb = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY).astype(np.float32)
        (dx, dy), _ = cv2.phaseCorrelate(gb, ga)
        M = np.float32([[1, 0, dx], [0, 1, dy]])
        b2 = cv2.warpAffine(b, M, (b.shape[1], b.shape[0]), borderMode=cv2.BORDER_REPLICATE)
        d = np.abs(lab(a) - lab(b2)); sc = (d[..., 0] * 0.5 + d[..., 1] + d[..., 2] * 1.5).clip(0, 255).astype(np.uint8)
        c = cv2.applyColorMap(cv2.convertScaleAbs(sc, alpha=3), cv2.COLORMAP_JET)[Y0:Y1, X0:X1]
        c = grid(cv2.resize(c, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), 100, X0, Y0, s)
        cv2.putText(c, f"{L} k={k} d=({dx:.0f},{dy:.0f})", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        tiles.append(c)
    rows = [np.hstack(tiles[i:i + 3]) for i in (0, 3, 6)]
    cv2.imwrite(f"{R}/gt_grid/{L}_diffmont.jpg", np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])
