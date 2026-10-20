# монтаж 3x3 всех поз (вырезка крышки) — проверить печенье под штангами
import sys, cv2, numpy as np
sys.path.insert(0, "/Users/max/Desktop/cloude/делта-робот/delta_web/dataset/top_20261006/gt_grid")
from make_grid import grid, X0, Y0, X1, Y1
R = "/Users/max/Desktop/cloude/делта-робот/delta_web/dataset/top_20261006"
s = 0.66
for L in sys.argv[1:] or ["L01", "L02", "L03", "L04"]:
    tiles = []
    for k in range(9):
        c = cv2.imread(f"{R}/{L}/A_00{k}.jpg")[Y0:Y1, X0:X1]
        c = grid(cv2.resize(c, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), 100, X0, Y0, s)
        cv2.putText(c, f"{L} k={k}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
        tiles.append(c)
    rows = [np.hstack(tiles[i:i + 3]) for i in (0, 3, 6)]
    cv2.imwrite(f"{R}/gt_grid/{L}_mont.jpg", np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])
