# медиана 9 поз камеры A: робот двигается, печенье нет — получаем чистый вид крышки
import sys, cv2, numpy as np
sys.path.insert(0, "/Users/max/Desktop/cloude/делта-робот/delta_web/dataset/top_20261006/gt_grid")
from make_grid import grid, X0, Y0, X1, Y1
R = "/Users/max/Desktop/cloude/делта-робот/delta_web/dataset/top_20261006"
for L in sys.argv[1:] or ["L01", "L02", "L03", "L04"]:
    st = np.stack([cv2.imread(f"{R}/{L}/A_00{k}.jpg")[Y0:Y1, X0:X1] for k in range(9)])
    med = np.median(st, 0).astype(np.uint8)
    cv2.imwrite(f"{R}/gt_grid/{L}_median_raw.png", med)
    z = cv2.resize(med, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    cv2.imwrite(f"{R}/gt_grid/{L}_median.jpg", grid(z, 100, X0, Y0, 2.0, 50), [cv2.IMWRITE_JPEG_QUALITY, 90])
