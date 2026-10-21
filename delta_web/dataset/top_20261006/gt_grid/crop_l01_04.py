# увеличенная вырезка произвольной позы: crop_l01_04.py L k x0 y0 x1 y1 [масштаб]
import sys, cv2
sys.path.insert(0, "/Users/max/Desktop/cloude/делта-робот/delta_web/dataset/top_20261006/gt_grid")
from make_grid import grid
R = "/Users/max/Desktop/cloude/делта-робот/delta_web/dataset/top_20261006"
L, k, x0, y0, x1, y1 = sys.argv[1], int(sys.argv[2]), *map(int, sys.argv[3:7])
s = float(sys.argv[7]) if len(sys.argv) > 7 else 2.0
f = cv2.imread(f"{R}/{L}/A_00{k}.jpg")[y0:y1, x0:x1]
z = cv2.resize(f, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
cv2.imwrite(f"{R}/gt_grid/{L}_A{k}_c{x0}_{y0}.jpg", grid(z, 100, x0, y0, s, 50), [cv2.IMWRITE_JPEG_QUALITY, 90])
print(f"{R}/gt_grid/{L}_A{k}_c{x0}_{y0}.jpg")
