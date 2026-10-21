# разница с пустой крышкой L99 в той же позе: печёнье видно, робот гасится (помощь для ручной разметки)
import sys, cv2, numpy as np
sys.path.insert(0, "/Users/max/Desktop/cloude/делта-робот/delta_web/dataset/top_20261006/gt_grid")
from make_grid import grid, X0, Y0, X1, Y1
R = "/Users/max/Desktop/cloude/делта-робот/delta_web/dataset/top_20261006"
OUT = f"{R}/gt_grid"

def d(a, b):
    la = cv2.cvtColor(cv2.GaussianBlur(a, (5, 5), 0), cv2.COLOR_BGR2LAB).astype(np.int16)
    lb = cv2.cvtColor(cv2.GaussianBlur(b, (5, 5), 0), cv2.COLOR_BGR2LAB).astype(np.int16)
    return np.abs(la - lb).sum(2).clip(0, 255).astype(np.uint8)

for L in sys.argv[1:] or ["L01", "L02", "L03", "L04"]:
    ds = []
    for k in range(9):
        a = cv2.imread(f"{R}/{L}/A_00{k}.jpg"); b = cv2.imread(f"{R}/L99/A_00{k}.jpg")
        ds.append(d(a, b))
    # минимум по позам 0 и 8 и медиана по всем — печенье неподвижно, робот почти совпадает
    mn = np.minimum(ds[0], ds[8])
    med = np.median(np.stack(ds), 0).astype(np.uint8)
    for name, im in (("min08", mn), ("med", med)):
        c = cv2.applyColorMap(cv2.convertScaleAbs(im, alpha=3), cv2.COLORMAP_JET)[Y0:Y1, X0:X1]
        z = cv2.resize(c, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
        cv2.imwrite(f"{OUT}/{L}_diff_{name}.jpg", grid(z, 100, X0, Y0, 2.0, 50), [cv2.IMWRITE_JPEG_QUALITY, 85])
