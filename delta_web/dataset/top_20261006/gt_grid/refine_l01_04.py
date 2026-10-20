# уточнение ручных центров: маска разницы с пустой крышкой (L99, поза 8) вокруг каждого центра,
# minAreaRect по найденным кускам (по обе стороны штанги) + поиск пропущенных пятен
import sys, json, cv2, numpy as np
sys.path.insert(0, "/Users/max/Desktop/cloude/делта-робот/delta_web/dataset/top_20261006/gt_grid")
from make_grid import grid, X0, Y0, X1, Y1
R = "/Users/max/Desktop/cloude/делта-робот/delta_web/dataset/top_20261006"
MAN = json.load(open(f"{R}/gt_grid/manual_l01_04.json"))

def diffmask(a, b):
    la = cv2.cvtColor(cv2.GaussianBlur(a, (7, 7), 0), cv2.COLOR_BGR2LAB).astype(np.int16)
    lb = cv2.cvtColor(cv2.GaussianBlur(b, (7, 7), 0), cv2.COLOR_BGR2LAB).astype(np.int16)
    d = np.abs(la - lb)
    s = d[..., 0] * 0.5 + d[..., 1] + d[..., 2] * 1.5
    m = (s > 22).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    return m

out = {}
ref = cv2.imread(f"{R}/L99/A_008.jpg")
for L, items in MAN.items():
    for k in (0, 8):
        img = cv2.imread(f"{R}/{L}/A_00{k}.jpg")
        m = diffmask(img, ref)
        used = np.zeros_like(m)
        vis = img.copy()
        res = []
        H, W = m.shape
        yy, xx = np.mgrid[0:H, 0:W]
        dist = np.stack([(xx - it["cx"]) ** 2 + (yy - it["cy"]) ** 2 for it in items])
        near = dist.argmin(0)
        for idx, it in enumerate(items):
            cx, cy = it["cx"], it["cy"]
            r = it.get("r", 85)
            roi = ((dist[idx] < r * r) & (near == idx)).astype(np.uint8)
            pm = m & roi
            n, lab, st, cen = cv2.connectedComponentsWithStats(pm)
            keep = np.zeros_like(m)
            for j in range(1, n):
                if st[j, 4] > 150: keep[lab == j] = 1
            used |= keep
            pts = cv2.findNonZero(keep)
            if pts is None:
                res.append(dict(it, rx=cx, ry=cy)); continue
            rect = cv2.minAreaRect(pts)
            (rx, ry), (w, h), ang = rect
            x, y, bw, bh = cv2.boundingRect(cv2.boxPoints(rect).astype(np.int32))
            res.append(dict(it, rx=round(rx), ry=round(ry), rw=round(max(w, h)), rh=round(min(w, h)), bbox=[x, y, x + bw, y + bh]))
            cv2.drawContours(vis, [cv2.boxPoints(rect).astype(np.int32)], 0, (0, 255, 0), 2)
            cv2.circle(vis, (cx, cy), 4, (0, 0, 255), -1)
            cv2.putText(vis, it["kind"][0] + str(len(res)), (int(rx) - 10, int(ry)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        # непокрытые пятна внутри крышки
        lid = np.zeros_like(m); lid[Y0:Y1, X0:X1] = 1
        rest = m & lid & (1 - cv2.dilate(used, np.ones((25, 25), np.uint8)))
        n, lab, st, cen = cv2.connectedComponentsWithStats(rest)
        extra = [(int(cen[j][0]), int(cen[j][1]), int(st[j, 4])) for j in range(1, n) if st[j, 4] > 250]
        for (ex, ey, ea) in extra:
            cv2.circle(vis, (ex, ey), 12, (255, 0, 255), 2)
        out[f"{L}_A{k}"] = dict(items=res, extra=extra)
        c = vis[Y0:Y1, X0:X1]
        mm = cv2.cvtColor(m[Y0:Y1, X0:X1] * 255, cv2.COLOR_GRAY2BGR)
        c = cv2.addWeighted(c, 0.8, mm, 0.2, 0)
        z = cv2.resize(c, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        cv2.imwrite(f"{R}/gt_grid/{L}_A{k}_check.jpg", grid(z, 100, X0, Y0, 2.0, 50), [cv2.IMWRITE_JPEG_QUALITY, 88])
json.dump(out, open(f"{R}/gt_grid/refined_l01_04.json", "w"), indent=1)
for key, v in out.items():
    print(key, [(i["kind"][0], i["rx"], i["ry"], i.get("rw"), i.get("rh")) for i in v["items"]], "extra:", v["extra"])
