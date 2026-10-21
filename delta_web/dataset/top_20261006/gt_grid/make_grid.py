# сетка 100 px с подписями для ручной разметки: полный кадр + увеличенная вырезка крышки
import sys, cv2, os
R = "/Users/max/Desktop/cloude/делта-робот/delta_web/dataset/top_20261006"
OUT = f"{R}/gt_grid"
X0, Y0, X1, Y1 = 500, 180, 1440, 940          # область крышки (по меткам 1-4 с запасом)

def grid(img, step, x0=0, y0=0, s=1.0, minor=0):
    # линии в полнокадровых координатах; s — масштаб изображения относительно кадра
    h, w = img.shape[:2]
    if minor:
        for gx in range((x0 // minor + 1) * minor, x0 + int(w / s) + 1, minor):
            X = int((gx - x0) * s); cv2.line(img, (X, 0), (X, h), (90, 90, 90), 1)
        for gy in range((y0 // minor + 1) * minor, y0 + int(h / s) + 1, minor):
            Y = int((gy - y0) * s); cv2.line(img, (0, Y), (w, Y), (90, 90, 90), 1)
    for gx in range((x0 // step) * step, x0 + int(w / s) + 1, step):
        X = int((gx - x0) * s)
        if X < 0: continue
        cv2.line(img, (X, 0), (X, h), (0, 255, 255), 1)
        for Y in range(15, h, int(200 * s)):
            cv2.putText(img, str(gx), (X + 2, Y), cv2.FONT_HERSHEY_SIMPLEX, 0.45 * max(1, s * 0.8), (0, 0, 0), 3)
            cv2.putText(img, str(gx), (X + 2, Y), cv2.FONT_HERSHEY_SIMPLEX, 0.45 * max(1, s * 0.8), (0, 255, 255), 1)
    for gy in range((y0 // step) * step, y0 + int(h / s) + 1, step):
        Y = int((gy - y0) * s)
        if Y < 0: continue
        cv2.line(img, (0, Y), (w, Y), (255, 0, 255), 1)
        for X in range(5, w, int(200 * s)):
            cv2.putText(img, str(gy), (X, Y - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.45 * max(1, s * 0.8), (0, 0, 0), 3)
            cv2.putText(img, str(gy), (X, Y - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.45 * max(1, s * 0.8), (255, 0, 255), 1)
    return img

def main(L, k=0):
    f = cv2.imread(f"{R}/{L}/A_00{k}.jpg")
    tag = f"{L}_A{k}"
    cv2.imwrite(f"{OUT}/{tag}.jpg", grid(f.copy(), 100), [cv2.IMWRITE_JPEG_QUALITY, 90])
    c = f[Y0:Y1, X0:X1]
    z = cv2.resize(c, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    cv2.imwrite(f"{OUT}/{tag}_zoom.jpg", grid(z, 100, X0, Y0, 2.0, 50), [cv2.IMWRITE_JPEG_QUALITY, 90])
    # четыре четверти крышки в 2x — для просмотра
    xm, ym = (X0 + X1) // 2, (Y0 + Y1) // 2
    for n, (a, b, cc, d) in enumerate([(X0, Y0, xm + 40, ym + 40), (xm - 40, Y0, X1, ym + 40),
                                       (X0, ym - 40, xm + 40, Y1), (xm - 40, ym - 40, X1, Y1)]):
        t = cv2.resize(f[b:d, a:cc], None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        cv2.imwrite(f"{OUT}/{tag}_q{n}.jpg", grid(t, 100, a, b, 2.0, 50), [cv2.IMWRITE_JPEG_QUALITY, 90])

if __name__ == "__main__":
    for L in sys.argv[1:] or ["L01", "L02", "L03", "L04"]:
        for k in (0, 8):
            main(L, k)
