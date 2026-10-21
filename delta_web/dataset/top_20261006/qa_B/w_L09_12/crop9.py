import cv2, sys, os
ROOT = "/Users/max/Desktop/cloude/делта-робот/delta_web/dataset/top_20261006"
OUTD = os.path.join(ROOT, "qa_B", "w_L09_12")
# usage: crop9.py L k y0 y1 x0 x1 scale out
L, k, y0, y1, x0, x1 = sys.argv[1], int(sys.argv[2]), *map(int, sys.argv[3:7])
s = float(sys.argv[7]); out = sys.argv[8]
im = cv2.imread(os.path.join(ROOT, L, f"B_{k:03d}.jpg"))
H, W = im.shape[:2]
lp = os.path.join(ROOT, "labels_final", L, f"B_{k}.txt")
for i, l in enumerate(open(lp).read().split("\n")):
    p = l.split()
    if len(p) < 5: continue
    x, y, w, h = map(float, p[1:5])
    cv2.rectangle(im, (int((x-w/2)*W), int((y-h/2)*H)), (int((x+w/2)*W), int((y+h/2)*H)), (0,255,0), 2)
c = im[y0:y1, x0:x1]
cv2.imwrite(os.path.join(OUTD, out), cv2.resize(c, None, fx=s, fy=s, interpolation=cv2.INTER_AREA))
