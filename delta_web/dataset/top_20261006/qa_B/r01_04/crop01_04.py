import cv2, os, sys
ROOT = "/Users/max/Desktop/cloude/делта-робот/delta_web/dataset/top_20261006"
OUTD = os.path.join(ROOT, "qa_B", "r01_04")
# usage: crop01_04.py L k x1 y1 x2 y2 (full-res coords)
L, k = sys.argv[1], int(sys.argv[2]); x1,y1,x2,y2 = map(int, sys.argv[3:7])
img = cv2.imread(os.path.join(ROOT, L, f"B_{k:03d}.jpg"))
H, W = img.shape[:2]
for i, ln in enumerate(open(os.path.join(ROOT, "labels_final", L, f"B_{k}.txt")).read().split("\n")):
    p = ln.split()
    if len(p) < 5: continue
    x, y, w, h = map(float, p[1:5])
    a, b, c, d = int((x-w/2)*W), int((y-h/2)*H), int((x+w/2)*W), int((y+h/2)*H)
    cv2.rectangle(img, (a,b), (c,d), (0,255,0), 3)
    cv2.putText(img, str(i+1), (a+5, b+40), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0,255,0), 3)
    print(i+1, a, b, c, d, "w=%d h=%d" % (c-a, d-b))
crop = img[y1:y2, x1:x2]
out = os.path.join(OUTD, f"c_{L}_B{k}_{x1}_{y1}.jpg")
s = min(1.0, 1200 / crop.shape[1])
cv2.imwrite(out, cv2.resize(crop, None, fx=s, fy=s))
print(out, "scale", s)
