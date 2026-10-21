import cv2, os, sys, numpy as np
ROOT = "/Users/max/Desktop/cloude/делта-робот/delta_web/dataset/top_20261006"
items = sys.argv[1:]  # like L01:1
rows = []
for it in items:
    L, k = it.split(":"); k = int(k)
    img = cv2.imread(os.path.join(ROOT, L, f"B_{k:03d}.jpg")); H, W = img.shape[:2]
    for i, ln in enumerate(open(os.path.join(ROOT, "labels_final", L, f"B_{k}.txt")).read().split("\n")):
        p = ln.split()
        if len(p) < 5: continue
        x, y, w, h = map(float, p[1:5])
        cv2.rectangle(img, (int((x-w/2)*W), int((y-h/2)*H)), (int((x+w/2)*W), int((y+h/2)*H)), (0,255,0), 3)
    s = img[880:1080]
    s = cv2.resize(s, (1200, 125))
    cv2.putText(s, f"{L} B_{k}", (5, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,255), 2)
    rows.append(s); rows.append(np.full((6,1200,3),255,np.uint8))
out = os.path.join(ROOT, "qa_B", "r01_04", "strips_" + "_".join(i.replace(":","") for i in items[:1]) + f"_{len(items)}.jpg")
cv2.imwrite(out, np.vstack(rows)); print(out)
