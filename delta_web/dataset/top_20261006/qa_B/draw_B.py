import cv2, os, sys
ROOT = "/Users/max/Desktop/cloude/делта-робот/delta_web/dataset/top_20261006"
OUT = os.path.join(ROOT, "qa_B")
Ls = sys.argv[1:] or ["L09", "L10", "L11", "L12"]
for L in Ls:
    for k in range(9):
        img = cv2.imread(os.path.join(ROOT, L, f"B_{k:03d}.jpg"))
        H, W = img.shape[:2]
        lp = os.path.join(ROOT, "labels_final", L, f"B_{k}.txt")
        lines = [l.split() for l in open(lp).read().strip().splitlines() if l.strip()] if os.path.exists(lp) else []
        for i, p in enumerate(lines):
            c, x, y, w, h = int(p[0]), *map(float, p[1:5])
            x1, y1 = int((x - w / 2) * W), int((y - h / 2) * H)
            x2, y2 = int((x + w / 2) * W), int((y + h / 2) * H)
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 6)
            tx, ty = max(x1 + 8, 0), max(y1 + 50, 50)
            cv2.putText(img, str(i), (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 1.8, (0, 0, 0), 9)
            cv2.putText(img, str(i), (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 1.8, (0, 255, 0), 4)
            print(L, k, i, x1, y1, x2, y2, x2 - x1, y2 - y1)
        cv2.putText(img, f"{L} B_{k} n={len(lines)}", (20, H - 30), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (0, 0, 255), 4)
        cv2.imwrite(os.path.join(OUT, f"{L}_B_{k}.jpg"), cv2.resize(img, (960, 540), interpolation=cv2.INTER_AREA))
    a = cv2.imread(os.path.join(ROOT, L, "A_000.jpg"))
    cv2.imwrite(os.path.join(OUT, f"{L}_A_0.jpg"), cv2.resize(a, (960, int(960 * a.shape[0] / a.shape[1])), interpolation=cv2.INTER_AREA))
