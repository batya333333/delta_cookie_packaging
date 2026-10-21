import cv2, sys
SRC='/Users/max/Desktop/cloude/делта-робот/delta_web/dataset/cupcal_20261007_1131_low'
OUT='/Users/max/Desktop/cloude/делта-робот/delta_web/dataset/gt_b_tilt'
# usage: crop_low.py B_000 x0 y0 x1 y1 tag [scale]
n=sys.argv[1]; x0,y0,x1,y1=map(int,sys.argv[2:6]); tag=sys.argv[6]; s=float(sys.argv[7]) if len(sys.argv)>7 else 1.0
im=cv2.imread(f'{SRC}/{n}.jpg')
c=im[y0:y1,x0:x1].copy()
c=cv2.resize(c,None,fx=s,fy=s,interpolation=cv2.INTER_CUBIC if s>1 else cv2.INTER_AREA)
for X in range((x0//50)*50,x1+1,50):
    if X<x0: continue
    px=int((X-x0)*s)
    cv2.line(c,(px,0),(px,c.shape[0]),(0,255,255) if X%100==0 else (0,150,150),1)
    if X%100==0: cv2.putText(c,str(X),(px+2,16),cv2.FONT_HERSHEY_SIMPLEX,0.5,(0,0,255),1)
for Y in range((y0//50)*50,y1+1,50):
    if Y<y0: continue
    py=int((Y-y0)*s)
    cv2.line(c,(0,py),(c.shape[1],py),(0,255,255) if Y%100==0 else (0,150,150),1)
    if Y%100==0: cv2.putText(c,str(Y),(2,py-3),cv2.FONT_HERSHEY_SIMPLEX,0.5,(255,0,255),1)
cv2.imwrite(f'{OUT}/cupcal_20261007_1131_low_{n}_{tag}.jpg',c,[cv2.IMWRITE_JPEG_QUALITY,88])
