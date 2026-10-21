import cv2, sys, os, json
SRC='/Users/max/Desktop/cloude/делта-робот/delta_web/dataset/cupcal_20261007_1131_low'
OUT='/Users/max/Desktop/cloude/делта-робот/delta_web/dataset/gt_b_tilt'
def grid(img, step=50, x0=0, y0=0, scale=1.0, lab=100):
    h,w=img.shape[:2]
    for x in range(0, w, step):
        gx=x
        X=x0+int(x/scale)
        c=(0,255,255) if X%lab==0 else (0,180,180)
        cv2.line(img,(gx,0),(gx,h),c,1)
    for y in range(0,h,step):
        cv2.line(img,(0,y),(w,y),(0,180,180),1)
    return img
def full_grid(name):
    img=cv2.imread(f'{SRC}/{name}.jpg')
    h,w=img.shape[:2]
    for x in range(0,w,50):
        c=(0,255,255) if x%100==0 else (0,140,140)
        cv2.line(img,(x,0),(x,h),c,2 if x%100==0 else 1)
        if x%100==0:
            for yy in (30,540,1070):
                cv2.putText(img,str(x),(x+3,yy),cv2.FONT_HERSHEY_SIMPLEX,0.9,(0,0,255),2)
    for y in range(0,h,50):
        c=(0,255,255) if y%100==0 else (0,140,140)
        cv2.line(img,(0,y),(w,y),c,2 if y%100==0 else 1)
        if y%100==0:
            for xx in (3,960,1840):
                cv2.putText(img,str(y),(xx,y-4),cv2.FONT_HERSHEY_SIMPLEX,0.9,(255,0,255),2)
    return img
if __name__=='__main__':
    for i in range(8):
        n=f'B_{i:03d}'
        im=full_grid(n)
        small=cv2.resize(im,(1280,720),interpolation=cv2.INTER_AREA)
        cv2.imwrite(f'{OUT}/cupcal_20261007_1131_low_{n}.jpg',small,[cv2.IMWRITE_JPEG_QUALITY,88])
