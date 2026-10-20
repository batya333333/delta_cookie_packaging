# сетка 100 px для визуальной разметки
import cv2, sys, os
import numpy as np
R='/Users/max/Desktop/cloude/делта-робот/delta_web/dataset/top_20261006'
OUT=R+'/gt_grid'
X0,X1,Y0,Y1=500,1440,160,960   # область крышки с запасом

def grid(img, step=100, col=(0,255,255)):
    g=img.copy()
    h,w=g.shape[:2]
    for x in range(0,w,step):
        cv2.line(g,(x,0),(x,h-1),col,1)
    for y in range(0,h,step):
        cv2.line(g,(0,y),(w-1,y),col,1)
    for x in range(0,w,step):
        for y in range(0,h,step):
            cv2.putText(g,f'{x},{y}',(x+2,y+12),cv2.FONT_HERSHEY_SIMPLEX,0.35,(0,0,0),3)
            cv2.putText(g,f'{x},{y}',(x+2,y+12),cv2.FONT_HERSHEY_SIMPLEX,0.35,col,1)
    return g

def zoom(img, x0,x1,y0,y1, s=2, step=50):
    c=img[y0:y1,x0:x1]
    c=cv2.resize(c,None,fx=s,fy=s,interpolation=cv2.INTER_CUBIC)
    for x in range((x0//step+1)*step, x1, step):
        X=(x-x0)*s; col=(0,255,255) if x%100==0 else (255,255,0)
        cv2.line(c,(X,0),(X,c.shape[0]-1),col,1)
    for y in range((y0//step+1)*step, y1, step):
        Y=(y-y0)*s; col=(0,255,255) if y%100==0 else (255,255,0)
        cv2.line(c,(0,Y),(c.shape[1]-1,Y),col,1)
    for x in range((x0//100+1)*100, x1, 100):
        for y in range((y0//100+1)*100, y1, 100):
            X=(x-x0)*s; Y=(y-y0)*s
            cv2.putText(c,f'{x},{y}',(X+3,Y+16),cv2.FONT_HERSHEY_SIMPLEX,0.5,(0,0,0),3)
            cv2.putText(c,f'{x},{y}',(X+3,Y+16),cv2.FONT_HERSHEY_SIMPLEX,0.5,(0,255,255),1)
    return c

for L in sys.argv[1:]:
    for k in (0,8):
        img=cv2.imread(f'{R}/{L}/A_00{k}.jpg')
        tag=f'{L}_A{k}'
        cv2.imwrite(f'{OUT}/{tag}.jpg', grid(img))
        cv2.imwrite(f'{OUT}/{tag}_lid.jpg', zoom(img,X0,X1,Y0,Y1,s=1,step=100))
        # 2x квадранты с перекрытием
        xm=(X0+X1)//2; ym=(Y0+Y1)//2
        for name,(a,b,c,d) in {'q1':(X0,xm+60,Y0,ym+60),'q2':(xm-60,X1,Y0,ym+60),
                                'q3':(X0,xm+60,ym-60,Y1),'q4':(xm-60,X1,ym-60,Y1)}.items():
            cv2.imwrite(f'{OUT}/{tag}_{name}.jpg', zoom(img,a,b,c,d,s=2))
    # разница с пустой крышкой L99 (поза 8)
    e=cv2.imread(f'{R}/L99/A_008.jpg').astype(np.int16)
    img=cv2.imread(f'{R}/{L}/A_008.jpg').astype(np.int16)
    df=np.abs(img-e).sum(2).clip(0,255).astype(np.uint8)
    df=cv2.cvtColor(df,cv2.COLOR_GRAY2BGR)
    cv2.imwrite(f'{OUT}/{L}_diff8_lid.jpg', zoom(df,X0,X1,Y0,Y1,s=1,step=100))
print('ok')
