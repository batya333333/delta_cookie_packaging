import cv2, sys, os
R='/Users/max/Desktop/cloude/делта-робот/delta_web/dataset/top_20261006'
L,k,x1,y1,x2,y2=sys.argv[1],int(sys.argv[2]),*map(int,sys.argv[3:7])
img=cv2.imread(f'{R}/{L}/B_{k:03d}.jpg'); H,W=img.shape[:2]
for i,ln in enumerate(open(f'{R}/labels_final/{L}/B_{k}.txt').read().split('\n')):
    p=ln.split()
    if len(p)<5: continue
    x,y,w,h=map(float,p[1:5])
    a,b,c,d=int((x-w/2)*W),int((y-h/2)*H),int((x+w/2)*W),int((y+h/2)*H)
    cv2.rectangle(img,(a,b),(c,d),(0,255,0),3)
    cv2.putText(img,str(i),(a+5,b+35),cv2.FONT_HERSHEY_SIMPLEX,1.2,(0,255,0),3)
c=img[y1:y2,x1:x2]
s=min(1400/c.shape[1], 900/c.shape[0], 2.0)
cv2.imwrite(f'{R}/qa_B/z_{L}_B{k}.jpg', cv2.resize(c,None,fx=s,fy=s))
