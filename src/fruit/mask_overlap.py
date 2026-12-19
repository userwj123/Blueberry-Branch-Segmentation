import cv2
import numpy as np

def compact(m):
    x,y,w,h=cv2.boundingRect(m.astype(np.uint8))
    crop=m[y:y+h,x:x+w].copy()
    return x,y,x+w,y+h,int(crop.sum()),crop

def overlap(a,b):
    x,y=max(a[0],b[0]),max(a[1],b[1])
    r,s=min(a[2],b[2]),min(a[3],b[3])
    if r<=x or s<=y:return 0.
    t=np.count_nonzero(a[5][y-a[1]:s-a[1],x-a[0]:r-a[0]] & b[5][y-b[1]:s-b[1],x-b[0]:r-b[0]])
    return t/max(1,a[4]+b[4]-t)
