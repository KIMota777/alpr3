"""Кэш признаков VGG из EasyOCR english_g2. Решения по тестовым кадрам не используются."""
from pathlib import Path
import cv2,numpy as np,onnx,onnxruntime as ort,sys,time
from onnx import helper,TensorProto
P=Path(__file__).resolve().parent
def norm(img):
    a=cv2.resize(img,(192,48),interpolation=cv2.INTER_AREA)
    h=cv2.calcHist([a],[0],None,[256],[0,256]).ravel().cumsum()
    low,high=np.searchsorted(h,[a.size*.025,a.size*.975])
    return np.clip((a.astype(np.float32)-float(low))*(2./max(24,int(high-low)))-1.,-1.,1.)
def distort(a,rng):
    w,h=208,48
    s=np.float32([[0,0],[w,0],[w,h],[0,h]])
    offset=rng.uniform(-1,1,(4,2))*[3.5,4.]
    offset+=rng.uniform(-1,1,2)*[4,2]
    dx,dy=rng.uniform(-1,1,2)
    offset+=(s/[w,h]-.5)*[9*dx,10*dy-4]
    b=cv2.warpPerspective(a,cv2.getPerspectiveTransform(s,np.float32(s+offset)),(w,h),borderMode=cv2.BORDER_REPLICATE)
    if rng.random()<.57:
        k=rng.uniform(.36,.86)
        b=cv2.resize(cv2.resize(b,None,fx=k,fy=k,interpolation=cv2.INTER_AREA),(w,h),interpolation=cv2.INTER_LINEAR)
    return b
