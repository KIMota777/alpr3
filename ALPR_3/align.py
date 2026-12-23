"""Дополнительная оценка границы белого фона номерного знака."""
import cv2
import numpy as np


def aligned(frame, box):
    x, y, x2, y2 = box
    w, h = x2-x, y2-y
    dx = int(w*.15)
    dy = int(h*.30)
    a, b = max(0, x-dx), max(0, y-dy)
    image = cv2.cvtColor(frame[b:y2+dy, a:x2+dx], cv2.COLOR_BGR2GRAY)
    s = 300 / w
    view = cv2.resize(image, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
    ref = np.float32([x-a, y-b, x2-a, y2-b])*s
    left, top, right, bottom = ref.astype(int)
    blurred = cv2.GaussianBlur(view, (5, 5), .9)
    roi = blurred[top:bottom,left:right]
    vals = np.percentile(roi, [3,20,35,50,62,75,90,98])
    lo, hi = vals[0], vals[-1]
    ideal = np.float32([[8,6],[183,6],[183,41],[8,41]])
    best = None
    quality = -.1
    kernel = np.ones((3,5),np.uint8)
    for th in np.unique(np.int32(np.r_[vals[1:6], np.linspace(lo,hi,9)[2:-1]])):
        binary = cv2.threshold(blurred, int(th), 255, cv2.THRESH_BINARY)[1]
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
        for c in cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]:
            if cv2.contourArea(c) < 300*h*s*.17:
                continue
            hull = cv2.convexHull(c)
            for ratio in (.01,.02,.035,.055):
                poly = cv2.approxPolyDP(hull, ratio*cv2.arcLength(hull,True), True)
                if len(poly)!=4:
                    continue
                q = np.float32(poly[:,0])
                u,v = q[q[:,0].argsort()].reshape(2,2,2)
                tl,bl = u[u[:,1].argsort()]
                tr,br = v[v[:,1].argsort()]
                height = min(bl[1]-tl[1],br[1]-tr[1])
                if min(tr[0]-tl[0],br[0]-bl[0])<198 or height<26:
                    continue
                delta = np.abs(np.r_[q.min(0),q.max(0)]-ref)/[300,h*s,300,h*s]
                if max(delta)>.38:
                    continue
                quad = np.float32([tl,tr,br,bl])
                mat = cv2.getPerspectiveTransform(quad,ideal)
                sample = cv2.warpPerspective(view,mat,(192,48))
                inner = np.r_[sample[8,14:-14],sample[39,14:-14],
                              sample[11:36,11],sample[11:36,-12]]
                outer = np.r_[sample[4,14:-14],sample[43,14:-14],
                              sample[11:36,6],sample[11:36,-7]]
                score = ((inner.mean()-outer.mean())/max(hi-lo,20)
                         + .25*(inner.mean()-lo)/max(hi-lo,20) - .38*delta.sum())
                if score > quality:
                    best, quality = quad, score
                break
    if best is None:
        return []
    out=[]
    for dx,dy in [(4,3),(7,4),(10,5),(8,2)]:
        corners=np.float32([[dx,dy],[191-dx,dy],[191-dx,47-dy],[dx,47-dy]])
        transform=cv2.getPerspectiveTransform(best,corners)
        out.append(cv2.warpPerspective(view,transform,(192,48),borderMode=cv2.BORDER_REPLICATE))
    return out

