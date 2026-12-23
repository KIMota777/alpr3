"""Выравнивание однострочного знака и поиск границы перед регионом."""
import cv2
import numpy as np
from detect import crop


def rectify(frame, box):
    """Ищем светлый четырёхугольник близко к предсказанной рамке."""
    x1, y1, x2, y2 = box
    w, h = x2-x1, y2-y1
    pad = round(max(w, h)*0.08)
    x0, y0 = max(x1-pad, 0), max(y1-pad, 0)
    gray = cv2.cvtColor(frame[y0:y2+pad, x0:x2+pad], cv2.COLOR_BGR2GRAY)
    scale = 520 / w
    view = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    blur = cv2.GaussianBlur(view, (5, 5), 0)
    edge = cv2.Canny(blur, 45, 130)
    edge = cv2.morphologyEx(edge, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    _, bright = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    target = np.float32([x1-x0, y1-y0, x2-x0, y2-y0])*scale
    best, quality = None, -1.0
    masks = [bright, edge]
    for t in (0.9, 1.15, 1.35):
        level = max(30, min(228, float(np.median(blur))*t))
        mask = cv2.threshold(blur, level, 255, cv2.THRESH_BINARY)[1]
        masks.append(cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 15), np.uint8)))
    for mask in masks:
        contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for c in contours:
            if cv2.contourArea(c) < 0.24 * w * h * scale**2:
                continue
            c = cv2.convexHull(c)
            for eps in (0.009, 0.016, 0.024, 0.04):
                p = cv2.approxPolyDP(c, eps*cv2.arcLength(c, True), True)
                if len(p) != 4 or not cv2.isContourConvex(p):
                    continue
                q = p[:, 0].astype(np.float32)
                a, b = q[q[:, 0].argsort()].reshape(2, 2, 2)
                tl, bl = a[a[:, 1].argsort()]
                tr, br = b[b[:, 1].argsort()]
                if min(tr[0]-tl[0], br[0]-bl[0]) < 380:
                    continue
                if min(bl[1]-tl[1], br[1]-tr[1]) < 56:
                    continue
                bounds = np.r_[q.min(axis=0), q.max(axis=0)]
                loss = np.abs(bounds-target) / np.array([520,h*scale]*2)
                if loss.max() > 0.27:
                    continue
                score = 1 - loss.sum() + (0.09 if mask is not edge else 0)
                # Контур самой таблички обычно светлее окружающей рамки.
                dst = np.float32([[4,4],[159,4],[159,39],[4,39]])
                src = np.float32([tl,tr,br,bl])
                test = cv2.warpPerspective(view, cv2.getPerspectiveTransform(src,dst),(164,44))
                rim = np.r_[test[6,10:-10],test[37,10:-10]]
                outside = np.r_[test[1,10:-10],test[42,10:-10]]
                score += 0.006 * (rim.mean() - outside.mean())
                if score > quality:
                    best, quality = np.float32([tl,tr,br,bl]), score
                break
    if best is None:
        raw = cv2.cvtColor(crop(frame, box), cv2.COLOR_BGR2GRAY)
        return cv2.resize(raw, (520,112), interpolation=cv2.INTER_CUBIC), False
    dest = np.float32([[0,0],[519,0],[519,111],[0,111]])
    transform = cv2.getPerspectiveTransform(best, dest)
    return cv2.warpPerspective(view, transform, (520,112)), True


def separator(gray):
    """Ищем вертикальную линию между основной частью и регионом."""
    y = np.arange(12, 100)[:, None]
    x = np.arange(340, 405)[None, :]
    best, split = 18, 372
    for drift in range(-10, 11, 2):
        shift = np.rint((y - 56) * drift / 88).astype(int)
        strip = gray[y, x + shift].astype(float)
        # Тёмная узкая линия должна тянуться почти по всей высоте.
        contrast = (strip[:, 10:] + strip[:, :-10]) / 2 - strip[:, 5:-5]
        strength = np.percentile(contrast, 30, axis=0)
        j = int(strength.argmax())
        if strength[j] > best:
            best, split = strength[j], 345 + j
    return split
