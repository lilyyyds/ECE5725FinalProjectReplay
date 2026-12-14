"""Optional local multiline transcription, adapted from the earlier Pi app."""
from functools import lru_cache
from importlib.util import find_spec
import json
import time

import cv2
import numpy as np


@lru_cache(maxsize=1)
def get_engine():
    from rapidocr import RapidOCR
    return RapidOCR(params={'Global.use_cls':False})


def detected_lines(result):
    """Group RapidOCR boxes in reading order as in the original Pi app."""
    if not result.txts:
        return []
    boxes = sorted(zip(result.boxes, result.txts, result.scores),
                   key=lambda item: item[0][:, 1].mean())
    rows = []
    for box, text, score in boxes:
        cy = box[:, 1].mean()
        height = np.ptp(box[:, 1])
        if not rows or abs(cy-rows[-1][0]) >= .5*height:
            rows.append((cy, []))
        rows[-1][1].append((box[:, 0].min(), text, float(score)))
    return [dict(text=' '.join(word for _, word, _ in sorted(words)),
                 score=float(np.mean([score for _, _, score in words])))
            for _, words in rows]


def transcribe(output, mask, photo, mode, expanded=None):
    if mode == 'off':
        return dict(status='disabled')
    if mode == 'auto' and find_spec('rapidocr') is None:
        return dict(status='not_installed')
    start = time.monotonic()
    try:
        # Retain gray stroke interiors. Recognition uses only the new marks.
        gray = cv2.imread(str(photo),cv2.IMREAD_GRAYSCALE)
        engine = get_engine()

        def recognize(region):
            page = np.where(region, gray, 255)
            result = engine(cv2.cvtColor(page, cv2.COLOR_GRAY2BGR), use_det=True)
            lines = detected_lines(result)
            score = float(np.mean(result.scores)) if lines else 0.
            # A single detected box can clip a faint leading or trailing stroke.
            # Retain full-extent single-line recognition for isolated words.
            if len(lines)==1 and len(result.txts)==1:
                x,y,w,h = cv2.boundingRect(region.astype(np.uint8))
                crop = np.pad(page[y:y+h,x:x+w],max(6,round(h/8)),constant_values=255)
                retry = engine(cv2.cvtColor(crop,cv2.COLOR_GRAY2BGR),use_det=False)
                if retry.txts and retry.txts[0].strip():
                    score = float(retry.scores[0])
                    lines = [dict(text=retry.txts[0],score=score)]
            return page, lines, score

        page, lines, score = recognize(mask)
        source = 'core'
        if score<.90 and expanded is not None and expanded.any() and not np.array_equal(mask,expanded):
            alternate = recognize(expanded)
            if len(alternate[1])>=len(lines) and alternate[2]>score:
                page, lines, score = alternate
                source = 'expanded'
        if not cv2.imwrite(str(output/'ocr_input.png'),page):
            raise OSError('Could not write OCR input')
        text = '\n'.join(item['text'] for item in lines)
        info = dict(status='ok' if text.strip() else 'empty',text=text,lines=lines,
                    score=score,source=source)
        (output/'ocr.txt').write_text(text+'\n',encoding='utf-8')
    except Exception as exc:
        # An optional model or runtime failure must not lose a replay.
        info = dict(status='error',error=str(exc))
    info.update(engine='RapidOCR',seconds=time.monotonic()-start)
    (output/'ocr.json').write_text(json.dumps(info,indent=2))
    return info
