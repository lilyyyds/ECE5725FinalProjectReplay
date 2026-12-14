import json

import pytest

from smart_note.replay import pitft_ui
from smart_note.replay.transcript import read_text, save_text, transcript_root
from smart_note.session import process
from smart_note.tracking.demo import make_ink_demo


def test_correction_precedes_estimate_even_when_empty(tmp_path):
    (tmp_path/'quality.json').write_text(json.dumps({'ocr': {'text': 'Original'}}))
    assert transcript_root(tmp_path/'fused') == tmp_path
    assert read_text(tmp_path) == 'Original'
    save_text(tmp_path, '')
    assert read_text(tmp_path) == ''


@pytest.mark.parametrize('save', [True,False])
def test_editor_keyboard_and_touch(tmp_path, monkeypatch, save):
    monkeypatch.setenv('SDL_VIDEODRIVER','dummy')
    monkeypatch.setenv('SDL_AUDIODRIVER','dummy')
    import pygame as pg
    make_ink_demo(tmp_path/'demo')
    results = tmp_path/'results'
    process(tmp_path/'demo'/'capture',results,ocr='off')
    (results/'ocr.txt').write_text('Help\n')
    def tap(x,y):
        return pg.event.Event(pg.MOUSEBUTTONDOWN,button=1,pos=(x,y))
    def key(k):
        return pg.event.Event(pg.KEYDOWN,key=k)
    batches = iter([
        [tap(280,220)],
        [key(pg.K_BACKSPACE),key(pg.K_q),key(pg.K_r),key(pg.K_SPACE),
         pg.event.Event(pg.TEXTINPUT,text='lo qr ')],
        [key(pg.K_BACKSPACE),key(pg.K_LEFT),key(pg.K_DELETE)],
        [key(pg.K_RETURN),pg.event.Event(pg.TEXTINPUT,text='World'),key(pg.K_RETURN)],
        [pg.event.Event(pg.KEYDOWN,key=pg.K_RETURN,mod=pg.KMOD_CTRL) if save else tap(45,218)],
        [tap(270,190)]
    ])
    monkeypatch.setattr(pg.event,'get',lambda: next(batches))
    pitft_ui.run(comparison=results)
    assert (results/'ocr.txt').read_text()=='Help\n'
    assert read_text(results)==('Hello q\nWorld\n' if save else 'Help')
    assert (results/'ocr_corrected.txt').exists() == save


def test_wrapping_preserves_blank_lines_and_long_words():
    from smart_note.replay.transcript import wrap_rows
    class Font:
        def size(self, text):
            return len(text), 1
    text = 'one two\n\nabcdefgh\n'
    rows = wrap_rows(text,Font(),4)
    assert [text[a:b] for a,b in rows] == ['one ','two','','abcd','efgh','']


def test_ocr_reads_rows_in_order(tmp_path,monkeypatch):
    from types import SimpleNamespace
    import cv2
    import numpy as np
    from smart_note import ocr
    image = np.full((120,160),255,np.uint8)
    image[10:35,10:80] = 60
    image[50:53,20:23] = 100
    image[58:82,15:100] = 100
    cv2.imwrite(str(tmp_path/'note.png'),image)
    def engine(page,use_det):
        assert use_det
        assert page.shape[:2]==image.shape
        boxes = np.array([[[10,10],[80,56]],[[90,49],[115,74]],[[10,54],[80,96]]])
        return SimpleNamespace(txts=['First','right','left'],boxes=boxes,scores=[.96]*3)
    monkeypatch.setattr(ocr,'get_engine',lambda:engine)
    info = ocr.transcribe(tmp_path,image<255,tmp_path/'note.png','on')
    assert info['text']==read_text(tmp_path)=='First\nleft right'
