from types import SimpleNamespace

import cv2
import numpy as np

from smart_note import ocr
from smart_note.studio import next_recording
from smart_note.replay.handwriting import estimate_line
from smart_note.vision.page_change import recover_strokes


def test_numeric_sessions(tmp_path):
    assert next_recording(tmp_path).name=='writing_000001'
    for suffix in ('a3e11aa273','000009','000010','000001','9999999999'):
        (tmp_path/f'writing_{suffix}').mkdir()
    assert next_recording(tmp_path).name=='writing_000011'


def test_ocr_only_new_ink_and_failure_is_optional(tmp_path,monkeypatch):
    page = np.full((60,130),215,np.uint8)
    page[15:35,30:45] = 0
    page[15:35,75:100] = 90
    photo = tmp_path/'page.png'
    cv2.imwrite(str(photo),page)
    def recognize(image,use_det=True):
        assert image.min()==90 and image.max()==255
        return SimpleNamespace(boxes=[np.array([[0,0],[20,15]])],txts=('Sample',),scores=(.87,))
    monkeypatch.setattr(ocr,'get_engine',lambda:recognize)
    result = ocr.transcribe(tmp_path,page==90,photo,'on')
    assert result['text']=='Sample' and result['score']==.87
    assert (tmp_path/'ocr.txt').read_text().strip()=='Sample'
    def missing():
        raise ImportError('No runtime')
    monkeypatch.setattr(ocr,'get_engine',missing)
    assert ocr.transcribe(tmp_path,page==90,photo,'on')['status']=='error'
    assert ocr.transcribe(tmp_path,page==90,photo,'off')['status']=='disabled'


def test_faint_connected_strokes_ignore_existing_ink():
    before = np.full((90,180),154,np.uint8)
    cv2.line(before,(20,20),(20,65),120,4)
    after = before.copy()
    cv2.line(after,(80,20),(80,65),140,4)
    cv2.line(after,(80,65),(135,65),144,4)
    _,mask = recover_strokes(before,after,np.zeros_like(after,bool),False)
    assert mask[30,80] and mask[65,115] and not mask[:,:45].any()


def test_estimated_line_requires_delayed_video_led_and_imu():
    t = np.arange(0,5,.01)
    track = np.column_stack([t[::4],20+25*t[::4],np.ones_like(t[::4])])
    mask = np.zeros((20,180),bool)
    mask[4:10,20:120] = True
    order = np.indices(mask.shape)[1].astype(float)
    observed = np.where(mask,6.,np.inf)
    signals = (t,np.ones_like(t))
    args = ([1.],mask,order,observed)
    estimate,stats = estimate_line(track,signals,*args)
    assert stats['start_s']<=estimate[5,20]<estimate[5,119]<=stats['end_s']
    assert np.array_equal(np.isfinite(estimate),mask)
    assert estimate_line(track,(t,t*0),*args) is None
    assert estimate_line(track,signals,[1.],mask,order,observed-2) is None
    assert estimate_line(None,signals,*args) is None
    assert estimate_line(track*[1,0,1],signals,*args) is None


def test_scale_change_and_broken_border(tmp_path):
    from smart_note.session import changed_ink
    before = np.full((480,640),170,np.uint8)
    for point in [(310,105),(480,145),(300,335),(510,355)]:
        cv2.putText(before,'E',point,cv2.FONT_HERSHEY_SIMPLEX,2,110,4)
    after = cv2.warpAffine(before,np.array([[1.093,0.,-2],[0.,1.093,-6]]),(640,480),
                           borderMode=cv2.BORDER_REPLICATE)
    for y in range(30,420,60):
        cv2.line(after,(5,y),(5,y+40),20,4)
    cv2.putText(after,'New',(210,240),cv2.FONT_HERSHEY_SIMPLEX,1.5,120,4)
    cv2.imwrite(str(tmp_path/'before.png'),before)
    cv2.imwrite(str(tmp_path/'after.png'),after)
    report = {}
    core,mask = changed_ink(tmp_path/'after.png',tmp_path/'video.avi',
                            dict(page_before='before.png',page_after='after.png'),tmp_path,report)
    assert report['page_comparison']['overlap_after']>.8
    for region in (core,mask):
        assert region[190:250,200:360].sum()>500
        assert region.sum()==region[190:250,200:360].sum()


def test_ocr_retry_preserves_faint_connections(tmp_path,monkeypatch):
    photo = tmp_path/'line.png'
    cv2.imwrite(str(photo),np.full((50,100),145,np.uint8))
    mask = np.zeros((50,100),bool)
    mask[10:30,10:50] = True
    expanded = mask.copy()
    expanded[10:30,50:60] = True
    def recognize(image,use_det=True):
        if np.count_nonzero(image[:,:,0]<255)>900:
            return SimpleNamespace(boxes=[np.array([[0,0],[20,15]])],txts=('Word',),scores=(.92,))
        return SimpleNamespace(boxes=[np.array([[0,0],[20,15]])],txts=('Wrd',),scores=(.74,))
    monkeypatch.setattr(ocr,'get_engine',lambda:recognize)
    result = ocr.transcribe(tmp_path,mask,photo,'on',expanded)
    assert result['text']=='Word' and result['source']=='expanded'
