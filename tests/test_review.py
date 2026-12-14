import pytest
import cv2
import numpy as np
from smart_note.capture.record_video import VideoSession
from smart_note.session import process
from smart_note.pipeline import load_engine


def test_small_faint_ink_on_uneven_paper(tmp_path):
    folder = tmp_path/'recording'
    session = VideoSession(folder)
    frame = np.full((240,320,3), 215, np.uint8)
    frame[:, :50] = 50
    for i in range(16):
        if i == 9:
            cv2.line(frame,(200,120),(200,145),(182,182,182),2)
        if i == 11:
            cv2.line(frame,(200,145),(220,145),(182,182,182),2)
        session.write(frame,i*33000000,-1)
    session.save_photo(frame)
    session.close()
    out = tmp_path/'result'
    report = process(folder,out)
    assert report['video_coverage'] > .7
    engine = load_engine(out/'video')
    assert engine.mask[130,200] and not engine.mask[:,:50].any()
    from smart_note.replay.pitft_ui import focus_view
    frame = focus_view(engine,engine.frame(engine.duration))
    assert frame.shape[0] < 100 and frame.min() < 100


def test_retention_keeps_photo_and_results(tmp_path):
    from smart_note.retention import discard_video
    video = tmp_path/'video.avi'
    photo = tmp_path/'handwriting_000.png'
    video.write_bytes(b'video')
    photo.write_bytes(b'photo')
    discard_video(tmp_path)
    assert not video.exists() and photo.read_bytes() == b'photo'


def test_review_prompt(tmp_path,monkeypatch):
    from types import SimpleNamespace
    from smart_note.retention import review_video
    monkeypatch.setenv('SDL_VIDEODRIVER','dummy')
    monkeypatch.setenv('SDL_AUDIODRIVER','dummy')
    import pygame
    args = SimpleNamespace(size=(320,240),fullscreen=False)
    video = tmp_path/'video.avi'
    video.write_bytes(b'test')
    for pins, expected in [([22,17],True),([23],True),([22,22],False)]:
        events = iter(pins)
        controls = SimpleNamespace(events=lambda size:[pygame.event.Event(
            pygame.KEYDOWN,key=pygame.K_UNKNOWN,pin=next(events))])
        review_video(tmp_path,args,controls)
        assert video.exists() == expected


def test_unchanged_page_does_not_replay_existing_ink(tmp_path):
    session = VideoSession(tmp_path/'session')
    frame = np.full((80,120,3),255,np.uint8)
    cv2.line(frame,(50,10),(50,60),(0,0,0),3)
    for i in range(10):
        session.write(frame,i*33000000,-1)
    session.save_photo(frame)
    session.close()
    with pytest.raises(ValueError,match='No new ink'):
        process(tmp_path/'session',tmp_path/'out')
    assert not (tmp_path/'out/image/strokes.json').exists()


@pytest.mark.parametrize('shift',[0,1,7,14])
def test_only_added_letter_is_replayed(tmp_path,shift):
    folder = tmp_path/'session'
    session = VideoSession(folder)
    for i in range(20):
        frame = np.full((120,180,3),230 if i < 10 else 210,np.uint8)
        dx = shift if i>=10 else 0
        cv2.putText(frame,'A',(15+dx,85),cv2.FONT_HERSHEY_SIMPLEX,2,(25,25,25),4,cv2.LINE_AA)
        if i>=10:
            cv2.line(frame,(110,25),(110,85),(15,15,15),4)
        if i>=14:
            cv2.line(frame,(110,85),(150,85),(15,15,15),4)
        session.write(frame,i*33000000,-1)
    session.save_photo(frame)
    session.close()
    out = tmp_path/'out'
    process(folder,out)
    for mode in ('image','video'):
        engine = load_engine(out/mode)
        assert not engine.mask[:,:90].any()
        assert engine.mask[50,110] and engine.mask[85,135]
        assert (engine.frame(engine.duration)[:,:90]==255).all()


@pytest.mark.parametrize('add_letter',[False,True])
def test_registered_existing_notes_with_focus_and_exposure_change(tmp_path,add_letter):
    folder = tmp_path/'session'
    session = VideoSession(folder)
    before = np.full((240,320,3),225,np.uint8)
    cv2.putText(before,'ABC',(35,130),cv2.FONT_HERSHEY_SIMPLEX,1.6,(65,65,65),3,cv2.LINE_AA)
    matrix = cv2.getRotationMatrix2D((160,120),2,1.015)
    matrix[:,2] += [7,-5]
    after = cv2.warpAffine(before,matrix,(320,240),borderMode=cv2.BORDER_REPLICATE)
    after = cv2.convertScaleAbs(after,alpha=1.25,beta=-65)
    before = cv2.GaussianBlur(before,(7,7),1.4)
    if add_letter:
        cv2.putText(after,'L',(205,130),cv2.FONT_HERSHEY_SIMPLEX,1.6,(15,15,15),3)
    for i in range(18):
        session.write(before if i<10 else after,i*33000000,-1)
    session.save_reference('page_before',[before[:,:,0]]*5)
    session.save_reference('page_after',[after[:,:,0]]*3)
    session.save_photo(after)
    session.close()
    out = tmp_path/'out'
    if not add_letter:
        with pytest.raises(ValueError,match='No new ink'):
            process(folder,out)
        return
    process(folder,out)
    mask = load_engine(out/'image').mask
    assert not mask[:,:190].any()
    assert mask[:,200:].sum()>150


def test_registration_ignores_camera_noise():
    from smart_note.vision.page_change import register_page
    rng = np.random.default_rng(4)
    a,b = rng.normal(185,9,(2,480,640)).astype('uint8')
    cv2.line(b,(40,40),(40,120),20,3)
    _,report = register_page(a,b)
    assert report['original_ink_pixels'] < 80


def test_unrelated_pages_fail_alignment():
    from smart_note.vision.page_change import register_page
    a = np.full((120,240),230,np.uint8)
    b = a.copy()
    cv2.putText(a,'A',(20,85),cv2.FONT_HERSHEY_SIMPLEX,2,25,4)
    cv2.putText(b,'L',(150,85),cv2.FONT_HERSHEY_SIMPLEX,2,25,4)
    _,report = register_page(a,b)
    assert report['original_ink_pixels']>=80 and report['overlap_after']<.45
