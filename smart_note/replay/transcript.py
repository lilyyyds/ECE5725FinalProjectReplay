"""Multiline transcript corrections for replay. Keep model output intact."""
import json
from pathlib import Path
from tempfile import NamedTemporaryFile


def transcript_root(folder):
    folder = Path(folder)
    if (folder.name in {'image', 'video', 'fused', 'estimated'}
            and (folder.parent/'quality.json').is_file()):
        return folder.parent
    return folder


def read_text(root, report=None):
    if (root/'ocr_corrected.txt').is_file():
        return (root/'ocr_corrected.txt').read_text(encoding='utf-8').removesuffix('\n')
    if (root/'ocr.txt').is_file():
        return (root/'ocr.txt').read_text(encoding='utf-8').removesuffix('\n')
    if report is None and (root/'quality.json').is_file():
        report = json.loads((root/'quality.json').read_text(encoding='utf-8'))
    return ((report or {}).get('ocr') or {}).get('text') or ''


def save_text(root, value):
    with NamedTemporaryFile('w', encoding='utf-8', dir=root, delete=False) as stream:
        temp = Path(stream.name)
        try:
            stream.write(value+'\n')
            stream.close()
            temp.replace(root/'ocr_corrected.txt')
        finally:
            temp.unlink(missing_ok=True)


def wrap_rows(text, font, width):
    """Map visual rows to text offsets without saving soft line breaks."""
    rows = []
    offset = 0
    for line in text.split('\n'):
        start = offset
        for i in range(offset+1, offset+len(line)+1):
            if i-start>1 and font.size(text[start:i])[0]>width:
                space = text.rfind(' ',start,i-1)
                end = space+1 if space>=start else i-1
                rows.append((start,end))
                start = end
        offset += len(line)
        rows.append((start,offset))
        offset += 1
    return rows


def edit(screen, controls, root, value):
    """Pause replay while editing. Return None on window close."""
    import pygame as pg

    width, height = screen.get_size()
    title = pg.font.Font(None, 24)
    font = pg.font.Font(None, 24)
    small = pg.font.Font(None, 17)
    field = pg.Rect(8, 34, width-54, height-108)
    inset = field.inflate(-12,-8)
    step = font.get_linesize()+2
    count = max(1,inset.h//step)
    arrows = [pg.Rect(width-41,field.y+i*(field.h//2),34,field.h//2-3) for i in range(2)]
    buttons = [pg.Rect(i*width//2+5, height-46, width//2-10, 41) for i in range(2)]
    clock = pg.time.Clock()
    draft = value
    cursor = len(value) if '\n' not in value else 0
    message = ''
    top = 0
    rows = wrap_rows(draft,font,inset.w-3)

    def current():
        return next(i for i,(_,end) in enumerate(rows)
                    if cursor<end or (cursor==end and (end==len(draft) or draft[end]=='\n')))

    def at(row, x):
        start,end = rows[row]
        if end<len(draft) and draft[end]!='\n':
            end -= 1
        return min(range(start,end+1),key=lambda j: abs(font.size(draft[start:j])[0]-x))

    def insert(text):
        nonlocal cursor, draft
        draft = draft[:cursor]+text+draft[cursor:]
        cursor += len(text)

    pg.key.start_text_input()
    try:
        while True:
            clock.tick(30)
            events = list(controls.events(screen.get_size()) if controls else pg.event.get())
            for event in events:
                save = False
                before = draft
                if event.type == pg.QUIT:
                    return None
                if event.type == pg.MOUSEBUTTONDOWN and event.button == 1:
                    if buttons[0].collidepoint(event.pos):
                        return value
                    save = buttons[1].collidepoint(event.pos)
                    if field.collidepoint(event.pos):
                        row = top+max(0,min(count-1,(event.pos[1]-inset.y)//step))
                        cursor = at(row,event.pos[0]-inset.x) if row<len(rows) else len(draft)
                    for i,rect in enumerate(arrows):
                        if rect.collidepoint(event.pos):
                            row = max(0,min(len(rows)-1,current()+(1 if i else -1)))
                            cursor = rows[row][0]
                elif event.type == pg.TEXTINPUT:
                    insert(''.join(c for c in event.text if c.isprintable()))
                elif event.type == pg.KEYDOWN:
                    pin = getattr(event,'pin',None)
                    key = event.key
                    if key == pg.K_ESCAPE or pin == 23:
                        return value
                    enter = key in (pg.K_RETURN,pg.K_KP_ENTER)
                    save = pin == 17 or (enter and getattr(event,'mod',0)&(pg.KMOD_CTRL|pg.KMOD_META))
                    if enter and not save:
                        insert('\n')
                    elif key == pg.K_BACKSPACE and cursor:
                        draft = draft[:cursor-1]+draft[cursor:]
                        cursor -= 1
                    elif key == pg.K_DELETE:
                        draft = draft[:cursor]+draft[cursor+1:]
                    elif key == pg.K_HOME:
                        cursor = draft.rfind('\n',0,cursor)+1
                    elif key == pg.K_END:
                        cursor = draft.find('\n',cursor)
                        if cursor<0:
                            cursor = len(draft)
                    elif key == pg.K_LEFT:
                        cursor = max(0,cursor-1)
                    elif key == pg.K_RIGHT:
                        cursor = min(len(draft),cursor+1)
                    elif key in (pg.K_UP,pg.K_DOWN):
                        row = current()
                        target = row+(-1 if key==pg.K_UP else 1)
                        if 0<=target<len(rows):
                            cursor = at(target,font.size(draft[rows[row][0]:cursor])[0])
                if draft!=before:
                    rows = wrap_rows(draft,font,inset.w-3)
                if save:
                    try:
                        save_text(root,draft)
                        return draft
                    except OSError as exc:
                        print(f'Could not save transcript: {exc}',flush=True)
                        message = 'Save failed. Check storage.'
            row = current()
            top = max(0,row-count+1,min(top,row,len(rows)-count))
            screen.fill((22,28,38))
            screen.blit(title.render('OCR text',True,'white'),(10,8))
            progress = small.render(f'Row {row+1} / {len(rows)}',True,(185,210,220))
            screen.blit(progress,(width-10-progress.get_width(),11))
            pg.draw.rect(screen,'white',field,border_radius=5)
            screen.set_clip(inset)
            for i,(start,end) in enumerate(rows[top:top+count]):
                y = inset.y+i*step
                text = draft[start:end] if draft else 'Type text here'
                screen.blit(font.render(text,True,(28,42,53) if draft else (133,144,152)),(inset.x,y))
                if i+top==row and pg.time.get_ticks()%1000<650:
                    x = inset.x+font.size(draft[start:cursor])[0]
                    pg.draw.rect(screen,(15,120,103),(x,y,2,step-2))
            screen.set_clip(None)
            for i,rect in enumerate(arrows):
                pg.draw.rect(screen,(47,91,112),rect,border_radius=5)
                x,y = rect.center
                dy = 5 if i else -5
                pg.draw.lines(screen,'white',False,[(x-8,y-dy),(x,y+dy),(x+8,y-dy)],3)
            hint = message or 'Enter for new line  /  Ctrl+Enter to save'
            screen.blit(small.render(hint,True,(255,185,145) if message else (185,210,220)),(10,field.bottom+6))
            for rect,label,color in zip(buttons,('Cancel','Save'),((47,91,112),(15,120,103))):
                pg.draw.rect(screen,color,rect,border_radius=5)
                text = title.render(label,True,'white')
                screen.blit(text,text.get_rect(center=rect.center))
            pg.display.flip()
    finally:
        pg.key.stop_text_input()
