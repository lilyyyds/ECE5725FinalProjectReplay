"""Explicit raw video retention decision for the current Studio session."""
from pathlib import Path


def discard_video(folder):
    video = Path(folder)/'video.avi'
    if video.is_symlink() or not video.is_file():
        raise ValueError('No regular session video found')
    video.unlink()


def review_video(folder, args, controls, message='Replay closed'):
    import pygame as pg
    from .session import video_status
    video = Path(folder)/'video.avi'
    if not video.is_file():
        return
    # The background video pass still reads it: no delete until it is done.
    in_use = (video_status(Path(folder)/'results') or {}).get('state') == 'running'
    pg.init()
    try:
        screen = pg.display.set_mode(tuple(args.size), pg.FULLSCREEN if args.fullscreen else 0)
        width,height = screen.get_size()
        font = pg.font.Font(None,22)
        clock = pg.time.Clock()
        size = video.stat().st_size / 1048576
        confirm = False
        while True:
            screen.fill((18,29,42))
            lines = [message, f'Raw video   {size:.1f} MB',
                     'Observed still processing it' if in_use else 'Photo and results stay saved']
            if confirm:
                lines[0] = 'Permanently delete video?'
            for i,line in enumerate(lines):
                text = font.render(line,True,'white')
                screen.blit(text,text.get_rect(center=(width//2,28+i*32)))
            labels = ['Keep (17)', 'In use' if in_use else 'Confirm (22)' if confirm else 'Delete (22)']
            rects = [pg.Rect(i*width//2+6,height-78,width//2-12,60) for i in range(2)]
            for rect,label,color in zip(rects,labels,[(0,104,84),(44,49,55) if in_use else (156,48,43)]):
                pg.draw.rect(screen,color,rect,border_radius=7)
                text = font.render(label,True,'white')
                screen.blit(text,text.get_rect(center=rect.center))
            pg.display.flip()
            for event in controls.events(screen.get_size()):
                if event.type == pg.QUIT:
                    return
                choice = None
                if event.type == pg.KEYDOWN:
                    if event.key in (pg.K_ESCAPE,pg.K_q,pg.K_k) or getattr(event,'pin',None) in (17,23):
                        return
                    if event.key == pg.K_d or getattr(event,'pin',None) == 22:
                        choice = 1
                elif event.type == pg.MOUSEBUTTONDOWN:
                    choice = next((i for i,r in enumerate(rects) if r.collidepoint(event.pos)),None)
                if choice == 0:
                    return
                if choice == 1 and in_use:
                    in_use = (video_status(Path(folder)/'results') or {}).get('state') == 'running'
                    break
                if choice == 1:
                    if confirm:
                        discard_video(folder)
                        print(f'Deleted {video}',flush=True)
                        return
                    confirm = True
                    break
            clock.tick(30)
    finally:
        pg.quit()
