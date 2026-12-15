"""Explicit raw video retention decision for the current Studio session."""
from pathlib import Path


def discard_video(folder):
    video = Path(folder)/'video.avi'
    if video.is_symlink() or not video.is_file():
        raise ValueError('No regular session video found')
    video.unlink()


def review_video(folder, args, controls, message='Replay closed', new=False, video_only=False,
                 results=None):
    """After a replay: the background video pass, if it still runs, then the raw video.

    While the video pass (Observed) runs, Keep (17) leaves it running; before
    New, Studio then waits for it, since a take recorded during it gets a slow
    camera and IMU gaps (takes 32-36). Stop + delete (22) stops it and deletes
    what it wrote. video_only: only that choice, no raw video question."""
    import time
    import pygame as pg
    from .session import video_status, stop_video
    folder = Path(folder)
    results = Path(results) if results else folder/'results'
    video = folder/'video.avi'

    def running():
        status = video_status(results) or {}
        return status if status.get('state') == 'running' else None

    in_use = running()
    if video_only and not in_use:
        return
    if not video.is_file() and not in_use:
        return
    pg.init()
    try:
        screen = pg.display.set_mode(tuple(args.size), pg.FULLSCREEN if args.fullscreen else 0)
        width,height = screen.get_size()
        font = pg.font.Font(None,22)
        clock = pg.time.Clock()
        confirm = waiting = False
        checked = time.time()

        def draw(lines, labels, colors):
            screen.fill((18,29,42))
            for i,line in enumerate(lines):
                text = font.render(line,True,'white')
                screen.blit(text,text.get_rect(center=(width//2,28+i*32)))
            for rect,label,color in zip(rects,labels,colors):
                pg.draw.rect(screen,color,rect,border_radius=7)
                text = font.render(label,True,'white')
                screen.blit(text,text.get_rect(center=rect.center))
            pg.display.flip()

        rects = [pg.Rect(i*width//2+6,height-78,width//2-12,60) for i in range(2)]
        while True:
            if in_use and time.time() - checked > .5:
                checked = time.time()
                in_use = running()
                if not in_use and (video_only or not video.is_file()):
                    return                      # finished: New can start
            if in_use:
                elapsed = time.time() - in_use.get('started', time.time())
                lines = ([message, f'Video pass running  {elapsed:.0f} s', 'New starts when it is done']
                         if waiting else
                         [message, f'Video pass running  {elapsed:.0f} s', 'Stop: no Observed, files deleted'])
                draw(lines, ['New now (17)' if waiting else 'Keep (17)', 'Stop + delete (22)'],
                     [(44,49,55) if waiting else (0,104,84), (156,48,43)])
            else:
                size = video.stat().st_size / 1048576
                lines = ['Permanently delete video?' if confirm else message,
                         f'Raw video   {size:.1f} MB', 'Photo and results stay saved']
                draw(lines, ['Keep (17)', 'Confirm (22)' if confirm else 'Delete (22)'],
                     [(0,104,84), (156,48,43)])
            for event in controls.events(screen.get_size()):
                if event.type == pg.QUIT:
                    return
                choice = None
                if event.type == pg.KEYDOWN:
                    if event.key in (pg.K_ESCAPE,pg.K_q,pg.K_k) or getattr(event,'pin',None) in (17,23):
                        choice = 0
                    if event.key == pg.K_d or getattr(event,'pin',None) == 22:
                        choice = 1
                elif event.type == pg.MOUSEBUTTONDOWN:
                    choice = next((i for i,r in enumerate(rects) if r.collidepoint(event.pos)),None)
                if in_use and choice == 0:
                    if new and not waiting:
                        waiting = True          # Keep: wait for it before New
                        break
                    return                      # Exit: it goes on in the background; New now
                if in_use and choice == 1:
                    draw([message, 'Stopping the video pass...', ''], ['', ''], [(44,49,55)]*2)
                    stopped = stop_video(results)
                    message = {True: 'Video pass stopped, deleted', False: 'Video pass had finished',
                               None: 'Video pass would not stop'}[stopped]
                    print(message, flush=True)
                    in_use = running()
                    if video_only or not video.is_file():
                        return
                    break
                if choice == 0:
                    return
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
