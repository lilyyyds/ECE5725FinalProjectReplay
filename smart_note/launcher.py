"""Hold-to-record launcher for the PiTFT.

While Studio is not running, the screen says which button to hold. Holding it
for a few seconds starts Studio; when Studio exits, the launcher waits again.
The launcher lets go of the GPIO pins and the display before Studio starts, so
Studio reads the same buttons as usual. The button must be released between two
starts, so the press that leaves Studio cannot start it again.
"""
from pathlib import Path
import subprocess
import sys
import time

from .controls import PINS

DEFAULT_STUDIO = ('--fullscreen', '--green-led', '--with-imu')
POLL_S = .02


class Hold:
    """Fires once when the button has been down for `seconds` without a break.
    It must be seen up first, so a button already held does not count."""

    def __init__(self, seconds):
        self.seconds = seconds
        self.since = None
        self.armed = False

    def update(self, down, now):
        if not down:
            self.since, self.armed = None, True
            return False
        if not self.armed:
            return False
        if self.since is None:
            self.since = now
        if now - self.since >= self.seconds:
            self.since, self.armed = None, False
            return True
        return False

    def progress(self, now):
        return 0. if self.since is None else min(1., (now - self.since) / self.seconds)


class Pin:
    """One active-low button with a pull-up, as Studio wires them."""

    def __init__(self, pin):
        self.pin, self.gpio = pin, None
        if not Path('/proc/device-tree/model').exists():
            return
        try:
            import RPi.GPIO as GPIO
            GPIO.setmode(GPIO.BCM)
            GPIO.setup(pin, GPIO.IN, pull_up_down=GPIO.PUD_UP)
            self.gpio = GPIO
        except (ImportError, RuntimeError, ValueError, OSError) as exc:
            print(f'GPIO unavailable: {exc}', flush=True)

    def down(self):
        return bool(self.gpio) and not self.gpio.input(self.pin)

    def close(self):
        if self.gpio:
            self.gpio.cleanup([self.pin])
            self.gpio = None


class Screen:
    """Waiting screen. Space or Enter held on a keyboard counts as the button."""

    def __init__(self, size, fullscreen, pin, seconds):
        import pygame
        self.pg = pygame
        pygame.init()
        self.screen = pygame.display.set_mode(size, pygame.FULLSCREEN if fullscreen else 0)
        pygame.display.set_caption('Hold to record')
        self.big, self.small = pygame.font.Font(None, 30), pygame.font.Font(None, 20)
        self.lines = (f'Hold button {pin} for {seconds:g} s', 'to start a recording')
        self.keys = set()

    def poll(self, progress, note):
        """Draw; returns (keyboard button down, quit asked)."""
        pg = self.pg
        quit_asked = False
        for event in pg.event.get():
            if event.type == pg.QUIT:
                quit_asked = True
            elif event.type == pg.KEYDOWN:
                if event.key in (pg.K_ESCAPE, pg.K_q):
                    quit_asked = True
                elif event.key in (pg.K_SPACE, pg.K_RETURN):
                    self.keys.add(event.key)
            elif event.type == pg.KEYUP:
                self.keys.discard(event.key)
        width, height = self.screen.get_size()
        self.screen.fill((15, 26, 37))
        for i, (font, text) in enumerate(((self.big, self.lines[0]), (self.big, self.lines[1]))):
            label = font.render(text, True, (235, 240, 245))
            self.screen.blit(label, ((width - label.get_width()) // 2, height // 2 - 52 + 30 * i))
        bar = pg.Rect(30, height // 2 + 20, width - 60, 16)
        pg.draw.rect(self.screen, (90, 100, 115), bar, 1, border_radius=4)
        if progress > 0:
            pg.draw.rect(self.screen, (70, 200, 100), pg.Rect(bar.x, bar.y, round(bar.width * progress), bar.height),
                         border_radius=4)
        if note:
            label = self.small.render(note, True, (160, 170, 185))
            self.screen.blit(label, ((width - label.get_width()) // 2, height - 30))
        pg.display.flip()
        return bool(self.keys), quit_asked

    def close(self):
        self.pg.quit()


def studio_command(extra):
    extra = list(extra)
    if extra[:1] == ['--']:
        extra = extra[1:]
    return [sys.executable, '-m', 'smart_note', 'studio', *(extra or DEFAULT_STUDIO)]


def wait_for_hold(hold, button, screen=None, note='', clock=time.monotonic, sleep=time.sleep):
    """Block until the hold fires (True) or the screen asks to quit (False)."""
    while True:
        now = clock()
        keys, quit_asked = screen.poll(hold.progress(now), note) if screen else (False, False)
        if quit_asked:
            return False
        if hold.update(button.down() or keys, now):
            return True
        sleep(POLL_S)


def launch(args, run=subprocess.call, make_pin=Pin, make_screen=Screen):
    """Wait, start Studio, wait again; stops on Esc/Q on the waiting screen or Ctrl+C."""
    if args.pin not in PINS:
        raise ValueError(f'Use one of the PiTFT buttons {PINS}')
    command = studio_command(args.studio_args)
    note = ''
    print(f'Hold GPIO {args.pin} for {args.hold:g} s to run: {" ".join(command[1:])}', flush=True)
    while True:
        button = make_pin(args.pin)
        screen = None if args.no_screen else make_screen(tuple(args.size), args.fullscreen, args.pin, args.hold)
        try:
            if not wait_for_hold(Hold(args.hold), button, screen, note):
                return 0
        except KeyboardInterrupt:
            return 0
        finally:
            button.close()
            if screen:
                screen.close()
        print('Starting Studio', flush=True)
        try:
            code = run(command)
        except KeyboardInterrupt:
            return 0
        note = 'Last run ended normally' if code == 0 else f'Last run exited with code {code}'
        print(f'Studio exited ({code}); waiting for the button again', flush=True)
