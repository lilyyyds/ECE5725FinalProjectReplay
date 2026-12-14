"""PiTFT input shared by Studio preview, capture and comparison playback."""
import os
from pathlib import Path
import time

PINS = (17, 22, 23, 27)


def map_touch(x, y, size, rotation):
    x, y = {0:(x,y), 90:(y,1-x), 180:(1-x,1-y), 270:(1-y,x)}[rotation]
    return tuple(round(max(0., min(1., v))*(n-1)) for v,n in zip((x,y),size))


class Buttons:
    def __init__(self):
        self.held = set()
        self.released = {}

    def update(self, down, now):
        for pin in self.held - down:
            self.released[pin] = now
        presses = [p for p in PINS if p in down-self.held and now-self.released.get(p,-1) >= .08]
        self.held = down
        return presses


class Controls:
    def __init__(self, device='auto', rotation=270, gpio=True):
        self.device = self.gpio = None
        self.pins = []
        self.buttons = Buttons()
        self.rotation = rotation
        self.xy = [None, None]
        self.down = self.sent = False
        self.last_tap = -1.
        path = os.getenv('PIGAME_TS') or '/dev/input/touchscreen'
        if device == 'auto' and not Path(path).exists():
            for name in sorted(Path('/sys/class/input').glob('event*/device/name')):
                try:
                    description = name.read_text().lower()
                except OSError:
                    continue
                if any(key in description for key in ('touchscreen', 'ft6x06', 'ft5x06', 'stmpe-ts', 'ads7846')):
                    path = '/dev/input/' + name.parents[1].name
                    break
        if device != 'sdl' and (device != 'auto' or Path(path).exists()):
            try:
                import evdev
                self.codes = c = evdev.ecodes
                self.device = evdev.InputDevice(path if device == 'auto' else device)
                axes = dict(self.device.capabilities().get(c.EV_ABS, []))
                self.axes = {}
                for i, options in enumerate(((c.ABS_X,c.ABS_MT_POSITION_X),(c.ABS_Y,c.ABS_MT_POSITION_Y))):
                    code = next((k for k in options if k in axes), None)
                    if code is None or axes[code].max <= axes[code].min:
                        raise ValueError('Missing absolute touch axis')
                    self.axes[code] = (i,axes[code])
                print(f'Touch: {self.device.path}, rotation {rotation}', flush=True)
            except (ImportError, OSError, ValueError) as exc:
                self.close()
                print(f'Direct touch unavailable: {exc}', flush=True)
        if not self.device:
            print('Touch: SDL finger and mouse events', flush=True)
        if gpio and Path('/proc/device-tree/model').exists():
            try:
                import RPi.GPIO as GPIO
                self.gpio = GPIO
                GPIO.setmode(GPIO.BCM)
                for pin in PINS:
                    GPIO.setup(pin,GPIO.IN,pull_up_down=GPIO.PUD_UP)
                    self.pins.append(pin)
                self.buttons.held = self._pressed()
                print('GPIO ready: BCM 17 22 23 27', flush=True)
            except (ImportError, RuntimeError, ValueError, OSError) as exc:
                self._close_gpio()
                print(f'GPIO unavailable: {exc}', flush=True)

    def _pressed(self):
        return {pin for pin in self.pins if not self.gpio.input(pin)}

    def _direct(self, size):
        c = self.codes
        try:
            for event in self.device.read():
                if event.type == c.EV_ABS and event.code in self.axes:
                    i, axis = self.axes[event.code]
                    self.xy[i] = (event.value-axis.min)/(axis.max-axis.min)
                elif event.type == c.EV_KEY and event.code == c.BTN_TOUCH:
                    self.down = bool(event.value)
                elif event.type == c.EV_ABS and event.code == c.ABS_MT_TRACKING_ID:
                    self.down = event.value >= 0
                elif event.type == c.EV_SYN and event.code == c.SYN_REPORT:
                    if self.down and None not in self.xy and not self.sent:
                        self.sent = True
                        yield map_touch(*self.xy,size,self.rotation)
                    if not self.down:
                        self.sent = False
        except BlockingIOError:
            pass
        except OSError as exc:
            print(f'Touch disconnected: {exc}. Using SDL.', flush=True)
            self.device.close()
            self.device = None

    def events(self, size):
        import pygame as pg
        taps = list(self._direct(size)) if self.device else []
        for event in pg.event.get():
            if event.type == pg.FINGERDOWN:
                if not self.device:
                    taps.append(map_touch(event.x,event.y,size,0))
            elif event.type == pg.MOUSEBUTTONDOWN and event.button == 1:
                if not self.device:
                    taps.append(event.pos)
            else:
                yield event
        now = time.monotonic()
        if taps and now-self.last_tap >= .16:
            self.last_tap = now
            yield pg.event.Event(pg.MOUSEBUTTONDOWN,button=1,pos=taps[0])
        if self.gpio:
            for pin in self.buttons.update(self._pressed(),now):
                yield pg.event.Event(pg.KEYDOWN,key=pg.K_UNKNOWN,pin=pin)

    def _close_gpio(self):
        if self.pins:
            self.gpio.cleanup(self.pins)
        self.gpio = None
        self.pins = []

    def close(self):
        if self.device:
            self.device.close()
            self.device = None
        self._close_gpio()


def check_inputs(args):
    import pygame as pg
    pg.init()
    controls = Controls(args.touch_device,args.touch_rotation,not args.no_gpio)
    try:
        screen = pg.display.set_mode(tuple(args.size), pg.FULLSCREEN if args.fullscreen else 0)
        font = pg.font.Font(None,22)
        clock = pg.time.Clock()
        point, label = None, 'Tap screen or press a GPIO key'
        while True:
            for event in controls.events(screen.get_size()):
                if event.type == pg.QUIT or (event.type == pg.KEYDOWN and event.key in (pg.K_ESCAPE,pg.K_q)):
                    return
                if event.type == pg.MOUSEBUTTONDOWN:
                    point = event.pos
                    label = f'Touch {point}'
                elif hasattr(event,'pin'):
                    label = f'GPIO {event.pin}'
                else:
                    continue
                print(label,flush=True)
            screen.fill((15,26,37))
            screen.blit(font.render(label,True,'white'),(8,8))
            screen.blit(font.render('Esc / Q to exit',True,'white'),(8,32))
            if point:
                pg.draw.circle(screen,'yellow',point,9,2)
            pg.display.flip()
            clock.tick(60)
    finally:
        controls.close()
        pg.quit()
