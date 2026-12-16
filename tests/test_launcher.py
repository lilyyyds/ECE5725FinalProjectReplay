from types import SimpleNamespace

from smart_note.launcher import Hold, launch, studio_command


def test_hold_fires_once_after_the_time_and_only_after_a_release():
    hold = Hold(2.)
    assert not any(hold.update(True, t) for t in (0., 1., 2.5, 5.))     # held from before: ignored
    assert not hold.update(False, 5.1)
    assert not hold.update(True, 6.) and not hold.update(True, 7.9)
    assert abs(hold.progress(7.) - .5) < 1e-9
    assert hold.update(True, 8.)                                          # 2 s without a break
    assert not hold.update(True, 20.)                                     # still held: once only
    hold.update(False, 21.)
    assert not hold.update(True, 22.) and not hold.update(False, 23.)     # a short press does nothing
    assert hold.progress(23.) == 0.


def test_studio_command_defaults_to_a_live_recording():
    assert studio_command([])[-4:] == ['studio', '--fullscreen', '--green-led', '--with-imu']
    assert studio_command(['--', '--with-imu'])[-2:] == ['studio', '--with-imu']


def test_launcher_releases_the_button_and_screen_before_studio_and_waits_again():
    events = []

    class Pin:
        # Still held after the previous exit, released, then held until it fires.
        states = iter([True] * 3 + [False] * 2 + [True] * 1000)

        def __init__(self, pin):
            self.closed = False
            events.append(('pin', pin))

        def down(self):
            return next(self.states)

        def close(self):
            self.closed = True
            events.append('pin closed')

    class Screen:
        made = 0

        def __init__(self, size, fullscreen, pin, seconds):
            Screen.made += 1
            self.first = Screen.made == 1

        def poll(self, progress, note):
            return False, not self.first          # the second wait: Esc on the waiting screen

        def close(self):
            events.append('screen closed')

    def run(command):
        events.append(('run', command[-1]))
        return 0

    args = SimpleNamespace(pin=17, hold=.05, studio_args=[], no_screen=False, size=[320, 240], fullscreen=False)
    assert launch(args, run=run, make_pin=Pin, make_screen=Screen) == 0
    assert events[:4] == [('pin', 17), 'pin closed', 'screen closed', ('run', '--with-imu')]
    assert events[4:] == [('pin', 17), 'pin closed', 'screen closed']     # waiting again, then quit


def test_waiting_screen_takes_space_as_the_button_and_esc_to_quit(monkeypatch):
    monkeypatch.setenv('SDL_VIDEODRIVER', 'dummy')
    import pygame
    from smart_note.launcher import Screen
    screen = Screen((320, 240), False, 17, 2.)
    try:
        assert screen.poll(.5, 'Last run ended normally') == (False, False)
        pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_SPACE))
        assert screen.poll(.5, '') == (True, False)
        pygame.event.post(pygame.event.Event(pygame.KEYUP, key=pygame.K_SPACE))
        pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_ESCAPE))
        assert screen.poll(0., '') == (False, True)
    finally:
        screen.close()
    assert not pygame.get_init()
