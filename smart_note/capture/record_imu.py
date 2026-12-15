"""Record raw SI sensor readings against a shared host monotonic clock."""
import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import time


# A flexing cable can make one I2C read fail. Skip up to this many in a row
# (at 100 Hz the gap stays within the 50 ms that processing accepts).
READ_RETRIES = 3
REOPENS = 5            # then reconnect the sensor, at most this many times per take


def record_session(read, folder, hz=100., seconds=0., stop=None, label='', session_id='',
                   clock=time.monotonic_ns, sleep=time.sleep, origin_ns=None, ready=None,
                   hold_required=False, calibration=None, on_hold=None,
                   filter_preset='current', complementary=True, reopen=None):
    if not math.isfinite(hz) or not 1 <= hz <= 104:
        raise ValueError('Polling rate must be between 1 and 104 Hz')
    if not math.isfinite(seconds) or seconds < 0:
        raise ValueError('Duration must be nonnegative; zero records until stopped')
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    start = clock() if origin_ns is None else origin_ns
    meta = dict(schema_version=1, label=label, session_id=session_id,
                started_utc=datetime.now(timezone.utc).isoformat(),
                monotonic_origin_ns=start, timestamp_basis='host read-start relative to START',
                acceleration_units='m/s^2', gyro_units='rad/s',
                requested_hz=hz, samples=0, status='recording')
    if hold_required:
        import numpy as np
        from ..imu_processing import hold_reference
        hold = []
        meta.update(hold_required=True, gyro_calibration=calibration, filter_preset=filter_preset,
                    complementary=complementary)
    events = [dict(event='START', timestamp_ns=0)]
    (folder / 'metadata.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
    (folder / 'events.json').write_text(json.dumps(events, indent=2), encoding='utf-8')
    deadline = start
    first = last = None
    failures = 0
    try:
        with (folder / 'imu.csv').open('x', newline='', encoding='utf-8') as stream:
            writer = csv.writer(stream)
            writer.writerow(['timestamp_ns', 'ax', 'ay', 'az', 'gx', 'gy', 'gz'])
            if ready is not None:
                ready()
            while True:
                now = clock()
                if (seconds and now - start >= seconds * 1e9) or (stop and stop()):
                    meta['status'] = 'completed'
                    break
                try:
                    values = tuple(read())
                    if len(values) != 6 or not all(math.isfinite(v) for v in values):
                        raise ValueError('Sensor returned an invalid six-axis sample')
                except (OSError, RuntimeError, ValueError) as exc:
                    failures += 1
                    meta['read_errors'] = meta.get('read_errors', 0) + 1
                    if failures > READ_RETRIES:
                        if reopen is None or meta.get('reopened', 0) >= REOPENS:
                            meta.update(status='sensor_error', error=str(exc))
                            break
                        # A stuck bus often recovers once the sensor is opened again.
                        try:
                            read = reopen()
                        except Exception as again:
                            meta.update(status='sensor_error', error=f'{exc}; reopen failed: {again}')
                            break
                        meta['reopened'] = meta.get('reopened', 0) + 1
                        meta['last_read_error'] = str(exc)
                        failures = 0
                    deadline += round(1e9 / hz)
                    current = clock()
                    if deadline < current:
                        deadline = current + round(1e9 / hz)
                    sleep(max(0., (deadline - current) / 1e9))
                    continue
                failures = 0
                stamp = now - start
                writer.writerow([stamp, *values])
                if hold_required and 'hold_status' not in meta:
                    if stamp < 1_000_000_000:
                        hold.append((stamp/1e9,*values))
                    else:
                        samples = np.asarray(hold).reshape(-1,7)
                        try:
                            hold_reference(samples[:,0],samples[:,1:],calibration)
                            meta['hold_status'] = 'ok'
                        except ValueError as exc:
                            meta['hold_status'] = str(exc)
                        if on_hold:
                            on_hold(hold_status=meta['hold_status'])
                meta['samples'] += 1
                first = stamp if first is None else first
                last = stamp
                if meta['samples'] % max(1, int(hz)) == 0:
                    stream.flush()
                deadline += round(1e9 / hz)
                current = clock()
                if deadline < current:
                    deadline = current + round(1e9 / hz)
                sleep(max(0., (deadline - current) / 1e9))
    except KeyboardInterrupt:
        meta['status'] = 'stopped'
    except BaseException:
        meta['status'] = 'error'
        raise
    finally:
        events.append(dict(event='DONE', timestamp_ns=clock() - start))
        meta['elapsed_seconds'] = events[-1]['timestamp_ns'] / 1e9
        meta['observed_hz'] = ((meta['samples'] - 1) * 1e9 / (last - first)
                               if meta['samples'] > 1 and last > first else None)
        (folder / 'events.json').write_text(json.dumps(events, indent=2), encoding='utf-8')
        (folder / 'metadata.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
    return meta


I2C_TIMEOUT = 0x0702        # linux/i2c-dev.h, argument in units of 10 ms


def set_i2c_timeout(bus=1, timeout_ms=50):
    """Shorten the kernel I2C timeout from 1 s. A failed read then leaves a gap of
    50 ms in the IMU log instead of a full second. The setting holds for the
    adapter until reboot; it is skipped where the bus cannot be opened."""
    import fcntl
    import os
    try:
        fd = os.open(f'/dev/i2c-{bus}', os.O_RDWR)
    except OSError:
        return False
    try:
        fcntl.ioctl(fd, I2C_TIMEOUT, max(1, timeout_ms // 10))
        return True
    except OSError:
        return False
    finally:
        os.close(fd)


class ISM330Reader:
    """Lazily load Pi libraries, validate chip identity, and retain raw gravity."""
    def __init__(self, address=0x6A):
        set_i2c_timeout()
        import board
        from adafruit_bus_device.i2c_device import I2CDevice
        from adafruit_lsm6ds import Rate, AccelRange, GyroRange
        from adafruit_lsm6ds.ism330dhcx import ISM330DHCX
        self.bus = board.I2C()
        try:
            response = bytearray(1)
            with I2CDevice(self.bus, address) as device:
                device.write_then_readinto(bytes([0x0F]), response)
            if response[0] != 0x6B:
                raise ValueError(f'Expected ISM330DHCX identity 0x6b; got 0x{response[0]:02x}')
            self.sensor = ISM330DHCX(self.bus, address=address)
            self.sensor.accelerometer_data_rate = Rate.RATE_104_HZ
            self.sensor.gyro_data_rate = Rate.RATE_104_HZ
            self.sensor.accelerometer_range = AccelRange.RANGE_4G
            self.sensor.gyro_range = GyroRange.RANGE_500_DPS
        except BaseException:
            self.bus.deinit()
            raise

    def read(self):
        return (*self.sensor.acceleration, *self.sensor.gyro)

    def close(self):
        self.bus.deinit()
