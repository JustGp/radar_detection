#!/usr/bin/env python3
"""
Live point-cloud viewer for the TI IWR6843AOPEVM (mmWave SDK 3.x out-of-box demo).

- Sends a .cfg to the CLI port (115200 baud)
- Reads the TLV stream from the DATA port (921600 baud)
- Plots EVERY detected point (no filtering): top view (X-Y) + 3D view
- Optional CSV logging

Usage:
    python iwr6843_pointcloud.py --cli COM5 --data COM6
    python iwr6843_pointcloud.py --cli /dev/ttyACM0 --data /dev/ttyACM1 --cfg my.cfg --log out.csv
    python iwr6843_pointcloud.py --data COM6 --no-config     # sensor already configured/running

Requires: pip install pyserial numpy matplotlib
"""
import argparse
import csv
import queue
import struct
import threading
import time

import numpy as np
import serial
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

# ----------------------------------------------------------------------------
# Default configuration (mmWave SDK 3.x out-of-box demo, IWR6843 4RX/3TX).
# Replace with the .cfg that matches YOUR firmware + use case if you have one
# (e.g. exported from the mmWave Demo Visualizer).
# ----------------------------------------------------------------------------
DEFAULT_CFG = """
sensorStop
flushCfg
dfeDataOutputMode 1
channelCfg 15 7 0
adcCfg 2 1
adcbufCfg -1 0 1 1 1
profileCfg 0 60.75 30.00 25.00 59.10 0 0 54.46 1 96 2950.00 0 0 30
chirpCfg 0 0 0 0 0 0 0 1
chirpCfg 1 1 0 0 0 0 0 2
chirpCfg 2 2 0 0 0 0 0 4
frameCfg 0 2 96 0 100 1 0
lowPower 0 0
guiMonitor -1 1 0 0 0 0 0 0
cfarCfg -1 0 2 8 4 3 0 15.0 0
cfarCfg -1 1 0 4 2 3 1 15.0 0
multiObjBeamForming -1 1 0.5
clutterRemoval -1 0
calibDcRangeSig -1 0 -5 8 256
extendedMaxVelocity -1 0
lvdsStreamCfg -1 0 0 0
compRangeBiasAndRxChanPhase 0.0 1 0 1 0 1 0 1 0 1 0 1 0 1 0 1 0 1 0 1 0 1 0 1 0
measureRangeBiasAndRxChanPhase 0 1.5 0.2
CQRxSatMonitor 0 3 5 123 0
CQSigImgMonitor 0 111 4
analogMonitor 0 0
aoaFovCfg -1 -90 90 -90 90
cfarFovCfg -1 0 0 8.92
cfarFovCfg -1 1 -1 1.00
calibData 0 0 0
sensorStart
"""

MAGIC = b"\x02\x01\x04\x03\x06\x05\x08\x07"
HEADER_STRUCT = struct.Struct("<8I")  # version, totalLen, platform, frame, cpuCycles, numObj, numTLV, subframe
HEADER_LEN = len(MAGIC) + HEADER_STRUCT.size  # 40 bytes
MAX_PACKET = 1 << 17

TLV_DETECTED_POINTS = 1      # float x,y,z,velocity  (16 B/pt)
TLV_SIDE_INFO = 7            # uint16 snr, uint16 noise (4 B/pt)
TLV_SPHERICAL_POINTS = 1020  # compressed spherical (SDK 3.6+ / toolbox)


# ----------------------------------------------------------------------------
# Sensor configuration
# ----------------------------------------------------------------------------
def send_config(cli: serial.Serial, text: str):
    cli.reset_input_buffer()
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("%"):
            continue
        cli.write((line + "\n").encode())
        t0, resp = time.time(), b""
        while time.time() - t0 < 3:
            resp += cli.read(cli.in_waiting or 1)
            if b"Done" in resp or b"Error" in resp:
                break
        status = "ok" if b"Done" in resp else "!! " + resp.decode(errors="replace").strip()
        print(f"[cfg] {line[:60]:<60} {status}")
        time.sleep(0.02)


# ----------------------------------------------------------------------------
# Frame parsing
# ----------------------------------------------------------------------------
def decode_frame(frame: bytes):
    """Return dict(frame, points[N,4]=x,y,z,v, snr[N] or None)."""
    _, _, _, frame_no, _, num_obj, num_tlv, _ = HEADER_STRUCT.unpack_from(frame, len(MAGIC))
    off = HEADER_LEN
    pts = np.empty((0, 4), dtype=np.float32)
    snr = None

    for _ in range(num_tlv):
        if off + 8 > len(frame):
            break
        t, l = struct.unpack_from("<II", frame, off)
        off += 8
        payload = frame[off:off + l]
        off += l

        if t == TLV_DETECTED_POINTS:
            n = len(payload) // 16
            pts = np.frombuffer(payload[: n * 16], dtype="<f4").reshape(n, 4)
        elif t == TLV_SIDE_INFO:
            n = len(payload) // 4
            snr = np.frombuffer(payload[: n * 4], dtype="<u2").reshape(n, 2)[:, 0]
        elif t == TLV_SPHERICAL_POINTS and len(payload) >= 20:
            el_u, az_u, dop_u, rng_u, snr_u = struct.unpack_from("<5f", payload, 0)
            body = payload[20:]
            n = len(body) // 8
            raw = np.frombuffer(body[: n * 8],
                                dtype=[("el", "i1"), ("az", "i1"), ("dop", "<i2"),
                                       ("rng", "<u2"), ("snr", "<u2")])
            el = raw["el"] * el_u
            az = raw["az"] * az_u
            r = raw["rng"] * rng_u
            x = r * np.cos(el) * np.sin(az)
            y = r * np.cos(el) * np.cos(az)
            z = r * np.sin(el)
            pts = np.stack([x, y, z, raw["dop"] * dop_u], axis=1).astype(np.float32)
            snr = raw["snr"] * snr_u

    if snr is not None and len(snr) != len(pts):
        snr = None
    return {"frame": frame_no, "points": pts, "snr": snr}


def extract_frames(buf: bytearray):
    """Pull every complete frame out of buf (in place)."""
    frames = []
    while True:
        i = buf.find(MAGIC)
        if i < 0:
            del buf[:-(len(MAGIC) - 1)]  # keep a possible partial magic word
            break
        if i > 0:
            del buf[:i]
        if len(buf) < HEADER_LEN:
            break
        total_len = HEADER_STRUCT.unpack_from(buf, len(MAGIC))[1]
        if total_len < HEADER_LEN or total_len > MAX_PACKET:
            del buf[: len(MAGIC)]  # false magic match, resync
            continue
        if len(buf) < total_len:
            break
        frames.append(bytes(buf[:total_len]))
        del buf[:total_len]
    return frames


def reader_thread(data: serial.Serial, q: queue.Queue, stop: threading.Event):
    buf = bytearray()
    while not stop.is_set():
        try:
            chunk = data.read(data.in_waiting or 1)
        except serial.SerialException as e:
            print("Serial error:", e)
            break
        if not chunk:
            continue
        buf += chunk
        for raw in extract_frames(buf):
            try:
                fr = decode_frame(raw)
            except Exception as e:  # corrupted frame -> skip
                print("decode error:", e)
                continue
            if q.full():
                try:
                    q.get_nowait()  # drop oldest, always show the latest
                except queue.Empty:
                    pass
            q.put(fr)


# ----------------------------------------------------------------------------
# Plot
# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cli", help="CLI/User UART port (115200), e.g. COM5 or /dev/ttyACM0")
    ap.add_argument("--data", required=True, help="Data port (921600), e.g. COM6 or /dev/ttyACM1")
    ap.add_argument("--cfg", help="Path to .cfg file (otherwise built-in default)")
    ap.add_argument("--no-config", action="store_true", help="Do not send config (sensor already running)")
    ap.add_argument("--range", type=float, default=6.0, help="Plot half-extent in meters")
    ap.add_argument("--log", help="CSV file to log all points")
    args = ap.parse_args()

    cli = None
    if not args.no_config:
        if not args.cli:
            ap.error("--cli is required unless --no-config is used")
        cli = serial.Serial(args.cli, 115200, timeout=0.1)
        cfg = open(args.cfg).read() if args.cfg else DEFAULT_CFG
        send_config(cli, cfg)

    data = serial.Serial(args.data, 921600, timeout=0.1)
    q, stop = queue.Queue(maxsize=5), threading.Event()
    threading.Thread(target=reader_thread, args=(data, q, stop), daemon=True).start()

    log_f = log_w = None
    if args.log:
        log_f = open(args.log, "w", newline="")
        log_w = csv.writer(log_f)
        log_w.writerow(["pc_time", "frame", "x_m", "y_m", "z_m", "vel_mps", "snr"])

    R = args.range
    fig = plt.figure(figsize=(13, 6))
    ax2d = fig.add_subplot(1, 2, 1)
    ax3d = fig.add_subplot(1, 2, 2, projection="3d")

    ax2d.set_xlim(-R, R); ax2d.set_ylim(0, R)
    ax2d.set_xlabel("X lateral (m)"); ax2d.set_ylabel("Y forward (m)")
    ax2d.set_title("Top view"); ax2d.set_aspect("equal"); ax2d.grid(True)
    ax2d.plot(0, 0, "k^", ms=10)  # sensor
    sc2d = ax2d.scatter([], [], c=[], cmap="coolwarm", vmin=-3, vmax=3, s=40)
    info = ax2d.text(0.02, 0.97, "", transform=ax2d.transAxes, va="top")

    ax3d.set_xlim(-R, R); ax3d.set_ylim(0, R); ax3d.set_zlim(-R / 2, R / 2)
    ax3d.set_xlabel("X"); ax3d.set_ylabel("Y"); ax3d.set_zlabel("Z (m)")
    ax3d.set_title("3D point cloud")
    sc3d = ax3d.scatter([], [], [], c=[], cmap="coolwarm", vmin=-3, vmax=3, s=30)
    fig.colorbar(sc2d, ax=[ax2d, ax3d], label="Radial velocity (m/s)", shrink=0.7)

    def update(_):
        fr = None
        while True:  # drain queue, keep latest
            try:
                fr = q.get_nowait()
            except queue.Empty:
                break
        if fr is None:
            return sc2d, sc3d, info
        p = fr["points"]
        if len(p):
            sc2d.set_offsets(p[:, :2])
            sc2d.set_array(p[:, 3])
            sc3d._offsets3d = (p[:, 0], p[:, 1], p[:, 2])
            sc3d.set_array(p[:, 3])
        else:
            sc2d.set_offsets(np.empty((0, 2)))
            sc3d._offsets3d = ([], [], [])
        info.set_text(f"frame {fr['frame']}  points {len(p)}")

        if log_w:
            t = time.time()
            s = fr["snr"]
            for i, (x, y, z, v) in enumerate(p):
                log_w.writerow([f"{t:.3f}", fr["frame"], x, y, z, v, "" if s is None else int(s[i])])
        return sc2d, sc3d, info

    ani = FuncAnimation(fig, update, interval=50, blit=False, cache_frame_data=False)
    try:
        plt.show()
    finally:
        stop.set()
        if cli:
            try:
                cli.write(b"sensorStop\n")
            except Exception:
                pass
            cli.close()
        data.close()
        if log_f:
            log_f.close()


if __name__ == "__main__":
    main()
