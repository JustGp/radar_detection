"""
HLK-LD2451 viewer: live serial OR CSV replay
pip install pyserial matplotlib

Live:     python ld2451_plot.py COM5
          python ld2451_plot.py /dev/ttyUSB0 --open-filters
Replay:   python ld2451_plot.py --csv ld2451_log.csv [--speed 2] [--loop]
Sample:   python ld2451_plot.py --make-sample sample.csv
          python ld2451_plot.py --csv sample.csv --loop

CSV columns (header required): t, angle_deg, dist_m, approaching, speed_kmh, snr
(x and y are optional; they are recomputed from angle/dist if missing)
Rows sharing the same t are treated as one radar frame.
"""
import argparse, csv, math, random, threading, time
from collections import deque

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

HEADER = b"\xF4\xF3\xF2\xF1"
TAIL = b"\xF8\xF7\xF6\xF5"
TARGET_LEN = 5
CSV_FIELDS = ["t", "angle_deg", "dist_m", "approaching", "speed_kmh", "snr", "x", "y"]


def make_target(angle, dist, approaching, speed, snr):
    a = math.radians(angle)
    return dict(angle=angle, dist=dist, approaching=bool(approaching),
                speed=speed, snr=snr, x=dist * math.sin(a), y=dist * math.cos(a))


# ---------- serial frame parser (resyncs automatically on garbage) ----------
class FrameParser:
    def __init__(self):
        self.buf = bytearray()

    def feed(self, data: bytes):
        self.buf += data
        frames = []
        while True:
            i = self.buf.find(HEADER)
            if i < 0:
                self.buf = self.buf[-3:]
                break
            if i > 0:
                del self.buf[:i]
            if len(self.buf) < 6:
                break
            length = int.from_bytes(self.buf[4:6], "little")
            total = 4 + 2 + length + 4
            if length > 64:
                del self.buf[:1]
                continue
            if len(self.buf) < total:
                break
            frame = bytes(self.buf[:total])
            if frame[-4:] != TAIL:
                del self.buf[:1]
                continue
            del self.buf[:total]
            frames.append(frame[6:6 + length])
        return frames


def decode(payload: bytes):
    if len(payload) < 2:
        return []
    targets = []
    for k in range(payload[0]):
        o = 2 + k * TARGET_LEN
        if o + TARGET_LEN > len(payload):
            break
        ang_raw, dist, direc, speed, snr = payload[o:o + TARGET_LEN]
        targets.append(make_target(ang_raw - 0x80, dist, direc, speed, snr))
    return targets


# ---------- optional: open up the radar's internal filters ----------
def send_cmd(ser, cmd_word: int, value: bytes = b""):
    body = cmd_word.to_bytes(2, "little") + value
    ser.write(b"\xFD\xFC\xFB\xFA" + len(body).to_bytes(2, "little") + body + b"\x04\x03\x02\x01")
    time.sleep(0.1)
    ser.read_all()


def open_filters(ser):
    # VERIFY these command bytes against the official protocol document
    send_cmd(ser, 0x00FF, b"\x01\x00")
    send_cmd(ser, 0x0002, bytes([255, 2, 0, 0]))
    send_cmd(ser, 0x0004, bytes([1, 0, 0, 0]))
    send_cmd(ser, 0x00FE)


# ---------- data sources (both expose: lock, latest, history, running) ----------
class Source(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self.lock = threading.Lock()
        self.history = deque(maxlen=5000)   # (t, targets)
        self.latest = []
        self.running = True
        self.status = ""

    def push(self, targets):
        with self.lock:
            self.latest = targets
            self.history.append((time.time(), targets))


class SerialReader(Source):
    def __init__(self, ser, log_path):
        super().__init__()
        self.ser, self.parser = ser, FrameParser()
        self.csv_f = open(log_path, "w", newline="")
        self.csv = csv.writer(self.csv_f)
        self.csv.writerow(CSV_FIELDS)
        self.status = "LIVE"

    def run(self):
        while self.running:
            for payload in self.parser.feed(self.ser.read(256)):
                t = time.time()
                tg = decode(payload)
                self.push(tg)
                for d in tg:
                    self.csv.writerow([f"{t:.3f}", d["angle"], d["dist"], int(d["approaching"]),
                                       d["speed"], d["snr"], f"{d['x']:.2f}", f"{d['y']:.2f}"])
        self.csv_f.close()


def load_csv(path):
    """-> list of (t, [targets]) ordered by t"""
    frames = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            t = float(row["t"])
            d = make_target(int(float(row["angle_deg"])), float(row["dist_m"]),
                            int(float(row["approaching"])), float(row["speed_kmh"]),
                            int(float(row["snr"])))
            frames.setdefault(t, []).append(d)
    return sorted(frames.items())


class CsvReplayer(Source):
    def __init__(self, path, speed=1.0, loop=False):
        super().__init__()
        self.frames = load_csv(path)
        if not self.frames:
            raise SystemExit(f"{path}: no data rows found")
        self.speed, self.loop = speed, loop
        self.status = f"REPLAY {path} x{speed:g}"

    def run(self):
        while self.running:
            prev_t = self.frames[0][0]
            for t, tg in self.frames:
                gap = (t - prev_t) / self.speed
                if gap > 0.3:                       # radar silent -> show "no targets"
                    time.sleep(0.3)
                    with self.lock:
                        self.latest = []
                    gap -= 0.3
                time.sleep(max(gap, 0))
                if not self.running:
                    return
                self.push(tg)
                prev_t = t
            if not self.loop:
                self.status += "  (finished)"
                return
            self.status = self.status.replace("  (finished)", "")


# ---------- synthetic sample file ----------
def make_sample(path, duration=30, hz=10):
    """A few fake vehicles crossing the field of view (no radar needed)."""
    rng = random.Random(1)
    # (start_t, start_dist, speed_m_s, angle0, angle_drift_deg_s, approaching)
    cars = [(0, 90, 15, -10, 0.4, True), (5, 10, 20, 12, -0.3, False),
            (12, 70, 8, 3, 0.0, True), (18, 5, 25, -15, 0.8, False)]
    t0 = time.time()
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(CSV_FIELDS)
        for i in range(int(duration * hz)):
            t = i / hz
            for st, d0, v, a0, da, appr in cars:
                if t < st:
                    continue
                dist = d0 - v * (t - st) if appr else d0 + v * (t - st)
                if not 1 <= dist <= 100:
                    continue
                ang = max(-20, min(20, round(a0 + da * (t - st) + rng.uniform(-1, 1))))
                spd = round(v * 3.6 + rng.uniform(-2, 2))
                snr = rng.randint(30, 200)
                tg = make_target(ang, round(dist), appr, spd, snr)
                w.writerow([f"{t0 + t:.3f}", ang, tg["dist"], int(appr), spd, snr,
                            f"{tg['x']:.2f}", f"{tg['y']:.2f}"])
    print(f"Wrote {path}")


# ---------- plotting ----------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("port", nargs="?", help="serial port (omit when using --csv)")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--csv", help="replay this CSV instead of reading the radar")
    ap.add_argument("--speed", type=float, default=1.0, help="replay speed multiplier")
    ap.add_argument("--loop", action="store_true", help="loop the CSV replay")
    ap.add_argument("--make-sample", metavar="FILE", help="write a synthetic CSV and exit")
    ap.add_argument("--range", type=float, default=100, help="plot range in m")
    ap.add_argument("--trail", type=float, default=5, help="seconds of trail")
    ap.add_argument("--log", default="ld2451_log.csv", help="CSV written in live mode")
    ap.add_argument("--open-filters", action="store_true")
    args = ap.parse_args()

    if args.make_sample:
        make_sample(args.make_sample)
        return

    ser = None
    if args.csv:
        src = CsvReplayer(args.csv, args.speed, args.loop)
    elif args.port:
        import serial  # only needed for live mode
        ser = serial.Serial(args.port, args.baud, timeout=0.1)
        if args.open_filters:
            open_filters(ser)
        src = SerialReader(ser, args.log)
    else:
        ap.error("give a serial port or --csv FILE")
    src.start()

    fig, ax = plt.subplots(figsize=(7, 8))
    R = args.range
    ax.set_xlim(-R * 0.6, R * 0.6)
    ax.set_ylim(0, R)
    ax.set_xlabel("x (m)  [lateral]")
    ax.set_ylabel("y (m)  [forward]")
    ax.set_aspect("equal")
    ax.grid(alpha=0.3)
    for a in (-20, 20):
        ax.plot([0, R * math.sin(math.radians(a))], [0, R * math.cos(math.radians(a))], "k--", lw=0.6)
    ax.plot(0, 0, "k^", ms=10)

    nan = [[float("nan"), float("nan")]]
    trail = ax.scatter([], [], s=8, c="gray", alpha=0.4)
    appr = ax.scatter([], [], s=80, c="red", label="approaching")
    away = ax.scatter([], [], s=80, c="blue", label="moving away")
    ax.legend(loc="upper right")
    txt = ax.text(0.02, 0.98, "", transform=ax.transAxes, va="top", family="monospace", fontsize=8)

    def update(_):
        now = time.time()
        with src.lock:
            tg = list(src.latest)
            tr = [(d["x"], d["y"]) for t, ts in src.history if now - t < args.trail for d in ts]
        trail.set_offsets(tr if tr else nan)
        for sc, flag in ((appr, True), (away, False)):
            pts = [(d["x"], d["y"]) for d in tg if d["approaching"] == flag]
            sc.set_offsets(pts if pts else nan)
        lines = [f"{d['dist']:3.0f}m {d['angle']:+3d}° {d['speed']:3.0f}km/h snr={d['snr']}" for d in tg]
        txt.set_text(f"[{src.status}]\n" + ("\n".join(lines) or "no targets"))
        return trail, appr, away, txt

    ani = FuncAnimation(fig, update, interval=100, blit=False, cache_frame_data=False)
    try:
        plt.show()
    finally:
        src.running = False
        if ser:
            ser.close()


if __name__ == "__main__":
    main()
