import tkinter as tk
import tkinter.font as tkfont
from tkinter import filedialog
import numpy as np
import sounddevice as sd
import soundfile as sf
import threading
import queue
import os, time, math

# ── palette ───────────────────────────────────────────────────────────────────
BG      = "#0A0A0A"
D_OFF   = "#141414"      # dormant dot
D_LOW   = "#CCCCCC"      # low energy (bass)
D_MID   = "#FFFFFF"      # mid energy
D_HIGH  = "#FF2D55"      # high energy / accent — nothing red
FG      = "#FFFFFF"
FG_DIM  = "#3E3E3E"
ACCENT  = "#FF2D55"
BAR_BG  = "#1C1C1C"

# ── grid config ───────────────────────────────────────────────────────────────
WIN_W, WIN_H = 500, 672
VIZ_W, VIZ_H = 464, 296
COLS, ROWS   = 22, 14
DOT_R_BASE   = 3
CHUNK        = 1024
FFT_N        = 2048
FPS          = 30


# ── helpers ───────────────────────────────────────────────────────────────────
def to_mono(chunk: np.ndarray) -> np.ndarray:
    return chunk.mean(axis=1) if chunk.ndim > 1 else chunk

def compute_bands(signal: np.ndarray, n: int) -> np.ndarray:
    spec = np.abs(np.fft.rfft(signal, n=FFT_N))[: FFT_N // 4]
    spec = np.log1p(spec * 8)
    if spec.max() > 1e-6:
        spec /= spec.max()
    return np.array([g.mean() for g in np.array_split(spec, n)])

def fmt(secs: float) -> str:
    m, s = divmod(int(max(secs, 0)), 60)
    return f"{m}:{s:02d}"

def pick_font(families) -> str:
    for f in ("JetBrains Mono","Fira Code","Cascadia Code",
              "Consolas","Courier New","Courier"):
        if f in families:
            return f
    return "Courier"


# ── main ──────────────────────────────────────────────────────────────────────
class NothingPlayer:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("● player")
        self.root.geometry(f"{WIN_W}x{WIN_H}")
        self.root.configure(bg=BG)
        self.root.resizable(False, False)

        # audio state
        self.data    : np.ndarray | None = None
        self.sr      = 44100
        self.pos     = 0     
        self.total   = 0       
        self.playing = False
        self.paused  = False
        self.volume  = 0.80

        # viz state
        self._q      = queue.Queue(maxsize=6)
        self._raw    = np.zeros(COLS)
        self._smooth = np.zeros(COLS)

        self.FONT = pick_font(tkfont.families())
        self._build_ui()
        self._bind_keys()
        self._tick()

    # ─────────────────────────────────────────────── BUILD UI ─────────────────
    def _build_ui(self):
        # top accent dot
        tk.Label(self.root, text="●  player",
                 font=(self.FONT, 9), fg=ACCENT, bg=BG
                 ).pack(anchor="w", padx=22, pady=(16, 0))

    
        self.viz = tk.Canvas(self.root, width=VIZ_W, height=VIZ_H,
                             bg=BG, highlightthickness=0, bd=0)
        self.viz.pack(padx=18, pady=(10, 0))

        gx = VIZ_W // (COLS + 1)
        gy = VIZ_H // (ROWS + 1)
        self._dots: list[list[tuple]] = []
        for r in range(ROWS):
            row = []
            for c in range(COLS):
                cx = gx * (c + 1)
                cy = gy * (r + 1)
                d = self.viz.create_oval(
                    cx - DOT_R_BASE, cy - DOT_R_BASE,
                    cx + DOT_R_BASE, cy + DOT_R_BASE,
                    fill=D_OFF, outline=""
                )
                row.append((d, cx, cy))
            self._dots.append(row)

        info = tk.Frame(self.root, bg=BG)
        info.pack(fill=tk.X, padx=22, pady=(14, 0))
        self._lbl_name = tk.Label(info, text="no track loaded",
                                   font=(self.FONT, 13, "bold"),
                                   fg=FG, bg=BG, anchor="w")
        self._lbl_name.pack(fill=tk.X)
        self._lbl_meta = tk.Label(info, text="press  ⊕  to open a file",
                                   font=(self.FONT, 9),
                                   fg=FG_DIM, bg=BG, anchor="w")
        self._lbl_meta.pack(fill=tk.X)

        # progress bar
        pf = tk.Frame(self.root, bg=BG)
        pf.pack(fill=tk.X, padx=22, pady=(16, 0))
        self._prog = tk.Canvas(pf, height=22, bg=BG, highlightthickness=0)
        self._prog.pack(fill=tk.X)
        self._prog.bind("<Button-1>", self._seek)
        self._prog.bind("<B1-Motion>", self._seek)

        tf = tk.Frame(self.root, bg=BG)
        tf.pack(fill=tk.X, padx=22)
        self._lbl_cur = tk.Label(tf, text="0:00", font=(self.FONT, 8),
                                  fg=FG_DIM, bg=BG, anchor="w")
        self._lbl_cur.pack(side=tk.LEFT)
        self._lbl_tot = tk.Label(tf, text="0:00", font=(self.FONT, 8),
                                  fg=FG_DIM, bg=BG, anchor="e")
        self._lbl_tot.pack(side=tk.RIGHT)

        # controls
        cf = tk.Frame(self.root, bg=BG)
        cf.pack(pady=(16, 0))

        def btn(text, cmd, size=14, color=FG_DIM):
            return tk.Button(cf, text=text, command=cmd,
                             font=(self.FONT, size), fg=color, bg=BG,
                             activeforeground=ACCENT, activebackground=BG,
                             relief=tk.FLAT, bd=0, cursor="hand2",
                             highlightthickness=0, padx=2)

        btn("⊕", self._open, 13).pack(side=tk.LEFT, padx=10)
        btn("⟨⟨", self._restart, 11).pack(side=tk.LEFT, padx=6)
        self._btn_play = btn("▶", self._toggle, 26, ACCENT)
        self._btn_play.pack(side=tk.LEFT, padx=14)
        btn("⟩⟩", lambda: None, 11).pack(side=tk.LEFT, padx=6)
        btn("■", self._stop, 13).pack(side=tk.LEFT, padx=10)

        # volume
        vf = tk.Frame(self.root, bg=BG)
        vf.pack(fill=tk.X, padx=22, pady=(14, 22))
        tk.Label(vf, text="vol", font=(self.FONT, 8),
                 fg=FG_DIM, bg=BG).pack(side=tk.LEFT, padx=(0, 12))
        self._vol_cv = tk.Canvas(vf, height=20, bg=BG, highlightthickness=0)
        self._vol_cv.pack(side=tk.LEFT, fill=tk.X, expand=True)
        self._vol_cv.bind("<Button-1>", self._setvol)
        self._vol_cv.bind("<B1-Motion>", self._setvol)
        self.root.after(80, self._draw_vol)   # after layout

    def _bind_keys(self):
        self.root.bind("<space>",  lambda _: self._toggle())
        self.root.bind("<Escape>", lambda _: self._stop())
        self.root.bind("o",        lambda _: self._open())
        self.root.bind("r",        lambda _: self._restart())
        self.root.bind("<Left>",   lambda _: self._nudge(-5))
        self.root.bind("<Right>",  lambda _: self._nudge(+5))
        self.root.bind("<Up>",     lambda _: self._bump_vol(+0.05))
        self.root.bind("<Down>",   lambda _: self._bump_vol(-0.05))

    # ─────────────────────────────────────────────── DRAW ─────────────────────
    def _draw_scrubber(self, canvas: tk.Canvas, fill: float):
        canvas.update_idletasks()
        w = canvas.winfo_width()
        if w < 4:
            return
        h = canvas.winfo_height()
        y = h // 2
        canvas.delete("all")
        canvas.create_line(0, y, w, y, fill=BAR_BG, width=3, capstyle="round")
        x = max(5, int(w * fill))
        canvas.create_line(0, y, x, y, fill=ACCENT, width=3, capstyle="round")
        canvas.create_oval(x-5, y-5, x+5, y+5, fill=ACCENT, outline="")

    def _draw_vol(self):
        self._draw_scrubber(self._vol_cv, self.volume)

    def _draw_prog(self):
        p = self.pos / self.total if self.total > 0 else 0
        self._draw_scrubber(self._prog, p)

    def _update_dots(self):
        t   = time.time()
        mc  = COLS / 2        # center column
        mr  = ROWS / 2        # center row

        for r in range(ROWS):
            for c in range(COLS):
                dot, cx, cy = self._dots[r][c]
                amp = float(self._smooth[c]) if c < len(self._smooth) else 0.0

                if not self.playing or self.paused:
                    # ── idle: radial breathing pulse ──────────────────────
                    dist  = math.hypot(c - mc, r - mr)
                    phase = math.sin(t * 1.4 - dist * 0.55)
                    v     = (phase + 1) / 2          # 0..1
                    gray  = int(0x14 + v * 0x1A)
                    color = f"#{gray:02x}{gray:02x}{gray:02x}"
                    rad   = DOT_R_BASE
                else:
                    # ── reactive: bottom-up frequency bars ───────────────
                    # row 0 = top (treble), row ROWS-1 = bottom (bass)
                    row_frac = 1.0 - r / (ROWS - 1)   # 0.0 (top) … 1.0 (bottom)
                    if amp > row_frac:
                        energy = min((amp - row_frac) / max(1.0 - row_frac, 0.01), 1.0)
                        # color zone by vertical position
                        if r < ROWS // 4:             # top → high freq → red
                            color = D_HIGH
                            rad   = DOT_R_BASE + int(energy * 2.5)
                        elif r < ROWS * 3 // 5:       # mid → white
                            v     = int(0xAA + energy * 0x55)
                            color = f"#{v:02x}{v:02x}{v:02x}"
                            rad   = DOT_R_BASE + int(energy * 1.5)
                        else:                          # bottom → bass → warm dim
                            v     = int(0x55 + energy * 0x88)
                            color = f"#{v:02x}{v:02x}{v:02x}"
                            rad   = DOT_R_BASE + int(energy * 2.0)
                    else:
                        color = D_OFF
                        rad   = DOT_R_BASE

                self.viz.coords(dot, cx-rad, cy-rad, cx+rad, cy+rad)
                self.viz.itemconfig(dot, fill=color)

    # ─────────────────────────────────────────────── AUDIO ────────────────────
    def _open(self):
        path = filedialog.askopenfilename(
            title="open audio",
            filetypes=[("Audio", "*.wav *.flac *.ogg *.aiff *.aif *.opus"),
                       ("All", "*.*")]
        )
        if not path:
            return
        self._stop()
        try:
            data, sr = sf.read(path, dtype="float32", always_2d=True)
            self.data  = data
            self.sr    = sr
            self.total = len(data)
            self.pos   = 0
            name = os.path.splitext(os.path.basename(path))[0]
            ch   = "stereo" if data.shape[1] > 1 else "mono"
            self._lbl_name.config(text=name[:34])
            self._lbl_meta.config(text=f"{sr} hz  ·  {ch}")
            self._lbl_tot.config(text=fmt(self.total / sr))
            self._lbl_cur.config(text="0:00")
        except Exception as ex:
            self._lbl_name.config(text="error")
            self._lbl_meta.config(text=str(ex)[:52])

    def _toggle(self):
        if self.data is None:
            self._open(); return
        if self.playing:
            self.paused = not self.paused
            self._btn_play.config(text="▶" if self.paused else "⏸")
        else:
            self._play()

    def _play(self):
        self.playing = True
        self.paused  = False
        self._btn_play.config(text="⏸")
        threading.Thread(target=self._audio_loop, daemon=True).start()

    def _audio_loop(self):
        data  = self.data
        sr    = self.sr
        nch   = data.shape[1]

        def cb(outdata, frames, _t, _status):
            if self.paused:
                outdata[:] = 0; return
            s, e = self.pos, self.pos + frames
            if e >= self.total:
                chunk = data[s:]
                pad   = np.zeros((frames - len(chunk), nch), dtype=np.float32)
                outdata[:] = np.vstack([chunk, pad]) * self.volume
                self.pos = self.total; self.playing = False
                raise sd.CallbackStop()
            chunk = data[s:e]
            outdata[:] = chunk * self.volume
            self.pos = e
            try:
                self._q.put_nowait(compute_bands(to_mono(chunk), COLS))
            except queue.Full:
                pass

        try:
            with sd.OutputStream(samplerate=sr, channels=nch,
                                  callback=cb, blocksize=CHUNK, dtype="float32"):
                while self.playing:
                    time.sleep(0.01)
        except Exception as ex:
            print(f"[audio] {ex}")
        finally:
            self.playing = False; self.paused = False
            self.root.after(0, lambda: self._btn_play.config(text="▶"))

    def _stop(self):
        self.playing = False; self.paused = False
        self.pos     = 0
        self._raw    = np.zeros(COLS)
        self._btn_play.config(text="▶")

    def _restart(self):
        was = self.playing
        self._stop()
        if was and self.data is not None:
            self.root.after(60, self._play)

    def _seek(self, ev):
        if not self.total: return
        w = self._prog.winfo_width()
        self.pos = int(np.clip(ev.x / w, 0, 1) * self.total)

    def _nudge(self, secs: float):
        if not self.total: return
        self.pos = int(np.clip(self.pos + secs * self.sr, 0, self.total - 1))

    def _setvol(self, ev):
        w = self._vol_cv.winfo_width()
        self.volume = float(np.clip(ev.x / w, 0, 1))
        self._draw_vol()

    def _bump_vol(self, delta: float):
        self.volume = float(np.clip(self.volume + delta, 0, 1))
        self._draw_vol()

    # ─────────────────────────────────────────────── MAIN LOOP ────────────────
    def _tick(self):
        # drain FFT queue
        latest = None
        while not self._q.empty():
            try: latest = self._q.get_nowait()
            except queue.Empty: break
        if latest is not None:
            self._raw = latest

        # smooth — fast attack, slower release
        α = 0.45 if (self.playing and not self.paused) else 0.07
        self._smooth = self._smooth * (1 - α) + self._raw * α
        if not self.playing:
            self._smooth *= 0.88

        self._update_dots()
        self._draw_prog()

        if self.playing and not self.paused and self.sr:
            self._lbl_cur.config(text=fmt(self.pos / self.sr))

        self.root.after(1000 // FPS, self._tick)


# ── entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    root = tk.Tk()
    NothingPlayer(root)
    root.mainloop()