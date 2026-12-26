"""Fullscreen flip timing, with or without per-monitor DPI awareness (argv[1] = 'dpi' or 'plain')."""
import sys, ctypes
if sys.argv[1] == "dpi":
    ctypes.windll.shcore.SetProcessDpiAwareness(2)
import numpy as np
SIZE = (960, 540) if len(sys.argv) > 2 else (800, 600)
from psychopy import visual
win = visual.Window(size=SIZE, fullscr=True, monitor="testMonitor", colorSpace="rgb", units="pix", color=[0, 0, 0], allowGUI=False, waitBlanking=True)
rect = visual.Rect(win, width=400, height=400)
for _ in range(120):
    win.flip()
t = []
for k in range(1200):
    rect.fillColor = [1, 1, 1] if (k // 6) % 2 else [-1, -1, -1]
    rect.draw()
    t.append(win.flip())
win.close()
t = np.asarray(t); dt = np.diff(t) * 1000
grid = np.round((t - t[0]) * 120)
print(sys.argv[1], "window", win.size, "median ms", round(np.median(dt), 3), "sd %", round(100 * dt.std() / np.median(dt), 1),
      "long>12.5", int((dt > 12.5).sum()), "slots skipped", int(grid[-1] - (len(t) - 1)))
