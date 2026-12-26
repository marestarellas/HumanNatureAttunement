import sys, types, time, importlib.util as iu, numpy as np
sys.modules["bpy"] = types.ModuleType("bpy")
def load(n):
    s = iu.spec_from_file_location(n, n + ".py"); m = iu.module_from_spec(s); s.loader.exec_module(m); return m
dr = load("drive"); wt = load("wind_tree")
fps = 30
U = 4.5 * np.load("meas/pl1.npy")
for mode in ("physical", "am"):
    t0 = time.time()
    st = wt.state(U, fps, 9.5, dr, 31, osc={"mode": mode} if mode == "am" else None)
    sp = np.abs(np.diff(st["bx"], axis=0)).sum(1) + np.abs(np.diff(st["by"], axis=0)).sum(1)
    r = np.corrcoef(U[1:], sp)[0, 1]
    tr = np.abs(np.diff(st["trunk"], axis=0)).sum(1)
    rt = np.corrcoef(U[1:], tr)[0, 1]
    print(mode, "branch speed r", round(r, 2), "trunk speed r", round(rt, 2),
          "bx sd", np.round(st["bx"].std(0), 3), "trunk sd", np.round(st["trunk"].std(0), 3),
          f"{time.time()-t0:.0f}s", flush=True)
print("smoothed (0.5 s) speed vs U, and coherence-like r in bands")
k = 15; ker = np.ones(k) / k
for mode in ("physical", "am"):
    st = wt.state(U, fps, 9.5, dr, 31, osc={"mode": mode} if mode == "am" else None)
    pos = np.c_[st["bx"], st["by"], 0.3 * st["trunk"]]
    sp = np.abs(np.diff(pos, axis=0)).sum(1)
    sps = np.convolve(sp, ker, "same"); Us = np.convolve(U[1:], ker, "same")
    print(mode, "r raw", round(np.corrcoef(U[1:], sp)[0, 1], 2), "r smoothed", round(np.corrcoef(Us, sps)[0, 1], 2))
