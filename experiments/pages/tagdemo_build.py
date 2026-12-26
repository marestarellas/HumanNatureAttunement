import json
from pathlib import Path

HERE = Path(__file__).parent
M = json.loads((HERE / "out" / "measures.json").read_text()) if (HERE / "out" / "measures.json").exists() else {}
for f in HERE.glob("log_p*.txt"):
    for line in f.read_text().splitlines():
        parts = line.split(" ", 2)
        if len(parts) == 3 and parts[2].startswith("{"):
            M[f"{parts[0]}__{parts[1]}"] = json.loads(parts[2].replace("'", '"'))
DISK = 0.155   # mean per-pixel 10 Hz luminance amplitude of the full-depth disk of the first session
SCENES = [(5, "granite_ripples", "Water, granite ripples", ["light", "glints", "shimmer"]),
          (9, "slate_film", "Water, slate film", ["light", "glints", "flutter"]),
          (16, "light_swell", "Sea, light swell", ["glints", "shimmer", "pulse"]),
          (33, "woodfire", "Fire, woodfire", ["light", "flutter", "pulse"]),
          (41, "tree_below", "Tree from below (Blender)", ["light", "flutter", "shimmer"]),
          (49, "leaf_closeup", "Leaf close-up", ["light", "flutter", "shimmer"])]
WHAT = {"light": ("Natural light", "The brightest parts of the scene (caustics, flames, sky gaps, sun flecks) brighten and dim by up to 35%. Dark parts stay as they are."),
        "glints": ("Glints", "Only small bright specks, such as sun glitter and sparkle, twinkle together."),
        "shimmer": ("Shimmer", "Fine detail sharpens and softens. The mean brightness stays constant."),
        "flutter": ("Flutter", "Textured parts (leaves, flame tongues, ripples) tremble by about 1.5 pixels, all in phase, each in its own direction."),
        "pulse": ("Faint pulse", "The whole frame brightens and dims by 8%, for comparison.")}
NAME = {"light": "light", "glints": "glints", "shimmer": "shimmer", "flutter": "flutter", "pulse": "faint pulse"}
rows = []
for n, key, title, methods in SCENES:
    cells = [f'<figure><video src="v/{key}__original.mp4" muted loop playsinline preload="auto"></video><figcaption><b>Original</b></figcaption></figure>']
    for i, m in enumerate(methods):
        v = M.get(f"{key}__{m}", {})
        rel = v.get("pixel_amp_mean", 0) / DISK * 100
        cells.append(f'<figure><video src="v/{key}__{m}.mp4" muted loop playsinline preload="auto"></video>'
                     f'<figcaption><b>{n}{"abc"[i]}</b> {WHAT[m][0]}<span class="strength" title="mean 10 Hz luminance change per pixel, relative to the full-depth disk">{rel:.0f}% of the disk</span></figcaption></figure>')
    rows.append(f'<section><h2><span class="num">{n}</span> {title}</h2><div class="row">' + "".join(cells) + "</div></section>")
legend = "".join(f"<dt>{v[0]}</dt><dd>{v[1]}</dd>" for v in WHAT.values())
html = (HERE / "page_template.html").read_text(encoding="utf-8").replace("<!--ROWS-->", "\n".join(rows)).replace("<!--LEGEND-->", legend)
(HERE / "site" / "index.html").write_text(html, encoding="utf-8")
files = [{"as": "index.html", "path": str(HERE / "site" / "index.html")}] + [
    {"as": f"v/{p.name}", "path": str(p)} for p in sorted((HERE / "site" / "v").glob("*.mp4"))]
(HERE / "files.json").write_text(json.dumps(files))
print(len(files), "files")
