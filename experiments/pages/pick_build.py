"""Scene picker page: every scene we have, grouped by element, numbered for picking."""
import json
from pathlib import Path

HERE = Path(__file__).parent
V = HERE / "site" / "v"
ELEMENT = {"fire": "Fire", "candle": "Fire", "water": "Water", "stream": "Water", "sea": "Sea", "rain": "Rain",
           "trees": "Trees and foliage", "foliage": "Trees and foliage", "grass": "Grass", "sky": "Sky",
           "snow": "Snow"}
BLENDER = {"canopy": "Trees and foliage", "tree_below": "Trees and foliage", "sun_flecks": "Trees and foliage",
           "meadow_low": "Grass"}
ORDER = ["Water", "Sea", "Fire", "Trees and foliage", "Grass", "Sky", "Rain", "Snow"]
SRC = {"rendered": "Rendered (procedural)", "blender": "Blender 3-D", "filmed": "Filmed (Internet Archive, CC/PD)"}

items = []
for f in sorted(V.glob("*.mp4")):
    a, b = f.stem.split("__", 1)
    if a == "blender":
        src, el, name = "blender", BLENDER[b], b.replace("_", " ")
    elif a == "filmed":
        src, el, name = "filmed", ELEMENT[b.split("_")[0]], b.replace("_", " ")
    else:
        src, el, name = "rendered", ELEMENT[a], f"{a} {b.replace('_', ' ')}"
    items.append(dict(file=f"v/{f.name}", src=src, el=el, name=name, key=f.stem))
srank = {"blender": 0, "rendered": 1, "filmed": 2}
items.sort(key=lambda d: (ORDER.index(d["el"]), srank[d["src"]], d["name"]))
for i, d in enumerate(items, 1):
    d["n"] = i

sections = []
for el in ORDER:
    cards = []
    for d in [d for d in items if d["el"] == el]:
        cards.append(f'''<figure class="card" data-n="{d['n']}" data-key="{d['key']}" tabindex="0" role="button" aria-pressed="false">
<video src="{d['file']}" muted loop playsinline preload="none"></video>
<figcaption><span class="num">{d['n']}</span><span class="name">{d['name']}</span><span class="src src-{d['src']}">{d['src']}</span></figcaption>
</figure>''')
    if cards:
        sections.append(f'<section><h2>{el} <span class="count">{len(cards)}</span></h2><div class="grid">' + "\n".join(cards) + "</div></section>")

html = (HERE / "template.html").read_text(encoding="utf-8").replace("<!--SECTIONS-->", "\n".join(sections)).replace(
    "/*ITEMS*/[]", json.dumps({d["n"]: d["name"] + " (" + d["src"] + ")" for d in items})).replace("{N}", str(len(items)))
(HERE / "site" / "index.html").write_text(html, encoding="utf-8")
files = [dict(**{"as": "index.html", "path": str(HERE / "site" / "index.html")})] + [
    {"as": d["file"], "path": str(HERE / "site" / d["file"])} for d in items]
(HERE / "files.json").write_text(json.dumps(files), encoding="utf-8")
print(len(items), "scenes", {el: sum(d["el"] == el for d in items) for el in ORDER},
      {s: sum(d["src"] == s for d in items) for s in SRC})
