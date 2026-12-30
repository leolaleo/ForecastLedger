"""Put the page together from the files in site/. The weekly job and the study notebook both use this."""
import json
import re
from pathlib import Path

SLOT = '<script type="application/json" id="live-data">null</script>'
SITE = Path(__file__).resolve().parent / "site"


def build_page(live=None):
    """One HTML file with the styles, script, fonts and numbers inside it. Sentences take their numbers from the same data as the charts."""
    read = lambda name: (SITE / name).read_text(encoding="utf8")
    fonts = read("fonts.css").strip() if (SITE / "fonts.css").exists() else ""       # without them the browser picks its own
    study = read("data.json").strip()
    numbers = json.loads(study)["facts"]
    page = re.sub(r"\{\{(\w+)\}\}", lambda hit: str(numbers[hit[1]]), read("page.html"))
    safe = lambda text: text.replace("<", "\\u003c")
    for slot, text in (("/*STYLE*/", read("style.css").replace("/*FONTS*/", fonts)), ("/*DATA*/", safe(study)),
                       ("/*SCRIPT*/", read("app.js")), (SLOT, SLOT.replace("null", safe(json.dumps(live, separators=(",", ":"), allow_nan=False))))):
        if page.count(slot) != 1:
            raise ValueError(f"The page has no single place for {slot[:20]}")
        page = page.replace(slot, text)
    return page
