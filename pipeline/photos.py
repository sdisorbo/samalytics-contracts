"""Find a freely licensed Wikimedia Commons photo for each current player.

Run: python photos.py   (after outlook.py; then run outlook.py again)

Players are matched through Wikidata's MLB.com player ID, so two people with the
same name cannot be mixed up. Only links and credits are saved, not the images.
"""
import csv
import html
import json
import re
import time
import urllib.parse
import urllib.request

import project as pj

AGENT = {"User-Agent": "procurement-hub-demo/0.1"}
OUT = pj.ROOT / "data/raw/photos.csv"


def ask(url, params):
    body = urllib.parse.urlencode(params).encode()
    for wait in (5, 20, 60, None):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, body, AGENT), timeout=90) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code != 429 or wait is None:
                raise
            time.sleep(max(wait, int(e.headers.get("Retry-After") or 0)))


def plain(text):
    return " ".join(html.unescape(re.sub(r"<[^>]+>", " ", text or "")).split())


def main():
    page = (pj.ROOT / "data/outlook.html").read_text()
    data = json.loads(re.search(r"^const D=(.*?),\$=id=>", page, re.M).group(1).replace("<\\/", "</"))
    players = {str(p["mlbam"]): p["name"] for p in data["players"] if p["mlbam"]}

    files = {}
    ids = list(players)
    for i in range(0, len(ids), 200):
        values = " ".join(f'"{x}"' for x in ids[i:i + 200])
        query = f"SELECT ?id ?img WHERE {{ VALUES ?id {{ {values} }} ?p wdt:P3541 ?id; wdt:P18 ?img. }}"
        got = ask("https://query.wikidata.org/sparql", {"query": query, "format": "json"})
        for row in got["results"]["bindings"]:
            name = urllib.parse.unquote(row["img"]["value"].rsplit("/", 1)[1])
            files.setdefault(row["id"]["value"], "File:" + name.replace("_", " "))
        time.sleep(1)

    info = {}
    titles = sorted(set(files.values()))
    for i in range(0, len(titles), 40):
        got = ask("https://commons.wikimedia.org/w/api.php", {
            "action": "query", "format": "json", "formatversion": 2, "prop": "imageinfo",
            "iiprop": "url|extmetadata", "iiurlwidth": 250,
            "iiextmetadatafilter": "Artist|LicenseShortName", "titles": "|".join(titles[i:i + 40])})
        for p in got["query"]["pages"]:
            if "imageinfo" in p:
                info[p["title"]] = p["imageinfo"][0]
        time.sleep(1)

    kept = 0
    with OUT.open("w", newline="") as out:
        w = csv.writer(out)
        w.writerow(["mlbam", "name", "url", "artist", "license", "page"])
        for pid, title in files.items():
            i = info.get(title)
            if not i:
                continue
            meta = i.get("extmetadata", {})
            licence = plain(meta.get("LicenseShortName", {}).get("value"))
            if not re.match(r"(CC|Public domain|No restrictions)", licence, re.I):
                continue
            w.writerow([pid, players[pid], i["thumburl"],
                        plain(meta.get("Artist", {}).get("value"))[:80] or "unknown author",
                        licence, i["descriptionurl"]])
            kept += 1
    print(f"{kept} of {len(players)} players have a photo -> {OUT}")


if __name__ == "__main__":
    main()
