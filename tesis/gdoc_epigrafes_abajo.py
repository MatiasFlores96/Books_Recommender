"""Mueve el epigrafe de cada tabla del Google Doc de arriba a abajo (2026-10-13).

Uso:  python tesis/gdoc_epigrafes_abajo.py LECTURA.json SALIDA.json
"""
import json
import sys

LECTURA, SALIDA = sys.argv[1], sys.argv[2]
d = json.load(open(LECTURA, encoding="utf-8"))["content"]
body = d["tabs"][0]["documentTab"]["body"]["content"]


def texto(e):
    return "".join(r.get("textRun", {}).get("content", "") for r in e["paragraph"].get("elements", []))


pares = []
for k, e in enumerate(body):
    if "table" in e:
        cap = body[k - 1]
        t = texto(cap)
        assert t.startswith("Tabla "), t[:40]
        sig = body[k + 1]
        assert "paragraph" in sig and sig["startIndex"] == e["endIndex"]
        pares.append((cap, e, t.rstrip("\n")))

req = []
for cap, tab, t in reversed(pares):
    assert all(ord(ch) < 0x10000 for ch in t)  # largo en UTF-16 = len()
    L = len(t)
    pos = tab["endIndex"]
    req += [
        {"insertText": {"location": {"index": pos}, "text": t + "\n"}},
        {"updateParagraphStyle": {"range": {"startIndex": pos, "endIndex": pos + L + 1}, "paragraphStyle": {
            "namedStyleType": "NORMAL_TEXT", "alignment": "CENTER",
            "indentFirstLine": {"magnitude": 0, "unit": "PT"}, "indentStart": {"magnitude": 0, "unit": "PT"},
            "spaceAbove": {"magnitude": 4, "unit": "PT"}, "spaceBelow": {"magnitude": 10, "unit": "PT"},
            "lineSpacing": 100, "keepWithNext": False, "keepLinesTogether": True},
            "fields": "namedStyleType,alignment,indentFirstLine,indentStart,spaceAbove,spaceBelow,lineSpacing,keepWithNext,keepLinesTogether"}},
        {"updateTextStyle": {"range": {"startIndex": pos, "endIndex": pos + L}, "textStyle": {
            "italic": True, "bold": False, "fontSize": {"magnitude": 10.5, "unit": "PT"}},
            "fields": "italic,bold,fontSize"}},
        # el parrafo de arriba no se puede borrar (Google deja uno antes de cada
        # tabla): se vacia y se reduce a una linea minima
        {"deleteContentRange": {"range": {"startIndex": cap["startIndex"], "endIndex": cap["endIndex"] - 1}}},
        {"updateParagraphStyle": {"range": {"startIndex": cap["startIndex"], "endIndex": cap["startIndex"] + 1}, "paragraphStyle": {
            "spaceAbove": {"magnitude": 0, "unit": "PT"}, "spaceBelow": {"magnitude": 0, "unit": "PT"},
            "lineSpacing": 100, "keepWithNext": True},
            "fields": "spaceAbove,spaceBelow,lineSpacing,keepWithNext"}},
        {"updateTextStyle": {"range": {"startIndex": cap["startIndex"], "endIndex": cap["startIndex"] + 1}, "textStyle": {
            "fontSize": {"magnitude": 4, "unit": "PT"}}, "fields": "fontSize"}},
    ]
out = {"requests": req, "writeControl": {"requiredRevisionId": d["revisionId"]}}
json.dump(out, open(SALIDA, "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"))
print("tablas:", len(pares), "| requests:", len(req), "| bytes:", len(json.dumps(out, ensure_ascii=False, separators=(",", ":"))))
print("revision:", d["revisionId"])
