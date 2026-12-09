"""MCP server pro Claude Desktop: Claude navrhuje stavby přímo do složky Preklizka_stavby.

Spuštění: Preklizka.exe --mcp   (nebo python app/mcp_stavby.py)
Claude Desktop, soubor claude_desktop_config.json:
  {"mcpServers": {"preklizka": {"command": "C:\\\\cesta\\\\Preklizka.exe", "args": ["--mcp"]}}}

Protokol: JSON-RPC 2.0 po řádcích na stdin/stdout (MCP stdio). Bez dalších knihoven.
Otevřená appka (záložka Stavby) změnu souboru do 2 s sama načte.
"""
from __future__ import annotations

import json
import os
import sys
import traceback

import stavby

VERSION = "dev"
PROTO = "2025-06-18"

TOOLS = [
    {"name": "navod",
     "description": "Popis formátu projektu stavby z překližky (budovy, stěny, otvory, střechy, nápisy). Přečti si ho před první úpravou.",
     "inputSchema": {"type": "object", "properties": {}}},
    {"name": "seznam_staveb",
     "description": "Seznam uložených staveb (id, název, kdy změněno).",
     "inputSchema": {"type": "object", "properties": {}}},
    {"name": "nacti_stavbu",
     "description": "Načte projekt stavby (JSON) podle id.",
     "inputSchema": {"type": "object", "properties": {"id": {"type": "string"}}, "required": ["id"]}},
    {"name": "uloz_stavbu",
     "description": "Uloží celý projekt stavby (vytvoří nebo přepíše), spočítá díly a vrátí souhrn, varování a náhled. "
                    "Materiál (tloušťku, kerf, tloušťky stěn) si uživatel ladí v appce; když projekt přepisuješ, "
                    "zachovej jeho hodnoty v \"material\" a \"tloustka\" u stěn, pokud tě nepožádal o změnu.",
     "inputSchema": {"type": "object", "properties": {
         "id": {"type": "string", "description": "id stavby (z názvu, bez diakritiky); stejné id = přepsat"},
         "projekt": {"type": "object", "description": "celý projekt podle nástroje navod"}},
         "required": ["id", "projekt"]}},
    {"name": "nahled",
     "description": "Obrázek stavby zvenku. pohled: predni | zadni | leva | prava.",
     "inputSchema": {"type": "object", "properties": {"id": {"type": "string"}, "pohled": {"type": "string"}}, "required": ["id"]}},
]


def _summary(proj: dict) -> str:
    r = stavby.build(proj)
    tl = ", ".join(f"{r['listy_tl'].count(t)}× {t:g} mm" for t in sorted(set(r["listy_tl"])))
    lines = [f"Listů: {len(r['listy'])} ({tl}), dílů: {len(r['dily'])}, podstavec {r['podstavec'][0]}×{r['podstavec'][1]} mm."]
    for d in r["dily"]:
        lines.append(f"- {d['nazev']}: {d['sirka']}×{d['vyska']} mm, {d['tloustka']:g} mm, list {d['list']}")
    lines.append("Varování: " + ("; ".join(r["varovani"]) if r["varovani"] else "žádná"))
    return "\n".join(lines)


def call(name: str, args: dict):
    if name == "navod":
        return [{"type": "text", "text": stavby.NAVOD}]
    if name == "seznam_staveb":
        return [{"type": "text", "text": json.dumps(stavby.list_projects(), ensure_ascii=False)}]
    if name == "nacti_stavbu":
        proj, _ = stavby.load_project(args["id"])
        return [{"type": "text", "text": json.dumps(proj, ensure_ascii=False, indent=1)}]
    if name == "uloz_stavbu":
        proj = args["projekt"]
        if isinstance(proj, str):
            proj = json.loads(proj)
        txt = _summary(proj)                                 # nejdřív spočítat, rozbitý projekt neukládat
        sid, _ = stavby.save_project(args["id"], proj)
        return [{"type": "text", "text": f"Uloženo jako '{sid}' do {stavby.data_dir()}.\n{txt}"},
                {"type": "image", "data": stavby.png_b64(proj), "mimeType": "image/png"}]
    if name == "nahled":
        proj, _ = stavby.load_project(args["id"])
        return [{"type": "image", "data": stavby.png_b64(proj, args.get("pohled") or "predni"), "mimeType": "image/png"}]
    raise ValueError(f"neznámý nástroj {name}")


def handle(msg: dict):
    mid, method = msg.get("id"), msg.get("method", "")
    if mid is None:                                           # notifikace
        return None
    try:
        if method == "initialize":
            pv = (msg.get("params") or {}).get("protocolVersion") or PROTO
            res = {"protocolVersion": pv, "capabilities": {"tools": {}},
                   "serverInfo": {"name": "preklizka-stavby", "version": VERSION},
                   "instructions": "Navrhuješ stavby z překližky pro laser (domečky, garáže, věže). Začni nástrojem navod, "
                                   "pak uloz_stavbu a podívej se na vrácený náhled. Uživatel vidí výsledek v Preklizce v záložce Stavby."}
        elif method == "ping":
            res = {}
        elif method == "tools/list":
            res = {"tools": TOOLS}
        elif method == "tools/call":
            p = msg.get("params") or {}
            try:
                res = {"content": call(p.get("name", ""), p.get("arguments") or {}), "isError": False}
            except FileNotFoundError as e:
                res = {"content": [{"type": "text", "text": f"Stavba {e} neexistuje."}], "isError": True}
            except Exception as e:                            # noqa: BLE001
                res = {"content": [{"type": "text", "text": f"Chyba: {e}"}], "isError": True}
        else:
            return {"jsonrpc": "2.0", "id": mid, "error": {"code": -32601, "message": f"Metoda {method} neexistuje"}}
        return {"jsonrpc": "2.0", "id": mid, "result": res}
    except Exception as e:                                    # noqa: BLE001
        return {"jsonrpc": "2.0", "id": mid, "error": {"code": -32603, "message": str(e)}}


def _std(fd: int, mode: str, handle_id: int):
    """stdin/stdout i v exe bez konzole (Claude Desktop předá roury)."""
    stream = sys.stdin if fd == 0 else sys.stdout
    if stream is not None and hasattr(stream, "buffer"):
        return stream.buffer
    try:
        return os.fdopen(fd, mode, buffering=0)
    except OSError:
        import ctypes
        import msvcrt
        k32 = ctypes.windll.kernel32
        k32.GetStdHandle.restype = ctypes.c_void_p
        h = k32.GetStdHandle(handle_id)
        return os.fdopen(msvcrt.open_osfhandle(h, 0), mode, buffering=0)


def main(version: str = "dev") -> None:
    global VERSION
    VERSION = version
    rd, wr = _std(0, "rb", -10), _std(1, "wb", -11)
    log = None
    try:
        log = open(stavby.data_dir() / "mcp.log", "a", encoding="utf-8", buffering=1)
    except OSError:
        pass
    while True:
        line = rd.readline()
        if not line:
            break
        line = line.strip()
        if not line:
            continue
        try:
            out = handle(json.loads(line))
        except Exception:                                     # noqa: BLE001
            if log:
                log.write(traceback.format_exc())
            out = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Neplatný JSON"}}
        if out is not None:
            wr.write((json.dumps(out, ensure_ascii=False) + "\n").encode("utf-8"))
            wr.flush()


if __name__ == "__main__":
    main()
