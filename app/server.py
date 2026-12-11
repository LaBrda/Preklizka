"""Webový server appky BLT – Burdor Laser Tool (dříve Vrstvy Studio / Překližkové vrstvy) (Docker na serveru nebo Preklizka.exe ve Windows)."""
from __future__ import annotations

import base64
import os
import sys
import threading
from pathlib import Path

import concurrent.futures as cf
import multiprocessing as mp

import httpx
import numpy as np
from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import BaseModel

import vrstvy

BASE = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent.parent))   # v exe rozbalená data
_vf = BASE / "VERSION"
VERSION = os.environ.get("APP_VERSION") or (_vf.read_text().strip() if _vf.exists() else "dev")
if VERSION == "dev" and _vf.exists():
    VERSION = _vf.read_text().strip()
WATCHTOWER_URL = os.environ.get("WATCHTOWER_URL", "")          # např. http://watchtower:8080
WATCHTOWER_TOKEN = os.environ.get("WATCHTOWER_TOKEN", "")
UPDATE_PASSWORD = os.environ.get("UPDATE_PASSWORD", "")
WEB = BASE / "web"
DESKTOP = os.environ.get("PREKLIZKA_DESKTOP") == "1"            # běží jako Preklizka.exe (samoaktualizace z GitHubu)

app = FastAPI(title="BLT – Burdor Laser Tool", docs_url=None, redoc_url=None)
_lock = threading.Semaphore(int(os.environ.get("MAX_PARALLEL", "1")))   # nezahltit server


# Každý výpočet v novém procesu: po skončení se paměť vrátí systému (jinak by appka rostla).
_pool = None


def _get_pool():
    global _pool
    if _pool is None:
        _pool = cf.ProcessPoolExecutor(max_workers=1, mp_context=mp.get_context("spawn"), max_tasks_per_child=1)
    return _pool


# AI: v exe jeden trvalý proces (modely zůstanou načtené), na serveru nový proces pro každý úkol (paměť).
_ai_pool = None
_ai_lock = threading.Lock()


def _get_ai_pool():
    global _ai_pool
    if _ai_pool is None:
        _ai_pool = cf.ProcessPoolExecutor(max_workers=1, mp_context=mp.get_context("spawn"),
                                          max_tasks_per_child=None if DESKTOP else 1)
    return _ai_pool


def kill_workers():
    """Ukončit výpočetní procesy (při zavření okna nebo aktualizaci)."""
    for pool in (_pool, _ai_pool):
        if pool is None:
            continue
        for pr in list(getattr(pool, "_processes", {}).values()):
            try:
                pr.terminate()
            except Exception:
                pass


def _run_ai(op, png, params, models):
    os.environ["PREKLIZKA_MODELS"] = models
    import ai as a
    return a.run(op, png, params)


def _run_build(lab, cent, roles, opt, line, hole):
    import vrstvy as v
    return v.build(lab, cent, roles, opt, line, hole)


_latest: dict[str, int] = {}          # klient -> nejnovější číslo požadavku
_latest_lock = threading.Lock()


class BuildIn(BaseModel):
    client: str = ""
    seq: int = 0
    W: int
    H: int
    cent: list
    roles: list
    opt: dict
    lab: str
    line: str
    hole: str


class AiIn(BaseModel):
    op: str
    params: dict = {}
    img: str = ""


_ai_dev = None


def ai_dev():
    global _ai_dev
    if _ai_dev is None:
        import ai
        _ai_dev = ai.device_info()
    return _ai_dev


@app.post("/api/ai/prepare")
def ai_prepare(inp: AiIn):
    import ai
    try:
        return ai.prepare(ai.needed(inp.op, inp.params, ai_dev()["gpu"]))
    except ValueError as e:
        raise HTTPException(400, str(e))


@app.post("/api/ai/run")
def ai_run(inp: AiIn):
    global _ai_pool
    import ai
    if not ai_dev()["available"]:
        raise HTTPException(501, "AI tu není k dispozici.")
    st = ai.prepare(ai.needed(inp.op, inp.params, ai_dev()["gpu"]))
    if not st["ready"]:
        raise HTTPException(409, "Model se ještě stahuje.")
    try:
        png = base64.b64decode(inp.img.split(",")[-1])
    except Exception:
        raise HTTPException(400, "Poškozený obrázek.")
    with _ai_lock:
        try:
            out = _get_ai_pool().submit(_run_ai, inp.op, png, inp.params, str(ai.models_dir())).result(timeout=600)
        except ValueError as e:
            raise HTTPException(422, str(e))
        except cf.process.BrokenProcessPool:
            _ai_pool = None
            raise HTTPException(503, "AI výpočet spadl (nejspíš došla paměť). Zkus menší obrázek.")
        except Exception as e:
            raise HTTPException(500, f"AI výpočet selhal: {e}")
    return {"img": base64.b64encode(out).decode()}


class Addon3dIn(BaseModel):
    img: str
    resolution: int = 256


@app.get("/api/addon3d")
def addon3d_status():
    import addon3d
    if not DESKTOP and not os.environ.get("PREKLIZKA_3D_TEST"):
        return {"available": False}
    return dict(addon3d.status(), sg=addon3d.sg_status())


@app.post("/api/addon3d/install")
def addon3d_install(engine: str = ""):
    import addon3d
    if not DESKTOP and not os.environ.get("PREKLIZKA_3D_TEST"):
        raise HTTPException(404, "Jen v Preklizka.exe.")
    return addon3d.start_install_sg() if engine == "sg" else addon3d.start_install()


_addon_lock = threading.Lock()


@app.post("/api/addon3d/run")
def addon3d_run(inp: Addon3dIn):
    import addon3d
    if not DESKTOP and not os.environ.get("PREKLIZKA_3D_TEST"):
        raise HTTPException(404, "Jen v Preklizka.exe.")
    with _addon_lock:
        try:
            png = base64.b64decode(inp.img.split(",")[-1])
            if addon3d.sg_installed():                   # přesnější TripoSG, když je nainstalovaný
                steps, depth = {192: (30, 8), 256: (50, 9), 320: (50, 10)}.get(inp.resolution, (50, 9))   # Hrubý / Střední / Jemný
                return {"glb": base64.b64encode(addon3d.run_sg(png, steps, depth)).decode(), "engine": "TripoSG"}
            return {"glb": base64.b64encode(addon3d.run(png, max(96, min(384, inp.resolution)))).decode()}
        except Exception as e:
            raise HTTPException(500, str(e))


@app.get("/api/kresba")
def kresba_status():
    import addon3d
    if not DESKTOP and not os.environ.get("PREKLIZKA_3D_TEST"):
        return {"available": False}
    return dict(addon3d.kresba_status(), loras=addon3d.loras(), train=addon3d.train_status(), models=addon3d.own_models())


class TextIn(BaseModel):
    text: str


@app.post("/api/kresba/translate")
def kresba_translate(inp: TextIn):
    """Zadání česky -> anglicky."""
    import addon3d
    if not DESKTOP and not os.environ.get("PREKLIZKA_3D_TEST"):
        raise HTTPException(404, "Jen v Preklizka.exe.")
    try:
        return {"en": addon3d.translate(inp.text)}
    except Exception as e:
        raise HTTPException(400, str(e))


class ModelIn(BaseModel):
    path: str


@app.post("/api/kresba/model")
def kresba_model(inp: ModelIn):
    """Přidat vlastní model (.safetensors) do složky vedle exe."""
    import addon3d
    if not DESKTOP and not os.environ.get("PREKLIZKA_3D_TEST"):
        raise HTTPException(404, "Jen v Preklizka.exe.")
    try:
        return {"name": addon3d.add_model(inp.path), "models": addon3d.own_models()}
    except Exception as e:
        raise HTTPException(400, str(e))


class TrainIn(BaseModel):
    name: str
    images: list[str]
    steps: int = 1000


@app.post("/api/kresba/train")
def kresba_train(inp: TrainIn):
    """Naučit postavu (LoRA) z obrázků; běží na pozadí, průběh v /api/kresba."""
    import addon3d
    if not DESKTOP and not os.environ.get("PREKLIZKA_3D_TEST"):
        raise HTTPException(404, "Jen v Preklizka.exe.")
    try:
        return addon3d.start_train(inp.name, [base64.b64decode(x.split(",")[-1]) for x in inp.images], max(50, min(3000, inp.steps)))
    except Exception as e:
        raise HTTPException(400, str(e))


class RefIn(BaseModel):
    name: str
    image: str


@app.post("/api/kresba/ref")
def kresba_ref(inp: RefIn):
    """Postava z jedné fotky (předloha tváře, bez tréninku)."""
    import addon3d
    if not DESKTOP and not os.environ.get("PREKLIZKA_3D_TEST"):
        raise HTTPException(404, "Jen v Preklizka.exe.")
    try:
        return addon3d.add_ref(inp.name, base64.b64decode(inp.image.split(",")[-1]))
    except Exception as e:
        raise HTTPException(400, str(e))


@app.post("/api/kresba/install")
def kresba_install():
    import addon3d
    if not DESKTOP and not os.environ.get("PREKLIZKA_3D_TEST"):
        raise HTTPException(404, "Jen v Preklizka.exe.")
    return addon3d.start_install_k()


@app.get("/api/commons")
def commons_search(q: str):
    """Fotky z Wikimedia Commons pro 3D režim (pohledy auta); jen Preklizka.exe."""
    import commons
    if not DESKTOP:
        raise HTTPException(404, "Jen v Preklizka.exe.")
    try:
        return {"items": commons.search(q.strip()[:200])}
    except Exception as e:                                    # noqa: BLE001
        raise HTTPException(502, f"Wikimedia Commons neodpovídá ({e}).")


@app.get("/api/commons/img")
def commons_img(url: str):
    import commons
    if not DESKTOP:
        raise HTTPException(404, "Jen v Preklizka.exe.")
    try:
        data, ct = commons.fetch(url)
    except ValueError as e:
        raise HTTPException(400, str(e))
    except Exception as e:                                    # noqa: BLE001
        raise HTTPException(502, f"Obrázek se nepodařilo stáhnout ({e}).")
    return Response(data, media_type=ct)


class WheelsIn(BaseModel):
    img: str


@app.post("/api/ai/wheels")
def ai_wheels(inp: WheelsIn):
    import ai
    try:
        img = ai.decode(base64.b64decode(inp.img.split(",")[-1]))
    except Exception:
        raise HTTPException(400, "Poškozený obrázek.")
    return {"wheels": ai.detect_wheels(img)}


@app.get("/")
def index():
    return FileResponse(WEB / "index.html", headers={"Cache-Control": "no-cache"})


@app.get("/3d")
def model3d():
    if not DESKTOP:                                          # 3D režim jen v Preklizka.exe
        raise HTTPException(404, "3D režim je jen ve Windows verzi (Preklizka.exe).")
    return FileResponse(WEB / "3d.html", headers={"Cache-Control": "no-cache"})


@app.get("/puzzle")
def puzzle_page():
    return FileResponse(WEB / "puzzle_app.html", headers={"Cache-Control": "no-cache"})


@app.get("/stavby")
def stavby_page():
    return FileResponse(WEB / "stavby_app.html", headers={"Cache-Control": "no-cache"})


class StavbaIn(BaseModel):
    projekt: dict


def _stavby():
    import stavby
    return stavby


@app.get("/api/stavby")
def stavby_list():
    st = _stavby()
    if not st.list_projects():                               # první spuštění: vzorová hasičárna
        import json as _json
        vz = Path(__file__).resolve().parent / "stavby_vzory" / "hasicarna.json"
        vz = vz if vz.exists() else BASE / "stavby_vzory" / "hasicarna.json"
        if vz.exists():
            st.save_project("Hasicarna", _json.loads(vz.read_text(encoding="utf-8")))
    return {"stavby": st.list_projects(), "slozka": str(st.data_dir())}


@app.get("/api/stavby/{pid}")
def stavby_get(pid: str):
    try:
        proj, mt = _stavby().load_project(pid)
    except FileNotFoundError:
        raise HTTPException(404, "Stavba neexistuje.")
    return {"id": pid, "projekt": proj, "zmeneno": mt}


@app.put("/api/stavby/{pid}")
def stavby_put(pid: str, inp: StavbaIn):
    sid, mt = _stavby().save_project(pid, inp.projekt)
    return {"id": sid, "zmeneno": mt}


@app.post("/api/stavby-vypocet")
def stavby_build(inp: StavbaIn):
    try:
        return JSONResponse(_stavby().build(inp.projekt))
    except ValueError as e:
        raise HTTPException(422, str(e))
    except Exception as e:                                   # noqa: BLE001
        raise HTTPException(422, f"Projekt nejde spočítat: {e}")


@app.get("/api/health")
def health():
    return {"ok": True, "version": VERSION, "update": DESKTOP or bool(WATCHTOWER_URL and WATCHTOWER_TOKEN),
            "updateNeedsPassword": bool(UPDATE_PASSWORD) and not DESKTOP, "mode": "exe" if DESKTOP else "server",
            "ai": ai_dev(), "window": os.environ.get("PREKLIZKA_WINDOW") == "1",
            "exe": sys.executable if DESKTOP and getattr(sys, "frozen", False) else ""}


@app.post("/api/build")
def build(inp: BuildIn):
    n = inp.W * inp.H
    if n <= 0 or n > 12_000_000:
        raise HTTPException(400, "Obrázek má nepodporovanou velikost.")
    try:
        lab = np.frombuffer(base64.b64decode(inp.lab), np.int8).astype(np.int16).reshape(inp.H, inp.W)
        line = np.frombuffer(base64.b64decode(inp.line), np.uint8).reshape(inp.H, inp.W)
        hole = np.frombuffer(base64.b64decode(inp.hole), np.uint8).reshape(inp.H, inp.W)
    except Exception:
        raise HTTPException(400, "Poškozená data obrázku.")
    with _latest_lock:
        if inp.client:
            _latest[inp.client] = max(_latest.get(inp.client, 0), inp.seq)
            if len(_latest) > 200:
                _latest.clear()
    with _lock:
        # než na nás přišla řada, mohla přijít novější změna od stejného klienta -> tenhle výpočet přeskočit
        if inp.client and _latest.get(inp.client, 0) > inp.seq:
            raise HTTPException(409, "Zastaralý požadavek.")
        try:
            res = _get_pool().submit(_run_build, lab, inp.cent, inp.roles, inp.opt, line, hole).result(timeout=300)
        except ValueError as e:
            raise HTTPException(422, str(e))
        except cf.process.BrokenProcessPool:
            global _pool
            _pool = None
            raise HTTPException(503, "Výpočet spadl (nejspíš došla paměť). Zkus menší obrázek nebo méně barev.")
    st = res["stats"]
    res["stats"] = {k: (float(v) if isinstance(v, (np.floating,)) else int(v) if isinstance(v, (np.integer,)) else v) for k, v in st.items()}
    return JSONResponse(res)


@app.post("/api/update")
def update(x_update_password: str = Header(default="")):
    if DESKTOP:
        import updater
        try:
            info = updater.start_update(VERSION)
        except Exception as e:
            raise HTTPException(502, f"Aktualizace se nepovedla: {e}")
        return info
    if not (WATCHTOWER_URL and WATCHTOWER_TOKEN):
        raise HTTPException(501, "Aktualizace z appky není nastavená (chybí Watchtower).")
    if UPDATE_PASSWORD and x_update_password != UPDATE_PASSWORD:
        raise HTTPException(403, "Špatné heslo.")
    try:
        # Watchtower stáhne novou verzi a appku restartuje; odpověď může přijít až po restartu
        r = httpx.post(f"{WATCHTOWER_URL}/v1/update", headers={"Authorization": f"Bearer {WATCHTOWER_TOKEN}"}, timeout=5)
        return {"ok": r.status_code < 400, "status": r.status_code}
    except httpx.TimeoutException:
        return {"ok": True, "status": "running"}
    except Exception as e:
        raise HTTPException(502, f"Watchtower neodpovídá: {e}")
