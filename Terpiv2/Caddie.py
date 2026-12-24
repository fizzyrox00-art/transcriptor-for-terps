from __future__ import annotations

import argparse
import json
import sys
import unicodedata
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

MEDICO = "Médico"
SEGUROS = "Seguros y facturación"
LEGAL = "Legal"
GOBIERNO = "Gobierno"
REGIONAL = "Regionalismos y expresiones"
FARMACO = "Farmacología"
DOMINIOS = {"EN": (MEDICO, SEGUROS, LEGAL, GOBIERNO),
            "ES": (REGIONAL, FARMACO)}
ARCHIVOS = (
    ("EN", MEDICO, ("CorpusMaestro_Medico_EN_H.json", "CorpusMaestro_Medico_EN.json")),
    ("EN", LEGAL, ("CorpusMaestro_Legal_EN_H.json", "CorpusMaestro_Legal_EN.json")),
    ("EN", GOBIERNO, ("CorpusMaestro_Gobierno_EN_H.json", "CorpusMaestro_Gobierno_EN.json")),
    ("ES", REGIONAL, ("CorpusMaestro_ES.json",)),
    ("ES", FARMACO, ("CorpusMaestro_Medico_ES.json",)),
)


def normalizar(texto):
    texto = unicodedata.normalize("NFC", str(texto)).casefold()
    return " ".join("".join(c for c in unicodedata.normalize("NFD", texto)
                            if c not in "\u0300\u0301\u0302\u0308").split())


def valores(obj):
    if isinstance(obj, str):
        return (obj.strip(),) if obj.strip() else ()
    if isinstance(obj, (list, tuple)):
        return unico(*(valores(x) for x in obj))
    if isinstance(obj, dict):
        return valores(obj.get("forma") or obj.get("termino") or obj.get("texto"))
    return ()


def unico(*grupos):
    return tuple(dict.fromkeys(x for g in grupos for x in g if x))


def fuentes(*objetos):
    resultado = []
    for obj in objetos:
        if isinstance(obj, (list, tuple)):
            resultado.extend(fuentes(*obj))
        elif isinstance(obj, str):
            resultado.extend(valores(obj))
        elif isinstance(obj, dict):
            nombre = obj.get("nombre") or obj.get("atribucion") or ""
            urls = unico(*(valores(obj.get(k)) for k in ("url", "url_en", "url_es")))
            resultado.append(" — ".join(x for x in (nombre, " | ".join(urls)) if x))
    return unico(resultado)


@dataclass(frozen=True)
class Acepcion:
    traducciones: tuple = ()
    definiciones: tuple = ()
    regiones: tuple = ()
    variantes: tuple = ()
    sinonimos: tuple = ()
    fuentes: tuple = ()
    contexto: tuple = ()
    notas: tuple = ()
    otras_formas: tuple = ()
    recuperacion: tuple = ()


def acepcion(r, idioma, *, extra_variantes=(), extra_fuentes=(), contexto=(),
             equivalencias=None):
    eq = (unico(valores(r.get("equivalencias")), valores(r.get("equivalentes_en")),
                valores(r.get("equivalencias_en")), valores(r.get("alternativas_es")))
          if equivalencias is None else equivalencias)
    return Acepcion(
        traducciones=eq,
        definiciones=valores(r.get("definiciones") or r.get("definicion")),
        regiones=valores(r.get("regiones")),
        variantes=unico(valores(r.get("variantes")), extra_variantes),
        sinonimos=valores(r.get("sinonimos")),
        fuentes=fuentes(r.get("fuentes"), r.get("fuente"), r.get("url_entrada"), extra_fuentes),
        contexto=unico(contexto, valores(r.get("tipo")), valores(r.get("subdominio"))),
        notas=valores(r.get("nota_interprete")),
    )


@dataclass
class Entrada:
    termino: str
    idioma: str
    dominio: str
    acepciones: list = field(default_factory=list)
    clave: str = ""
    indice: str = ""

    def preparar(self):
        self.clave = normalizar(self.termino)
        campos = [self.termino]
        for a in self.acepciones:
            campos.extend(a.traducciones + a.variantes + a.sinonimos + a.otras_formas + a.recuperacion)
        self.indice = normalizar(" ".join(campos))

    @property
    def traducciones(self):
        return unico(*(a.traducciones for a in self.acepciones))


class Catalogo:
    def __init__(self):
        self._entradas = {}
        self.entradas = []
        self.avisos = []
        self.archivos = []

    def agregar(self, termino, idioma, dominio, sentido):
        if not isinstance(termino, str) or not termino.strip():
            raise ValueError("Entrada sin término")
        termino = termino.strip()
        clave = (idioma, dominio, unicodedata.normalize("NFC", termino).casefold())
        e = self._entradas.setdefault(clave, Entrada(termino, idioma, dominio))
        if sentido not in e.acepciones:
            e.acepciones.append(sentido)

    def preparar(self):
        self.entradas = sorted(self._entradas.values(),
                               key=lambda e: (normalizar(e.termino), e.idioma, e.dominio))
        for e in self.entradas:
            e.preparar()

    def buscar(self, consulta="", idioma="Todos", dominio="Todos"):
        q = normalizar(consulta)
        palabras = q.split()
        exactas, prefijos, resto = [], [], []
        for e in self.entradas:
            if idioma != "Todos" and e.idioma != idioma:
                continue
            if dominio != "Todos" and e.dominio != dominio:
                continue
            if q and not all(p in e.indice for p in palabras):
                continue
            if q and e.clave == q:
                exactas.append(e)
            elif q and e.clave.startswith(q):
                prefijos.append(e)
            else:
                resto.append(e)
        return exactas + prefijos + resto


def cargar_medico_en(c, d):
    base = d["base_sqlite"]
    terminos = {t["id"]: t for t in base["terminos"]}
    origenes = {s["id"]: s for s in base["fuentes"]}
    variantes = defaultdict(list)
    for v in base.get("variantes", []):
        variantes[v["acepcion_id"]].extend(valores(v.get("forma")))
    for a in base["acepciones"]:
        t = terminos[a["termino_id"]]
        c.agregar(t["termino"], "EN", MEDICO,
                  acepcion(a, "EN", extra_variantes=unico(variantes[a["id"]]),
                           extra_fuentes=fuentes(origenes.get(a.get("fuente_id")))))
    fuentes_originales = d["fuentes_editoriales_originales"]
    for grupo in d["grupos_en"]:
        for candidato in grupo.get("candidatos", []):
            archivo = candidato["archivo"]
            origen = fuentes_originales[archivo]
            filas = origen["resultados"] if isinstance(origen, dict) else origen
            r = filas[candidato["indice"]]
            dominio = SEGUROS if candidato.get("dominio") == "seguros" else MEDICO
            eq = None
            if archivo.startswith("abreviaturas_medicas") and not r.get("equivalencias"):
                ds = valores(r.get("definiciones"))
                eq = ds[1:] if len(ds) > 1 else ()
            c.agregar(r.get("termino") or grupo["termino"], "EN", dominio,
                      acepcion(r, "EN", equivalencias=eq))


def cargar_resultados(c, d, idioma, dominio):
    for r in d["resultados"]:
        if dominio == FARMACO:
            forms = valores(r.get("formas_es"))
            original = valores(r.get("termino_en"))
            if not forms and not original:
                raise ValueError("Registro farmacológico sin denominación")
            eq = unico(valores(r.get("equivalencias_en")), original)
            for forma in forms or original:
                a = Acepcion(
                    traducciones=eq,
                    definiciones=valores(r.get("definiciones")),
                    variantes=tuple(x for x in forms if x != forma),
                    fuentes=fuentes(r.get("fuente_maestro"), r.get("url_fuente")),
                    otras_formas=unico(valores(r.get("equivalencias_es_fuente")),
                                       valores(r.get("alternativas_es_fuente"))),
                    recuperacion=valores(r.get("formas_recuperacion")),
                    notas=() if forms else ("Nombre original EN; sin forma ES registrada.",),
                )
                c.agregar(forma, idioma, dominio, a)
        else:
            termino = r["termino"]
            if r.get("acepciones"):
                for a in r["acepciones"]:
                    c.agregar(termino, idioma, dominio,
                              acepcion(a, idioma, extra_variantes=valores(r.get("formas_originales"))))
            else:
                contextuales = r.get("acepciones_contextuales", [])
                general = acepcion(r, idioma)
                cubiertas = unico(*(valores(a.get("equivalencias")) for a in contextuales))
                if (not contextuales or general.definiciones or general.notas or
                        general.sinonimos or general.variantes or general.regiones or
                        set(general.traducciones) - set(cubiertas)):
                    c.agregar(termino, idioma, dominio, general)
                for a in contextuales:
                    c.agregar(termino, idioma, dominio,
                              acepcion(a, idioma, contexto=valores(a.get("dominio"))))


def raiz_corpus(raiz=None):
    bases = [Path(raiz)] if raiz else [
        Path(sys.executable).resolve().parent if getattr(sys, "frozen", False)
        else Path(__file__).resolve().parent,
        Path.cwd(),
    ]
    for base in bases:
        for candidato in (base / "assets/dictionaries/corpus", base / "corpus", base):
            if (candidato / "EN").is_dir() or (candidato / "ES").is_dir():
                return candidato
    return bases[0] / "assets/dictionaries/corpus"


def cargar_catalogo(raiz=None):
    c = Catalogo()
    raiz = raiz_corpus(raiz)
    for idioma, dominio, nombres in ARCHIVOS:
        ruta = next((raiz / idioma / n for n in nombres if (raiz / idioma / n).is_file()), None)
        if ruta is None:
            c.avisos.append(f"No se encontró {nombres[0]}")
            continue
        parcial = Catalogo()
        d = None
        try:
            with ruta.open(encoding="utf-8-sig") as f:
                d = json.load(f)
            if dominio == MEDICO and idioma == "EN":
                cargar_medico_en(parcial, d)
            else:
                cargar_resultados(parcial, d, idioma, dominio)
            for e in parcial._entradas.values():
                for a in e.acepciones:
                    c.agregar(e.termino, e.idioma, e.dominio, a)
            c.archivos.append(ruta)
        except (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError) as exc:
            c.avisos.append(f"{ruta.name}: {type(exc).__name__}: {exc}")
        finally:
            del parcial, d
    c.preparar()
    return c


def mostrar(catalogo):
    import tkinter as tk
    from tkinter import ttk

    root = tk.Tk()
    root.title("Terpi — Caddie")
    root.geometry("1010x650")
    root.minsize(700, 440)
    root.columnconfigure(0, weight=1)
    root.rowconfigure(2, weight=1)
    barra = ttk.Frame(root, padding=(12, 10, 12, 5))
    barra.grid(row=0, column=0, sticky="ew")
    barra.columnconfigure(1, weight=1)
    consulta = tk.StringVar()
    idioma = tk.StringVar(value="Todos")
    dominio = tk.StringVar(value="Todos")
    ttk.Label(barra, text="Buscar:").grid(row=0, column=0, padx=(0, 8))
    buscador = ttk.Entry(barra, textvariable=consulta)
    buscador.grid(row=0, column=1, sticky="ew")
    ttk.Button(barra, text="Limpiar", command=lambda: consulta.set("")).grid(row=0, column=2, padx=(8, 0))
    filtros = ttk.Frame(root, padding=(12, 0, 12, 8))
    filtros.grid(row=1, column=0, sticky="ew")
    ttk.Label(filtros, text="Idioma:").pack(side="left")
    combo_idioma = ttk.Combobox(filtros, textvariable=idioma, values=("Todos", "EN", "ES"), state="readonly", width=9)
    combo_idioma.pack(side="left", padx=(6, 18))
    ttk.Label(filtros, text="Ámbito:").pack(side="left")
    combo_dominio = ttk.Combobox(filtros, textvariable=dominio,
                                values=("Todos", *DOMINIOS["EN"], *DOMINIOS["ES"]),
                                state="readonly", width=28)
    combo_dominio.pack(side="left", padx=6)

    panes = ttk.Panedwindow(root, orient="horizontal")
    panes.grid(row=2, column=0, sticky="nsew", padx=12, pady=(0, 8))
    izquierda = ttk.Frame(panes)
    derecha = ttk.Frame(panes)
    panes.add(izquierda, weight=2)
    panes.add(derecha, weight=3)
    izquierda.rowconfigure(0, weight=1)
    izquierda.columnconfigure(0, weight=1)
    derecha.rowconfigure(0, weight=1)
    derecha.columnconfigure(0, weight=1)
    lista = ttk.Treeview(izquierda, columns=("idioma", "ambito"), show="tree headings", selectmode="browse")
    for col, titulo, ancho, minimo in (
        ("#0", "Término", 200, 110), ("idioma", "Idioma", 47, 42), ("ambito", "Ámbito", 135, 95)):
        lista.heading(col, text=titulo)
        lista.column(col, width=ancho, minwidth=minimo, stretch=col != "idioma")
    lista.grid(row=0, column=0, sticky="nsew")
    sb = ttk.Scrollbar(izquierda, orient="vertical", command=lista.yview)
    sb.grid(row=0, column=1, sticky="ns")
    lista.configure(yscrollcommand=sb.set)
    detalle = tk.Text(derecha, background="#20232b", foreground="#e9e9e9", wrap="word",
                      relief="flat", padx=14, pady=12, font=("Segoe UI", 11),
                      width=38, state="disabled", selectbackground="#40566d")
    detalle.grid(row=0, column=0, sticky="nsew")
    sb2 = ttk.Scrollbar(derecha, orient="vertical", command=detalle.yview)
    sb2.grid(row=0, column=1, sticky="ns")
    detalle.configure(yscrollcommand=sb2.set)
    detalle.tag_configure("titulo", font=("Segoe UI", 17, "bold"), foreground="#f5f5f5")
    detalle.tag_configure("etiqueta", font=("Segoe UI", 10, "bold"), foreground="#a6bcd2")
    detalle.tag_configure("traduccion", font=("Segoe UI", 12, "bold"), foreground="#f0ce9b")

    pie = ttk.Frame(root, padding=(12, 0, 12, 10))
    pie.grid(row=3, column=0, sticky="ew")
    estado = tk.StringVar()
    ttk.Label(pie, textvariable=estado).pack(side="left")
    resultados = []
    pagina = 0
    tam = 200
    seleccionado = None
    pendiente = None

    def pintar(e=None):
        nonlocal seleccionado
        seleccionado = e
        detalle.configure(state="normal")
        detalle.delete("1.0", "end")
        if e is None:
            detalle.insert("end", "Selecciona un término para consultar sus acepciones.")
        else:
            detalle.insert("end", e.termino + "\n", "titulo")
            detalle.insert("end", f"{e.idioma} · {e.dominio}\n\n", "etiqueta")
            for i, a in enumerate(e.acepciones, 1):
                if len(e.acepciones) > 1:
                    detalle.insert("end", f"Acepción {i}\n", "etiqueta")
                for label, vs, tag in (
                    ("Traducción", a.traducciones, "traduccion"),
                    ("Definición", a.definiciones, ""),
                    ("Regiones", a.regiones, ""),
                    ("Contexto", a.contexto, ""),
                    ("Variantes", tuple(v for v in a.variantes if v != e.termino), ""),
                    ("Sinónimos", a.sinonimos, ""),
                    ("Otras formas en la fuente", tuple(v for v in a.otras_formas if v != e.termino), ""),
                    ("Formas para recuperación (no son equivalencias)", tuple(v for v in a.recuperacion if v != e.termino), ""),
                    ("Nota", a.notas, ""), ("Fuente", a.fuentes, "")):
                    if vs:
                        detalle.insert("end", label + "\n", "etiqueta")
                        detalle.insert("end", "\n".join(vs) + "\n", tag)
                if not a.traducciones and not a.definiciones:
                    detalle.insert("end", "Sin definición ni traducción registrada.\n")
                detalle.insert("end", "\n")
        detalle.configure(state="disabled")
        detalle.yview_moveto(0)
        copiar.configure(state="normal" if e and e.traducciones else "disabled")

    def copiar_eq():
        if seleccionado and seleccionado.traducciones:
            root.clipboard_clear()
            root.clipboard_append("\n".join(seleccionado.traducciones))

    copiar = ttk.Button(pie, text="Copiar traducción", command=copiar_eq, state="disabled")
    copiar.pack(side="right")

    def mostrar_pagina():
        hijos = lista.get_children()
        if hijos:
            lista.delete(*hijos)
        inicio = pagina * tam
        for i, e in enumerate(resultados[inicio:inicio + tam], inicio):
            lista.insert("", "end", iid=str(i), text=e.termino, values=(e.idioma, e.dominio))
        n = len(resultados)
        estado.set(f"{n:,} resultados · {inicio + 1 if n else 0}–{min(inicio + tam, n)}")
        anterior.configure(state="normal" if pagina else "disabled")
        siguiente.configure(state="normal" if inicio + tam < n else "disabled")
        pintar()
        hijos = lista.get_children()
        if hijos:
            lista.selection_set(hijos[0])
            lista.focus(hijos[0])

    def mover(delta):
        nonlocal pagina
        pagina += delta
        mostrar_pagina()

    siguiente = ttk.Button(pie, text="Siguiente", command=lambda: mover(1))
    siguiente.pack(side="right", padx=(4, 12))
    anterior = ttk.Button(pie, text="Anterior", command=lambda: mover(-1))
    anterior.pack(side="right")

    def buscar():
        nonlocal resultados, pagina, pendiente
        pendiente = None
        resultados = catalogo.buscar(consulta.get(), idioma.get(), dominio.get())
        pagina = 0
        mostrar_pagina()

    def programar(*_):
        nonlocal pendiente
        if pendiente is not None:
            root.after_cancel(pendiente)
        pendiente = root.after(120, buscar)

    def cambiar_idioma(_):
        opciones = DOMINIOS.get(idioma.get(), DOMINIOS["EN"] + DOMINIOS["ES"])
        combo_dominio.configure(values=("Todos", *opciones))
        if dominio.get() not in opciones:
            dominio.set("Todos")
        programar()

    def seleccion(_):
        ids = lista.selection()
        if ids and int(ids[0]) < len(resultados):
            pintar(resultados[int(ids[0])])

    lista.bind("<<TreeviewSelect>>", seleccion)
    consulta.trace_add("write", programar)
    combo_idioma.bind("<<ComboboxSelected>>", cambiar_idioma)
    combo_dominio.bind("<<ComboboxSelected>>", programar)
    buscador.bind("<Return>", lambda _: lista.focus_set())
    root.bind("<Control-f>", lambda _: (buscador.focus_set(), buscador.selection_range(0, "end")))
    if catalogo.avisos:
        from tkinter import messagebox
        root.after(50, lambda: messagebox.showwarning(
            "Corpus no disponibles", "No se cargaron todos los corpus:\n\n" +
            "\n".join(catalogo.avisos), parent=root))
    buscar()
    buscador.focus_set()
    root.mainloop()


def main():
    p = argparse.ArgumentParser(description="Caddie: glosario local de Terpi")
    p.add_argument("--raiz", type=Path, help="Ruta del proyecto, dictionaries o corpus")
    p.add_argument("--comprobar", action="store_true", help="Comprueba la lectura sin abrir la interfaz")
    args = p.parse_args()
    c = cargar_catalogo(args.raiz)
    if args.comprobar:
        for idioma, ds in DOMINIOS.items():
            for dominio in ds:
                es = c.buscar(idioma=idioma, dominio=dominio)
                print(f"{idioma} | {dominio}: {len(es)} términos, {sum(len(e.acepciones) for e in es)} acepciones")
        for aviso in c.avisos:
            print("AVISO:", aviso)
        return int(bool(c.avisos))
    mostrar(c)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
