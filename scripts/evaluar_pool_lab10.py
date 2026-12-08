#!/usr/bin/env python3
"""Visor local de juicios manuales Lab 10. Sin recuperación ni IA."""
import csv
import hashlib
import os
import shutil
import tempfile
from datetime import datetime
from pathlib import Path
import tkinter as tk
from tkinter import ttk, messagebox
from tkinter.scrolledtext import ScrolledText

ROOT = Path(__file__).resolve().parents[1]
POOL = ROOT / 'data/lab10/pool_to_judge.csv'
BACKUPS = ROOT / 'results/lab10/pool_backups'
FIELDS = ['query_id', 'query', 'document_id', 'language', 'title', 'chunk', 'relevant']


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f, strict=True)
        if reader.fieldnames != FIELDS:
            raise ValueError('Cabecera inesperada del pool.')
        rows = list(reader)
    keys = set()
    for r in rows:
        if None in r or any(v is None for v in r.values()) or r['relevant'] not in ('', '0', '1'):
            raise ValueError('Fila inválida en el pool.')
        key = (r['query_id'], r['document_id'])
        if key in keys:
            raise ValueError(f'Par duplicado: {key}')
        keys.add(key)
    return rows


def save(path, rows, expected_hash):
    if digest(path) != expected_hash:
        raise RuntimeError('El CSV ha cambiado fuera del visor. Cierra y vuelve a abrir el programa; no se ha sobrescrito.')
    fd, tmp = tempfile.mkstemp(prefix='pool_judge_', suffix='.tmp', dir=path.parent)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8-sig', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(rows)
            f.flush()
            os.fsync(f.fileno())
        if digest(path) != expected_hash:
            raise RuntimeError('El CSV ha cambiado durante el guardado. No se ha sobrescrito.')
        os.replace(tmp, path)
        return digest(path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


class Judge:
    def __init__(self, root, db, rows, path=POOL):
        self.root, self.db, self.rows, self.path = root, db, rows, path
        self.filehash = digest(path)
        self.pending = [i for i, r in enumerate(rows) if r['relevant'] == '']
        self.history = []
        self.cache = {}
        self.current = None
        self.ready = False
        self.search_pos = 0
        self.matches = []
        root.title('Lab 10 — Evaluación manual de relevancia')
        root.geometry('1250x830')
        root.minsize(800, 580)
        root.columnconfigure(0, weight=1)
        root.rowconfigure(4, weight=1)

        top = ttk.Frame(root, padding=(12, 8))
        top.grid(row=0, column=0, sticky='ew')
        top.columnconfigure(0, weight=1)
        self.progress_label = ttk.Label(top, font=('Segoe UI', 12, 'bold'))
        self.progress_label.grid(row=0, column=0, sticky='w')
        self.progress = ttk.Progressbar(top, maximum=max(len(rows), 1))
        self.progress.grid(row=1, column=0, sticky='ew', pady=(5, 0))
        self.question = tk.Text(root, height=4, wrap='word', font=('Segoe UI', 13), padx=10, pady=5)
        self.question.grid(row=1, column=0, sticky='ew', padx=12)
        self.question.config(state='disabled')
        self.meta = ttk.Label(root, padding=(12, 6), font=('Segoe UI', 10, 'bold'), wraplength=1100)
        self.meta.grid(row=2, column=0, sticky='ew')
        search = ttk.Frame(root, padding=(12, 2))
        search.grid(row=3, column=0, sticky='ew')
        search.columnconfigure(1, weight=1)
        ttk.Label(search, text='Buscar en documento:').grid(row=0, column=0, padx=(0, 6))
        self.term = tk.StringVar()
        self.entry = ttk.Entry(search, textvariable=self.term)
        self.entry.grid(row=0, column=1, sticky='ew')
        ttk.Button(search, text='Buscar', command=self.find).grid(row=0, column=2, padx=4)
        ttk.Button(search, text='Siguiente coincidencia', command=self.next_match).grid(row=0, column=3, padx=4)
        self.match_label = ttk.Label(search, text='')
        self.match_label.grid(row=0, column=4, padx=6)
        self.entry.bind('<Return>', lambda e: self.find())
        self.term.trace_add('write', self.clear_search)

        pane = ttk.Panedwindow(root, orient='horizontal')
        pane.grid(row=4, column=0, sticky='nsew', padx=12, pady=8)
        left = ttk.LabelFrame(pane, text='Fragmento recuperado (orientativo)', padding=5)
        right = ttk.LabelFrame(pane, text='Documento completo (base del juicio)', padding=5)
        pane.add(left, weight=1); pane.add(right, weight=2)
        self.chunk = ScrolledText(left, wrap='word', font=('Segoe UI', 11), padx=6, pady=6)
        self.chunk.pack(expand=True, fill='both')
        self.chunk.config(state='disabled')
        self.doc = ScrolledText(right, wrap='word', font=('Segoe UI', 11), padx=6, pady=6)
        self.doc.pack(expand=True, fill='both')
        self.doc.config(state='disabled')
        self.doc.tag_configure('match', background='#fff1a8', foreground='#111111')
        self.doc.tag_configure('active_match', background='#f6aa40', foreground='#111111')

        controls = ttk.Frame(root, padding=(12, 4))
        controls.grid(row=5, column=0, sticky='ew')
        self.b0 = ttk.Button(controls, text='0 — No responde', command=lambda: self.judge('0'))
        self.b1 = ttk.Button(controls, text='1 — Responde', command=lambda: self.judge('1'))
        self.skip_button = ttk.Button(controls, text='Saltar (dudoso)', command=self.skip)
        self.undo_button = ttk.Button(controls, text='Deshacer último', command=self.undo)
        for b in (self.b0, self.b1, self.skip_button, self.undo_button):
            b.pack(side='left', padx=(0, 8))
        ttk.Button(controls, text='Cerrar', command=root.destroy).pack(side='right')
        self.status = ttk.Label(root, padding=(12, 5), text='')
        self.status.grid(row=6, column=0, sticky='ew')
        root.bind('<Control-Key-0>', lambda e: self.judge('0'))
        root.bind('<Control-Key-1>', lambda e: self.judge('1'))
        root.bind('<Control-f>', lambda e: self.entry.focus_set())
        root.bind('<F3>', lambda e: self.next_match())
        root.bind('<KeyPress-0>', lambda e: self.key_judge(e, '0'))
        root.bind('<KeyPress-1>', lambda e: self.key_judge(e, '1'))
        self.show_next()

    def key_judge(self, event, value):
        if event.widget != self.entry:
            self.judge(value)
            return 'break'

    @staticmethod
    def set_text(widget, text):
        widget.config(state='normal')
        widget.delete('1.0', 'end')
        widget.insert('1.0', text)
        widget.config(state='disabled')
        widget.see('1.0')

    def document(self, did):
        if did not in self.cache:
            with self.db.transaction():
                self.db.execute('SET TRANSACTION READ ONLY')
                row = self.db.execute('SELECT title, language, clean_text FROM documents WHERE document_id=%s', (did,)).fetchone()
            if row is None or not row[2] or not row[2].strip():
                raise RuntimeError('Documento inexistente o sin texto en PostgreSQL.')
            self.cache[did] = row
        return self.cache[did]

    def show_next(self):
        self.ready = False
        n = len(self.rows) - len(self.pending)
        self.progress['value'] = n
        self.progress_label.config(text=f'Completados: {n}/{len(self.rows)}  |  Pendientes: {len(self.pending)}  |  Esta sesión: {len(self.history)}')
        self.undo_button.config(state='normal' if self.history else 'disabled')
        self.term.set('')
        for b in (self.b0, self.b1): b.config(state='disabled')
        self.skip_button.config(state='normal' if self.pending else 'disabled')
        if not self.pending:
            self.current = None
            self.meta.config(text='Todos los pares tienen juicio.')
            self.set_text(self.question, 'Evaluación completada.')
            self.set_text(self.chunk, '')
            self.set_text(self.doc, '')
            return
        self.current = self.pending[0]
        row = self.rows[self.current]
        self.set_text(self.question, f"Pregunta {row['query_id']}\n{row['query']}")
        self.meta.config(text=f"{row['title']}  |  {row['language']}  |  {row['document_id']}")
        self.set_text(self.chunk, row['chunk'])
        self.set_text(self.doc, '')
        try:
            title, lang, text = self.document(row['document_id'])
            if title != row['title'] or lang != row['language']:
                raise RuntimeError('Los metadatos de PostgreSQL no coinciden con el pool.')
            self.set_text(self.doc, text)
        except Exception as exc:
            self.status.config(text='Error de lectura: juicio deshabilitado. Puedes saltar el par.')
            messagebox.showerror('Documento no disponible', str(exc), parent=self.root)
            return
        self.ready = True
        for b in (self.b0, self.b1): b.config(state='normal')
        self.doc.focus_set()

    def judge(self, value):
        if not self.ready or self.current is None:
            return
        i = self.current
        self.rows[i]['relevant'] = value
        try:
            self.filehash = save(self.path, self.rows, self.filehash)
        except Exception as exc:
            self.rows[i]['relevant'] = ''
            messagebox.showerror('No se guardó', str(exc), parent=self.root)
            return
        self.pending.pop(0)
        self.history.append(i)
        self.status.config(text=f'Juicio {value} guardado automáticamente.')
        self.show_next()

    def skip(self):
        if self.pending:
            self.pending.append(self.pending.pop(0))
            self.status.config(text='Par aplazado, sin asignar juicio.')
            self.show_next()

    def undo(self):
        if not self.history:
            return
        i = self.history[-1]
        old = self.rows[i]['relevant']
        self.rows[i]['relevant'] = ''
        try:
            self.filehash = save(self.path, self.rows, self.filehash)
        except Exception as exc:
            self.rows[i]['relevant'] = old
            messagebox.showerror('No se guardó', str(exc), parent=self.root)
            return
        self.history.pop()
        self.pending.insert(0, i)
        self.status.config(text='Último juicio deshecho y guardado.')
        self.show_next()

    def clear_search(self, *args):
        self.doc.tag_remove('match', '1.0', 'end')
        self.doc.tag_remove('active_match', '1.0', 'end')
        self.matches = []
        self.search_pos = 0
        self.match_label.config(text='')

    def find(self):
        self.clear_search()
        term = self.term.get().strip()
        if not term: return 'break'
        start = '1.0'
        count = tk.IntVar(master=self.root)
        while True:
            pos = self.doc.search(term, start, stopindex='end', nocase=True, count=count)
            if not pos or count.get() <= 0: break
            end = self.doc.index(f'{pos}+{count.get()}c')
            self.matches.append((pos, end))
            self.doc.tag_add('match', pos, end)
            start = end
        if self.matches: self.next_match()
        else: self.match_label.config(text='0 coincidencias')
        return 'break'

    def next_match(self):
        if not self.matches:
            if self.term.get().strip(): self.find()
            return 'break'
        self.doc.tag_remove('active_match', '1.0', 'end')
        i = self.search_pos % len(self.matches)
        pos, end = self.matches[i]
        self.doc.tag_add('active_match', pos, end)
        self.doc.see(pos)
        self.match_label.config(text=f'{i+1}/{len(self.matches)}')
        self.search_pos += 1
        return 'break'


def main():
    # Usa la misma conexión que consultar_corpus_lab10.py; no llama a retrieve().
    from retriever_lab9 import connect
    rows = load(POOL)
    BACKUPS.mkdir(parents=True, exist_ok=True)
    backup = BACKUPS / f"pool_to_judge_visor_{datetime.now():%Y%m%d_%H%M%S_%f}.csv"
    shutil.copy2(POOL, backup)
    print('Copia de seguridad:', backup, flush=True)
    with connect() as db:
        root = tk.Tk()
        Judge(root, db, rows)
        root.mainloop()
    rows = load(POOL)
    print('Completados:', sum(r['relevant'] in ('0','1') for r in rows), '/', len(rows))
    print('Pendientes:', sum(r['relevant'] == '' for r in rows))


if __name__ == '__main__':
    main()
