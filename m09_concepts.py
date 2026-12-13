from __future__ import annotations

import functools
import json
import os
import re
from collections import Counter

import numpy as np
from mathkg.common import concept_iri, normalize_name, statement_iri
from mathkg.model import Context, Doc, Facts, paragraph_id
from mathkg.models import get_sentence_model
from mathkg.registry import tool

NAMED_RU = re.compile(
    r"(?:(\[[^\]]{1,25}\])[^.]{0,40}?)?"
    r"\b(теорем[аеуыой]*|лемм[аеуыой]*|неравенств[оауе]?|формул[аеуыой]*|уравнени[еяю]|"
    r"принцип[аеу]?|гипотез[аеуыой]*|критери[йяю]|тождеств[оау]?)\s+"
    r"((?:[А-ЯЁ][а-яё]+(?:\s*[–—-]\s*|\s+и\s+)?){1,3})"
    r"(?:(?:,\s*|\s+доказанн\w*\s+в\s+|\s+из\s+|\s+см\.\s*|\s*)(\[[^\]]{1,25}\]))?"
    r"(?:\s*[–—:-]\s*([^.;\n]{10,160}))?"
)
WORD = re.compile(r"[А-Яа-яЁё]+")

STOP_CONCEPTS = {
    "функция", "пространство", "множество", "уравнение", "задача", "теорема",
    "лемма", "метод", "система", "решение", "условие", "область", "точка",
    "значение", "свойство", "класс", "вид", "случай", "оператор", "число",
}

BAD_NAMED = {"решение", "доказательство", "замечание", "пример", "следствие", "введение"}

CORPUS_VOCAB = {}
VOCAB_VECTORS = None
VOCAB_IRIS = []

@functools.lru_cache(maxsize=50000)
def cached_norm(phrase: str) -> str:
    return normalize_name(phrase)

def _parse_bibliography(text: str) -> dict[str, str]:
    """Ищет нумерованные записи литературы в последней трети текста статьи."""
    tail = text[int(len(text) * 0.65):]
    bib: dict[str, str] = {}
    # Находим все вхождения [номер] в конце статьи и забираем текст до следующего [номер+1]
    markers = list(re.finditer(r"\[(\d{1,3})\]", tail))
    for idx, m in enumerate(markers):
        num = m.group(1)
        start = m.end()
        end = markers[idx + 1].start() if idx + 1 < len(markers) else min(len(tail), start + 400)
        entry = " ".join(tail[start:end].split())
        # Отсекаем хвост с датой поступления статьи в редакцию
        entry = re.split(r"\b(?:Поступило|Московский|Институт|E-mail)\b", entry)[0].strip(" .,;")
        if len(entry) > 10:
            bib[num] = entry
    return bib

def build_vocabulary(facts_dir: str) -> dict:
    """Собирает общий словарь русских понятий по всему корпусу."""
    global VOCAB_VECTORS, VOCAB_IRIS
    vocab = {}
    names = {}

    for tool_name in ("extract_definitions", "extract_metadata"):
        tdir = os.path.join(facts_dir, tool_name)
        if not os.path.isdir(tdir):
            continue
        for fname in os.listdir(tdir):
            if not fname.endswith(".json"):
                continue
            with open(os.path.join(tdir, fname), encoding="utf-8") as f:
                data = json.load(f)
            for r in data.get("relations", []):
                if r.get("pred") == "scilibreco:hasName":
                    names[r["subj"]] = r["obj"]
            for r in data.get("relations", []):
                pred = r.get("pred")
                obj = r.get("obj", "")
                if pred == "scilibreco:hasNormalizedName" and obj not in STOP_CONCEPTS:
                    iri = r["subj"]
                    orig = names.get(iri, obj)
                    if re.search(r"[А-Яа-яЁё]", orig):
                        vocab[obj] = (iri, orig.lower())
                elif pred == "scilibreco:hasName" and "/keyword/" in r.get("subj", ""):
                    if re.search(r"[А-Яа-яЁё]", obj):
                        key = cached_norm(obj)
                        if key and key not in STOP_CONCEPTS:
                            vocab.setdefault(key, (concept_iri(obj), obj.lower()))

    CORPUS_VOCAB.clear()
    CORPUS_VOCAB.update(vocab)

    if vocab:
        enc = get_sentence_model("intfloat/multilingual-e5-base")
        items = list(vocab.values())
        VOCAB_IRIS = [iri for iri, _ in items]
        VOCAB_VECTORS = enc.encode(["passage: " + name for _, name in items], normalize_embeddings=True)

    return vocab

@tool(
    name="extract_concepts",
    module="m09",
    requires=("extract_metadata", "extract_definitions"),
    produces=("moc:mentionsConcept", "moc:mentions", "moc:MathematicalStatement", "scilibreco:hasConcept"),
    author="Попов А. П.",
)
def extract_concepts(doc: Doc, ctx: Context) -> Facts:
    facts = Facts("extract_concepts", doc.doc_id)
    bib_map = _parse_bibliography(doc.text)

    vocab = dict(CORPUS_VOCAB)
    local_names = {}
    for up in ("extract_definitions", "extract_metadata"):
        for r in ctx.facts(up).relations:
            if r.pred == "scilibreco:hasName":
                local_names[r.subj] = r.obj
    for up in ("extract_definitions", "extract_metadata"):
        for r in ctx.facts(up).relations:
            if r.pred == "scilibreco:hasNormalizedName" and r.obj not in STOP_CONCEPTS:
                orig = local_names.get(r.subj, r.obj)
                if re.search(r"[А-Яа-яЁё]", orig):
                    vocab[r.obj] = (r.subj, orig.lower())
    for r in ctx.facts("extract_metadata").relations:
        if r.pred == "scilibreco:hasName" and "/keyword/" in r.subj and re.search(r"[А-Яа-яЁё]", r.obj):
            key = cached_norm(r.obj)
            if key and key not in STOP_CONCEPTS:
                vocab.setdefault(key, (concept_iri(r.obj), r.obj.lower()))

    iri_to_ru = {iri: orig for _, (iri, orig) in vocab.items()}
    maxlen = max((len(k.split()) for k in vocab), default=0)
    freq = Counter()
    enc = get_sentence_model("intfloat/multilingual-e5-base") if VOCAB_VECTORS is not None else None

    para_found: list[set[tuple[str, str, float]]] = []
    batch_candidates: list[str] = []
    batch_para_idx: list[int] = []

    for i, p in enumerate(doc.paragraphs):
        t = doc.text[p.start:p.end]
        found = set()
        para_cands = []

        if vocab:
            words = WORD.findall(t)
            for n in range(1, min(4, maxlen) + 1):
                for k in range(len(words) - n + 1):
                    phrase = " ".join(words[k:k + n])
                    key = cached_norm(phrase)
                    if key in vocab:
                        iri, _ = vocab[key]
                        iri_to_ru.setdefault(iri, phrase.lower())
                        found.add((iri, "rule", 0.85))
                    elif n in (2, 3) and len(phrase) > 14:
                        para_cands.append(phrase)

        for c in para_cands[:3]:
            batch_candidates.append("query: " + c)
            batch_para_idx.append(i)

        para_found.append(found)

        for m in NAMED_RU.finditer(t):
            base_name = " ".join((m.group(2) + " " + m.group(3)).split())
            if {w.lower() for w in WORD.findall(base_name)} & BAD_NAMED:
                continue
            ref_before = m.group(1).strip() if m.group(1) else ""
            ref_after = m.group(4).strip() if m.group(4) else ""
            ref = ref_after or ref_before
            expl = " ".join(m.group(5).split()) if m.group(5) else ""

            s = statement_iri(base_name + ref + expl[:20])
            facts.add(s, "rdf:type", "moc:MathematicalStatement")
            facts.add(s, "rdfs:label", base_name, literal=True)
            if expl:
                facts.add(s, "rdfs:comment", f"Пояснение: {expl}", literal=True)
            elif ref:
                nums = re.findall(r"\d+", ref)
                sources = [f"[{n}] {bib_map[n]}" for n in nums if n in bib_map]
                if sources:
                    facts.add(s, "rdfs:comment", f"Источник {ref}: {'; '.join(sources)}", literal=True)
                else:
                    facts.add(s, "rdfs:comment", f"Источник {ref}", literal=True)
            facts.add(paragraph_id(i), "moc:mentions", s, start=p.start + m.start(), end=p.start + m.end(), confidence=0.85)

    if enc is not None and batch_candidates:
        cand_emb = enc.encode(batch_candidates, batch_size=64, normalize_embeddings=True)
        sims = cand_emb @ VOCAB_VECTORS.T
        best_js = np.argmax(sims, axis=1)
        best_scores = sims[np.arange(len(sims)), best_js]
        for idx, (j, score) in enumerate(zip(best_js, best_scores)):
            if score >= 0.88:
                para_found[batch_para_idx[idx]].add((VOCAB_IRIS[int(j)], "model", round(float(score), 2)))

    for i, found in enumerate(para_found):
        for c, method, conf in found:
            facts.add(paragraph_id(i), "moc:mentionsConcept", c, method=method, confidence=conf)
            freq[c] += 1

    for c, _ in freq.most_common(8):
        if c in iri_to_ru:
            facts.add(doc.iri, "scilibreco:hasConcept", c, confidence=0.85)
            facts.add(c, "rdfs:label", iri_to_ru[c], literal=True)

    return facts
