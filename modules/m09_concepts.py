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

# --------------------------------------------------------------------------
# Именованные результаты: «теорема Чернова», «неравенства Бернштейна», ...
# Исправления относительно прежней версии:
#  * имя не «съедает» тире перед пояснением (тире внутри имени только без
#    пробелов: «Блума–Грэма»), поэтому «теорема Чернова — это ...» даёт пояснение;
#  * ключевое слово ищется и с заглавной буквы («Теорема Лагранжа — ...»);
#  * «это» после тире пропускается.
# --------------------------------------------------------------------------
NAME = r"[А-ЯЁ][а-яё]+(?:[–—-][А-ЯЁ][а-яё]+|\s+и\s+[А-ЯЁ][а-яё]+)*"
NAMED_RU = re.compile(
    r"(?:(\[[^\]]{1,25}\])[^.]{0,40}?)?"
    r"\b([Тт]еорем[аеуыой]*|[Лл]емм[аеуыой]*|[Нн]еравенств[оауе]?|[Фф]ормул[аеуыой]*|"
    r"[Уу]равнени[еяю]|[Пп]ринцип[аеу]?|[Гг]ипотез[аеуыой]*|[Кк]ритери[йяю]|[Тт]ождеств[оау]?)\s+"
    r"(" + NAME + r"(?:\s+" + NAME + r")?)"
    r"(?:(?:,\s*|\s+доказанн\w*\s+в\s+|\s+из\s+|\s+см\.\s*|\s*)(\[[^\]]{1,25}\]))?"
    r"(?:\s*[–—:-]\s*(?:это\s+)?([^.;\n]{10,160}))?"
)
WORD = re.compile(r"[А-Яа-яЁё]+")

# Общие слова, которые не считаются понятиями (сравниваются в нормализованном виде).
STOP_CONCEPTS = {
    "функция", "пространство", "множество", "уравнение", "задача", "теорема",
    "лемма", "метод", "система", "решение", "условие", "область", "точка",
    "значение", "свойство", "класс", "вид", "случай", "оператор", "число",
    "линейный", "простой", "широкий", "допустимый", "элемент", "базис",
    "рассмотрим", "пусть", "любой", "некоторый", "данный",
}

# Слова после «теорема X», которые именем быть не могут.
BAD_NAMED = {
    "решение", "доказательство", "замечание", "пример", "следствие", "введение",
    "пусть", "тогда", "если", "следовательно", "докажем", "заметим", "рассмотрим",
    "также", "для", "при", "здесь", "отсюда",
}

# Ключевое слово -> именительный падеж (чтобы «теореме Блума–Грэма» и «теорема Блума–Грэма» были одним узлом).
KEYWORD_CANON = (
    ("теорем", "теорема"), ("лемм", "лемма"), ("неравенств", "неравенство"), ("формул", "формула"),
    ("уравнени", "уравнение"), ("принцип", "принцип"), ("гипотез", "гипотеза"),
    ("критери", "критерий"), ("тождеств", "тождество"),
)

# --------------------------------------------------------------------------
# Контекст упоминания: предложение с теоремой + CONTEXT_SENTENCES предложений до и после.
# Нужен, чтобы глазами проверить, насколько точно модуль взял название, пояснение и ссылку.
# --------------------------------------------------------------------------
CONTEXT_SENTENCES = 1            # сколько предложений брать до и после
MAX_CONTEXTS_PER_STATEMENT = 3   # сколько разных контекстов хранить для одной теоремы
_MARK_L, _MARK_R = "\x01", "\x02"
_SENT_GAP = re.compile(r"[.!?…]+[)\]»”\"']*\s+")
_ABBR = {"см", "рис", "табл", "напр", "ср", "т", "е", "д", "п", "стр", "им", "пр"}


def _split_sentences(s: str) -> list[str]:
    """Делит текст на предложения: после . ! ? и пробела, если дальше заглавная буква;
    инициалы («А. Ю. Смолянов») и сокращения («см.», «т. е.») предложение не обрывают."""
    out, last = [], 0
    for m in _SENT_GAP.finditer(s):
        nxt = s[m.end():m.end() + 1]
        if not nxt or not (nxt.isupper() or nxt in "«“\""):
            continue
        prev = re.search(r"(\w+)[.!?…]+[)\]»”\"']*\s+$", s[max(0, m.start() - 20):m.end()])
        word = prev.group(1) if prev else ""
        if (len(word) == 1 and word.isupper()) or word.lower() in _ABBR:
            continue
        out.append(s[last:m.end()].strip())
        last = m.end()
    if s[last:].strip():
        out.append(s[last:].strip())
    return out


def _context(text: str, start: int, end: int, window: int = 1500) -> str:
    """Возвращает предложение, в котором найдено упоминание text[start:end], и по CONTEXT_SENTENCES
    предложений вокруг него. Само упоминание берётся в двойные квадратные скобки [[ ... ]].
    Переносы слов («отли-\\nчие») склеиваются, переводы строк заменяются пробелом."""
    lo, hi = max(0, start - window), min(len(text), end + window)
    raw = text[lo:start] + _MARK_L + text[start:end] + _MARK_R + text[end:hi]
    raw = re.sub(r"(?<=[а-яёa-z])-\s*\n\s*(?=[а-яёa-z])", "", raw)
    raw = " ".join(raw.split())
    sents = _split_sentences(raw)
    idx = next((k for k, s in enumerate(sents) if _MARK_L in s), None)
    if idx is None:
        return ""
    a, b = max(0, idx - CONTEXT_SENTENCES), min(len(sents), idx + CONTEXT_SENTENCES + 1)
    out = " ".join(sents[a:b])
    if a == 0 and lo > 0:                 # первое предложение окна могло быть обрезано
        out = "… " + out
    if b == len(sents) and hi < len(text):  # последнее — тоже
        out = out + " …"
    return out.replace(_MARK_L, "[[").replace(_MARK_R, "]]")


# Куда класть пометки к теореме. Проверка контракта (mathkg.check) пропускает только свойства из онтологии,
# поэтому rdfs:comment использовать нельзя. Тип пометки узнаётся по началу строки.
COMMENT_PRED = (
    ("Контекст", "scilibreco:usageNote"),
    ("Пояснение", "scilibreco:hasDescription"),
    ("Источник", "moc:citesBibliographicReference"),
)


def _comment_pred(text: str) -> str:
    return next((pred for start, pred in COMMENT_PRED if text.startswith(start)), "scilibreco:usageNote")


# Окончания, по которым одиночное слово считается прилагательным/падежной формой, а не понятием.
_ADJ_ENDINGS = ("ый", "ой", "ая", "яя", "ое", "ее", "ые", "ым", "им", "ом", "ыми", "ими")

MODEL_THRESHOLD = 0.92   # порог близости для поиска по смыслу (у e5 случайные пары дают ~0.8, поэтому порог высокий)

CORPUS_VOCAB: dict = {}
VOCAB_VECTORS = None
VOCAB_IRIS: list = []


@functools.lru_cache(maxsize=50000)
def cached_norm(phrase: str) -> str:
    return normalize_name(phrase)


@functools.lru_cache(maxsize=1)
def _stop_norm() -> frozenset:
    """Стоп-слова в том же виде, в каком нормализуются ключи словаря."""
    return frozenset(STOP_CONCEPTS) | frozenset(cached_norm(w) for w in STOP_CONCEPTS)


def _poor_concept(key: str, orig: str) -> bool:
    """True, если это не понятие: стоп-слово, короткий мусор или одиночное прилагательное."""
    if not key or key in _stop_norm():
        return True
    words = WORD.findall(orig)
    if not words:
        return True
    if re.search(r"(?<!\w)[А-Яа-яЁёA-Za-z]\.", orig):            # инициалы: «к. с. вишневецкий»
        return True
    if len(words) > 1 and any(len(w) == 1 for w in words):         # одиночная буква из формулы: «разложением x»
        return True
    if len(words) > 4:                                             # обрывок предложения, а не понятие
        return True
    if len(words) == 1:
        w = words[0].lower()
        if w in STOP_CONCEPTS or cached_norm(w) in _stop_norm():
            return True
        if len(w) >= 6 and w.endswith(_ADJ_ENDINGS):
            return True
    return False


def _add_vocab(vocab: dict, key: str, iri: str, orig: str, overwrite: bool = False) -> None:
    if not re.search(r"[А-Яа-яЁё]", orig) or _poor_concept(key, orig):
        return
    if overwrite:
        vocab[key] = (iri, orig.lower())
    else:
        vocab.setdefault(key, (iri, orig.lower()))


def _parse_bibliography(text: str) -> dict[str, str]:
    """Ищет нумерованные записи литературы в последней трети текста статьи."""
    tail = text[int(len(text) * 0.65):]
    bib: dict[str, str] = {}
    markers = list(re.finditer(r"\[(\d{1,3})\]", tail))
    for idx, m in enumerate(markers):
        num = m.group(1)
        start = m.end()
        end = markers[idx + 1].start() if idx + 1 < len(markers) else min(len(tail), start + 400)
        entry = " ".join(tail[start:end].split())
        # Отсекаем хвост с датой поступления статьи в редакцию
        entry = re.split(r"\b(?:Поступило|Московский|Институт|E-mail)\b", entry)[0].strip(" .,;")
        if len(entry) > 10:
            bib[num] = entry  # более поздние вхождения (сам список литературы) перезаписывают ссылки в тексте
    return bib


def build_vocabulary(facts_dir: str) -> dict:
    """Собирает общий словарь русских понятий по всему корпусу."""
    global VOCAB_VECTORS, VOCAB_IRIS
    vocab: dict = {}

    for tool_name in ("extract_definitions", "extract_metadata"):
        tdir = os.path.join(facts_dir, tool_name)
        if not os.path.isdir(tdir):
            continue
        for fname in os.listdir(tdir):
            if not fname.endswith(".json"):
                continue
            with open(os.path.join(tdir, fname), encoding="utf-8") as f:
                data = json.load(f)
            names = {r["subj"]: r["obj"] for r in data.get("relations", []) if r.get("pred") == "scilibreco:hasName"}
            for r in data.get("relations", []):
                pred = r.get("pred")
                obj = r.get("obj", "")
                if pred == "scilibreco:hasNormalizedName":
                    iri = r["subj"]
                    _add_vocab(vocab, obj, iri, names.get(iri, obj), overwrite=True)
                elif pred == "scilibreco:hasName" and "/keyword/" in r.get("subj", ""):
                    _add_vocab(vocab, cached_norm(obj), concept_iri(obj), obj)

    CORPUS_VOCAB.clear()
    CORPUS_VOCAB.update(vocab)

    if vocab:
        enc = get_sentence_model("intfloat/multilingual-e5-base")
        items = list(vocab.values())
        VOCAB_IRIS = [iri for iri, _ in items]
        VOCAB_VECTORS = enc.encode(["passage: " + name for _, name in items], normalize_embeddings=True)

    return vocab


def _ensure_vocab() -> None:
    """Если общий словарь ещё не собран, собирает его из папки facts (путь в переменной KG_FACTS_DIR).
    Так словарь строится в том же экземпляре модуля, который вызывает реестр инструментов."""
    d = os.environ.get("KG_FACTS_DIR")
    if d and not CORPUS_VOCAB and os.path.isdir(d):
        build_vocabulary(d)


@tool(
    name="extract_concepts",
    module="m09",
    requires=("extract_metadata", "extract_definitions"),
    produces=("moc:mentionsConcept", "moc:mentions", "moc:MathematicalStatement", "scilibreco:hasConcept"),
    author="Попов А. П.",
)
def extract_concepts(doc: Doc, ctx: Context) -> Facts:
    """Упоминания математических понятий в абзацах (по общему словарю корпуса, с поиском по смыслу)
    и именованные результаты («теорема Чернова»): с пояснением, со ссылкой на литературу или без них."""
    _ensure_vocab()
    facts = Facts("extract_concepts", doc.doc_id)
    bib_map = _parse_bibliography(doc.text)

    # --- словарь: общий по корпусу + локальный из модулей-зависимостей -----------------
    vocab = dict(CORPUS_VOCAB)
    local_names = {}
    for up in ("extract_definitions", "extract_metadata"):
        for r in ctx.facts(up).relations:
            if r.pred == "scilibreco:hasName":
                local_names[r.subj] = r.obj
    for up in ("extract_definitions", "extract_metadata"):
        for r in ctx.facts(up).relations:
            if r.pred == "scilibreco:hasNormalizedName":
                _add_vocab(vocab, r.obj, r.subj, local_names.get(r.subj, r.obj), overwrite=True)
    for r in ctx.facts("extract_metadata").relations:
        if r.pred == "scilibreco:hasName" and "/keyword/" in r.subj:
            _add_vocab(vocab, cached_norm(r.obj), concept_iri(r.obj), r.obj)

    iri_to_ru = {iri: orig for _, (iri, orig) in vocab.items()}
    # длина считается по названиям, а не по нормализованным ключам (они могут быть слагами без пробелов)
    maxlen = max((len(WORD.findall(orig)) for _, orig in vocab.values()), default=0)
    freq = Counter()
    enc = get_sentence_model("intfloat/multilingual-e5-base") if VOCAB_VECTORS is not None else None

    # Быстрый предфильтр кандидатов для нейросети: берём только словосочетания,
    # у которых есть слово с началом (5 букв), как у какого-либо слова словаря.
    stems = {w.lower()[:5] for _, orig in vocab.values() for w in WORD.findall(orig) if len(w) >= 5}

    para_found: list[set[tuple[str, str, float]]] = []
    batch_candidates: list[str] = []
    batch_para_idx: list[int] = []
    stmts: dict[str, dict] = {}   # IRI теоремы -> название, контексты, пояснения, источники

    for i, p in enumerate(doc.paragraphs):
        # \n -> пробел не меняет длину строки, поэтому позиции start/end остаются верными
        t = doc.text[p.start:p.end].replace("\n", " ")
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
                    elif n in (2, 3) and len(phrase) > 14 and any(w.lower()[:5] in stems for w in words[k:k + n]):
                        para_cands.append(phrase)

        for c in para_cands[:5]:
            batch_candidates.append("query: " + c)
            batch_para_idx.append(i)

        para_found.append(found)

        # --- именованные результаты ---------------------------------------------------
        for m in NAMED_RU.finditer(t):
            name_tokens = m.group(3).split()
            while name_tokens and name_tokens[-1].lower() in BAD_NAMED:
                name_tokens.pop()                      # «теорема Чернова Пусть» -> «теорема Чернова»
            if not name_tokens or name_tokens[0].lower() in BAD_NAMED:
                continue
            kw = m.group(2).lower()
            kw = next((canon for stem, canon in KEYWORD_CANON if kw.startswith(stem)), kw)
            base_name = " ".join([kw] + name_tokens)
            ref_before = m.group(1).strip() if m.group(1) else ""
            ref_after = m.group(4).strip() if m.group(4) else ""
            ref = ref_after or ref_before
            expl = " ".join(m.group(5).split()).strip(" ,;:-–—") if m.group(5) else ""
            if expl and len(WORD.findall(expl)) < 2:   # «формула Эйлера — 1 + ...» — это не пояснение
                expl = ""

            # IRI зависит только от нормализованного имени: одна теорема = один узел,
            # как бы она ни упоминалась (с пояснением, со ссылкой или без).
            s = statement_iri(cached_norm(base_name) or base_name)
            rec = stmts.setdefault(s, {"label": base_name, "ctx": [], "expl": [], "src": []})

            if expl and f"Пояснение: {expl}" not in rec["expl"]:
                rec["expl"].append(f"Пояснение: {expl}")
            if ref:
                nums = re.findall(r"\d+", ref)
                sources = [bib_map[n] for n in nums if n in bib_map]
                src = f"Источник {ref}: {'; '.join(sources)}" if sources else f"Источник {ref}"
                if src not in rec["src"]:
                    rec["src"].append(src)
            if len(rec["ctx"]) < MAX_CONTEXTS_PER_STATEMENT:
                ctx_text = _context(doc.text, p.start + m.start(), p.start + m.end())
                if ctx_text and ctx_text not in rec["ctx"]:
                    rec["ctx"].append(f"Контекст: {ctx_text}")

            facts.add(paragraph_id(i), "moc:mentions", s,
                      start=p.start + m.start(), end=p.start + m.end(), confidence=0.85)

    # --- именованные результаты: запись в граф -----------------------------------------
    # Порядок комментариев: контексты, затем пояснения, затем источники. Так «последний
    # комментарий» теоремы — это пояснение или источник, если они есть.
    for s, rec in stmts.items():
        facts.add(s, "rdf:type", "moc:MathematicalStatement")
        facts.add(s, "rdfs:label", rec["label"], literal=True)
        for c in rec["ctx"] + rec["expl"] + rec["src"]:
            facts.add(s, _comment_pred(c), c, literal=True)

    # --- поиск по смыслу ----------------------------------------------------------------
    if enc is not None and batch_candidates:
        cand_emb = enc.encode(batch_candidates, batch_size=64, normalize_embeddings=True)
        sims = cand_emb @ VOCAB_VECTORS.T
        best_js = np.argmax(sims, axis=1)
        best_scores = sims[np.arange(len(sims)), best_js]
        for idx, (j, score) in enumerate(zip(best_js, best_scores)):
            if score >= MODEL_THRESHOLD:
                para_found[batch_para_idx[idx]].add((VOCAB_IRIS[int(j)], "model", round(float(score), 2)))

    for i, found in enumerate(para_found):
        for c, method, conf in found:
            facts.add(paragraph_id(i), "moc:mentionsConcept", c, method=method, confidence=conf)
            freq[c] += 1.0 if method == "rule" else 0.5   # точное совпадение весит больше, чем «по смыслу»

    # --- главные понятия статьи (до 8 по частоте) ---------------------------------------
    for c, _ in freq.most_common(8):
        label = iri_to_ru.get(c)
        if not label or not re.search(r"[А-Яа-яЁё]", label):   # без латинских «слагов» вместо названий
            continue
        facts.add(doc.iri, "scilibreco:hasConcept", c, confidence=0.85)
        facts.add(c, "rdfs:label", label, literal=True)

    return facts
