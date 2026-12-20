"""show_m09.py — вывод результатов модуля m09_concepts для проверяющего.

Запуск в блокноте общей части ПОСЛЕ run_corpus(..., redo=['extract_concepts']):

    from show_m09 import show
    show(FACTS)                  # понятия и теоремы по статьям + теоремы с контекстом
    show(FACTS, max_ctx=3)       # показать до 3 контекстов у каждой теоремы

Сравнение понятий модуля с независимой моделью KeyBERT (нужен пакет keybert: !pip install keybert):

    from show_m09 import compare_keybert
    table = compare_keybert(BASE, FACTS)
    table
"""
import glob, json, os, re, textwrap

# свойства, в которых модуль хранит контекст, пояснение и источник (rdfs:comment оставлен для старых файлов)
COMMENT_PREDS = {'scilibreco:usageNote', 'scilibreco:hasDescription',
                 'moc:citesBibliographicReference', 'rdfs:comment'}


def show(FACTS, max_ctx=2):
    MAX_CTX_SHOWN = max_ctx
    # ---- читаем все статьи один раз ----
    articles = []
    for path in sorted(glob.glob(os.path.join(FACTS, 'extract_concepts', 'U*.json'))):
        with open(path, encoding='utf-8') as f:
            d = json.load(f)

        labels, comments = {}, {}
        for r in d['relations']:
            if r['pred'] == 'rdfs:label':
                labels[r['subj']] = r['obj']
            elif r['pred'] in COMMENT_PREDS:
                comments.setdefault(r['subj'], []).append(r['obj'])

        concepts = list(dict.fromkeys(
            labels[r['obj']] for r in d['relations']
            if r['pred'] == 'scilibreco:hasConcept' and r['obj'] in labels
        ))

        plain, cited, expl, with_ctx = {}, {}, {}, {}
        for s in dict.fromkeys(r['obj'] for r in d['relations'] if r['pred'] == 'moc:mentions'):
            name = labels.get(s, '')
            if not name:
                continue
            cs = comments.get(s, [])
            e = [c[len('Пояснение: '):] for c in cs if c.startswith('Пояснение:')]
            src = [c for c in cs if c.startswith('Источник')]
            ctxs = [c[len('Контекст: '):] for c in cs if c.startswith('Контекст:')]
            if e:
                expl[name] = e[0]
            if src:
                cited[name] = src[0]
            if not e and not src:
                plain[name] = 1
            if ctxs:
                with_ctx[name] = ctxs

        articles.append(dict(doc_id=d['doc_id'], concepts=concepts, plain=plain,
                             cited=cited, expl=expl, with_ctx=with_ctx))

    # ---- проход 1: понятия и теоремы по всем статьям (как раньше) ----
    for a in articles:
        print(f"================ {a['doc_id']} ================")
        print("  1. Понятия:", ", ".join(a['concepts']) if a['concepts'] else "—")
        print("  2. Теоремы без пояснений и ссылок:", ", ".join(a['plain']) if a['plain'] else "—")
        print("  3. Теоремы со ссылкой на литературу:")
        for n, c in (a['cited'].items() or [("—", "")]):
            print("     •", n, f"({c})" if c else "")
        print("  4. Теоремы с пояснением:")
        for n, e in (a['expl'].items() or [("—", "")]):
            print("     •", n, f"— {e}" if e else "")
        print()

    # ---- проход 2: только теоремы с контекстом, после всех статей ----
    print()
    print("################ Теоремы с контекстом (предложение до / с теоремой / после; теорема в [[ ]]) ################")
    print()
    for a in articles:
        print(f"================ {a['doc_id']} ================")
        if not a['with_ctx']:
            print("     —")
        for n, ctxs in a['with_ctx'].items():
            print("     •", n)
            for c in ctxs[:MAX_CTX_SHOWN]:
                print(textwrap.fill(c, width=115, initial_indent='         ↳ ', subsequent_indent='           '))
        print()



# ======================================================================================
#  Сравнение понятий модуля с KeyBERT
# ======================================================================================
_RU_STOP = ('и в во не что он на я с со как а то все она так его но да ты к у же вы за бы по только ее мне было '
            'вот от меня еще нет о из ему теперь когда даже ну ли если уже или ни быть был него до вас там потом '
            'себя ничего ей может они тут где есть надо ней для мы тебя их чем была сам чтоб без раз тоже себе под '
            'будет тогда кто этот того потому этого какой совсем ним здесь этом один мой тем чтобы нее сейчас были '
            'куда зачем всех при два об другой после над больше тот через эти нас про всего них какая много разве '
            'три эту моя свою этой перед том такой им более всегда между это также который которые которая которого '
            'пусть любой каждый такие такая имеем имеет можно будем например следует получаем').split()


def _stems(phrase):
    """Основы слов (первые 5 букв): «неравенство Бернштейна» и «неравенства Бернштейна» дают одно и то же."""
    return frozenset(w[:5] for w in re.findall(r'[а-яё]+', phrase.lower()) if len(w) > 2)


def _compare(mine, other):
    """совпало — наборы основ равны; частично — одна фраза целиком входит в другую."""
    A = {x: _stems(x) for x in mine if _stems(x)}
    B = {x: _stems(x) for x in other if _stems(x)}
    exact = partial = 0
    used = set()
    only_a = []
    for a, sa in A.items():
        hit = None
        for b, sb in B.items():
            if b in used:
                continue
            if sa == sb:
                hit = (b, 'exact'); break
            if (sa <= sb or sb <= sa) and hit is None:
                hit = (b, 'partial')
        if hit is None:
            only_a.append(a)
        else:
            used.add(hit[0])
            exact += hit[1] == 'exact'
            partial += hit[1] == 'partial'
    only_b = [b for b in B if b not in used]
    return exact, partial, only_a, only_b


def compare_keybert(BASE, FACTS, top_n=8, max_chars=6000, verbose=True):
    """Для каждой статьи выводит понятия модуля и KeyBERT и возвращает итоговую таблицу (pandas.DataFrame)."""
    import pandas as pd
    from keybert import KeyBERT
    from sentence_transformers import SentenceTransformer
    from mathkg.base import read_doc

    # Тот же энкодер, что в модуле: различается только алгоритм выбора фраз.
    kw_model = KeyBERT(model=SentenceTransformer('intfloat/multilingual-e5-base'))

    def keybert_concepts(text):
        kws = kw_model.extract_keywords(text[:max_chars], keyphrase_ngram_range=(1, 3), stop_words=_RU_STOP,
                                        use_mmr=True, diversity=0.5, top_n=top_n * 4)
        ok = []
        for k, _ in kws:
            if not re.search('[а-яё]', k):          # только русские фразы
                continue
            if re.search(r'[a-z0-9]', k):           # шапка журнала и буквы формул
                continue
            if 'заметки' in k or 'ключевые слова' in k:
                continue
            ok.append(k)
        return ok[:top_n]

    def my_concepts(doc_id):
        with open(os.path.join(FACTS, 'extract_concepts', doc_id + '.json'), encoding='utf-8') as f:
            d = json.load(f)
        labels = {r['subj']: r['obj'] for r in d['relations'] if r['pred'] == 'rdfs:label'}
        return list(dict.fromkeys(labels[r['obj']] for r in d['relations']
                                  if r['pred'] == 'scilibreco:hasConcept' and r['obj'] in labels))

    rows = []
    for path in sorted(glob.glob(os.path.join(FACTS, 'extract_concepts', 'U*.json'))):
        doc_id = os.path.basename(path)[:-5]
        mine = my_concepts(doc_id)
        kb = keybert_concepts(read_doc(BASE, doc_id).text)
        ex, pa, only_a, only_b = _compare(mine, kb)
        rows.append({'doc_id': doc_id, 'мой модуль': len(mine), 'KeyBERT': len(kb), 'совпало': ex,
                     'частично': pa, 'только мой': len(only_a), 'только KeyBERT': len(only_b)})
        if verbose:
            print(f'================ {doc_id} ================')
            print('  Мой модуль:', ', '.join(mine) or '—')
            print('  KeyBERT:   ', ', '.join(kb) or '—')

    table = pd.DataFrame(rows).set_index('doc_id')
    table.loc['сумма'] = table.sum()
    return table
