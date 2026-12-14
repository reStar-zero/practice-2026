"""show_m09.py — вывод результатов модуля m09_concepts для проверяющего.

Запуск в блокноте общей части ПОСЛЕ run_corpus(..., redo=['extract_concepts']):

    from show_m09 import show
    show(FACTS)                  # понятия и теоремы по статьям + теоремы с контекстом
    show(FACTS, max_ctx=3)       # показать до 3 контекстов у каждой теоремы
"""
import glob, json, os, textwrap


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
            elif r['pred'] == 'rdfs:comment':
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

