"""
Knowledge edges between vocabulary tokens for the knowledge-edge GAT.
"""
import argparse
import collections
import itertools
import json
import os
import sys
import traceback

import duckdb
import numpy as np
import pandas as pd

CONSO = ['CUI', 'LAT', 'TS', 'LUI', 'STT', 'SUI', 'ISPREF', 'AUI', 'SAUI', 'SCUI', 'SDUI', 'SAB', 'TTY', 'CODE', 'STR',
         'SRL', 'SUPPRESS', 'CVF']
REL = ['CUI1', 'AUI1', 'STYPE1', 'REL', 'CUI2', 'AUI2', 'STYPE2', 'RELA', 'RUI', 'SRUI', 'SAB', 'SL', 'RG', 'DIR',
       'SUPPRESS', 'CVF']
MRCUI = ['CUI1', 'VER', 'REL', 'RELA', 'MAPREASON', 'CUI2', 'MAPIN']
MRMAP = ['MAPSETCUI', 'MAPSETSAB', 'MAPSUBSETID', 'MAPRANK', 'MAPID', 'MAPSID', 'FROMID', 'FROMSID', 'FROMEXPR',
         'FROMTYPE', 'FROMRULE', 'FROMRES', 'REL', 'RELA', 'TOID', 'TOSID', 'TOEXPR', 'TOTYPE', 'TORULE', 'TORES',
         'MAPRULE', 'MAPRES', 'MAPTYPE', 'MAPATN', 'MAPATV', 'CVF']
RX_TTY = ('IN', 'PIN', 'MIN')
EDGE_TYPES = ['phe-phe', 'note-note isa', 'note-note finding site', 'rx-phe', 'note-rx', 'note-phe']


def rrf(path, cols):
    # RRF rows end with '|', so there is one unnamed trailing column
    names = cols + ['_end']
    return f"read_csv('{path}', delim='|', header=false, all_varchar=true, quote='', names={names})"


def members(vocab, groups):
    # Merged tokens (identical training patients) take the edges of every token they stand for
    return {t: groups.get(t, [t]) for t in vocab}


def phecode_index(path):
    # ICD-10-CM code (no dot) and each of its prefixes -> integer phecodes, as in build_cohort.load_phecodes
    df = pd.read_csv(path, dtype=str, encoding_errors='replace').dropna(subset=['ICD', 'Flag', 'Phecode'])
    df = df[df.Flag.str.strip() == '10']
    df = df[pd.to_numeric(df.Phecode, errors='coerce') < 1000]
    exact, prefix = collections.defaultdict(set), collections.defaultdict(set)
    for icd, phe in zip(df.ICD.str.strip().str.upper().str.replace('.', '', regex=False),
                        df.Phecode.str.strip().str.split('.').str[0]):
        exact[icd].add(phe)
        for k in range(1, len(icd) + 1):
            prefix[icd[:k]].add(phe)
    return exact, prefix


def icd_to_phecodes(code, exact, prefix):
    # Exact code first; otherwise every phecode under the code (category headers, '?' placeholders for the 7th character)
    code = code.strip().upper().replace('.', '')
    if code.endswith('?'):
        return prefix.get(code.rstrip('?'), set())
    return exact.get(code) or prefix.get(code, set())


def isa_pairs(cuis, parents, transitive):
    # SNOMED CT is_a between two vocabulary concepts; transitive also links through concepts outside the vocabulary
    out = set()
    for c in cuis:
        seen, stack = set(), [c]
        while stack:
            for p in parents.get(stack.pop(), ()):
                if p not in seen:
                    seen.add(p)
                    if transitive:
                        stack.append(p)
        out |= {tuple(sorted((c, p))) for p in seen if p in cuis and p != c}
    return out


def shared_pairs(groups):
    return {tuple(sorted(p)) for g in groups.values() for p in itertools.combinations(sorted(g), 2)}


def phecode_categories(path):
    df = pd.read_csv(path, dtype=str)
    df['int'] = df.phecode.str.strip().str.split('.').str[0]
    return df.drop_duplicates('int').set_index('int').category.to_dict()


class Umls:
    def __init__(self, con, umls_dir, mrmap):
        self.con = con
        mrconso = rrf(f'{umls_dir}/MRCONSO.RRF', CONSO)
        con.execute(f"CREATE TABLE atoms AS SELECT DISTINCT CUI FROM {mrconso}")
        con.execute(f"""CREATE TABLE conso AS SELECT CUI, SAB, TTY, CODE, lower(STR) AS STR FROM {mrconso}
                        WHERE LAT = 'ENG' AND SAB IN ('SNOMEDCT_US', 'RXNORM', 'ICD10CM')""")
        con.execute(f"""CREATE TABLE rel AS SELECT CUI1, REL, CUI2, RELA, SAB FROM {rrf(f'{umls_dir}/MRREL.RRF', REL)}
                        WHERE SUPPRESS = 'N' AND ((SAB = 'SNOMEDCT_US' AND (REL = 'PAR' OR RELA = 'has_finding_site'))
                                                  OR (SAB = 'MED-RT' AND RELA = 'may_treat'))""")
        con.execute(f"CREATE TABLE mrcui AS SELECT CUI1, REL, CUI2 FROM {rrf(f'{umls_dir}/MRCUI.RRF', MRCUI)}")
        # The map set concept is named '<SNOMED CT version> to <ICD-10-CM version> Mappings'
        mapset = con.execute("""SELECT DISTINCT CUI, STR FROM conso WHERE SAB = 'SNOMEDCT_US' AND TTY = 'XM'
                                AND STR LIKE 'snomedct_us_% to icd10cm_% mappings'""").fetchall()
        if len(mapset) != 1:
            raise ValueError(f'expected one SNOMED CT to ICD-10-CM map set, found {len(mapset)}')
        self.mapset = mapset[0]
        con.execute(f"""CREATE TABLE snomed_icd AS SELECT DISTINCT FROMEXPR AS snomed, TOEXPR AS icd
                        FROM {rrf(mrmap, MRMAP)} WHERE MAPSETCUI = ? AND TOEXPR <> ''""", [self.mapset[0]])

    def current(self, cuis):
        # Concepts merged or retired since the note index was built -> their current concepts
        con = self.con
        con.execute("CREATE OR REPLACE TEMP TABLE q AS SELECT unnest(?) AS cui", [sorted(cuis)])
        present = {r[0] for r in con.execute("SELECT DISTINCT q.cui FROM q JOIN atoms ON atoms.CUI = q.cui").fetchall()}
        moved = con.execute("""SELECT q.cui, m.CUI2 FROM q JOIN mrcui m ON m.CUI1 = q.cui
                               WHERE m.CUI2 IS NOT NULL AND m.CUI2 <> ''""").fetchall()
        out = {c: {c} for c in cuis if c in present}
        for c, new in moved:
            if c not in present:
                out.setdefault(c, set()).add(new)
        return out, sorted(set(cuis) - set(out))

    def codes(self, cuis, sab, tty=None):
        self.con.execute("CREATE OR REPLACE TEMP TABLE q AS SELECT unnest(?) AS cui", [sorted(cuis)])
        where = f" AND TTY IN ({', '.join(repr(t) for t in tty)})" if tty else ''
        rows = self.con.execute(f"""SELECT DISTINCT conso.CUI, CODE, STR FROM q JOIN conso ON conso.CUI = q.cui
                                    WHERE SAB = ?{where}""", [sab]).fetchall()
        return rows

    def snomed_to_icd(self):
        out = collections.defaultdict(set)
        for s, i in self.con.execute("SELECT snomed, icd FROM snomed_icd").fetchall():
            out[s].add(i)
        return out

    def relations(self, sab, rela=None, rel=None):
        cond = 'RELA = ?' if rela else 'REL = ?'
        return self.con.execute(f"SELECT DISTINCT CUI1, CUI2 FROM rel WHERE SAB = ? AND {cond}",
                                [sab, rela or rel]).fetchall()


def rx_cuis(umls, rx_names, rx_groups):
    # rx tokens are lower-case RxNorm ingredient names; a prefix group (insulin) takes every ingredient it covers
    rows = umls.con.execute(f"""SELECT DISTINCT CUI, STR FROM conso WHERE SAB = 'RXNORM'
                                AND TTY IN ({', '.join(repr(t) for t in RX_TTY)})""").fetchall()
    out = collections.defaultdict(set)
    for cui, name in rows:
        for prefix, token in rx_groups.items():
            if name.startswith(prefix):
                name = token
        if name in rx_names:
            out[cui].add(name)
    return out


def build_edges(vocab, groups, umls, phecode_map, phecode_defs, rx_groups, isa='direct'):
    expand = members(vocab, groups)
    by_type = lambda p: {m[len(p):]: t for t in vocab for m in expand[t] if m.startswith(p)}
    phe, note, rx = by_type('phe:'), by_type('note:'), by_type('rx:')
    exact, prefix = phecode_index(phecode_map)
    info = {}

    current, missing = umls.current(set(note))
    info['note concepts'] = len(note)
    info['note concepts replaced by MRCUI'] = sum(1 for c, s in current.items() if s != {c})
    info['note concepts not in this release'] = missing
    cui_note = collections.defaultdict(set)
    for c, new in current.items():
        for n in new:
            cui_note[n].add(c)
    snomed = collections.defaultdict(set)
    for cui, code, _ in umls.codes(set(cui_note), 'SNOMEDCT_US'):
        snomed[cui].add(code)
    info['note concepts with a SNOMED CT code'] = len({c for cui in snomed for c in cui_note[cui]})

    pairs = {e: set() for e in EDGE_TYPES}
    # Phecodes in the same category
    cats = phecode_categories(phecode_defs)
    by_cat = collections.defaultdict(set)
    for p in phe:
        if p in cats:
            by_cat[cats[p]].add(p)
    pairs['phe-phe'] = {(f'phe:{a}', f'phe:{b}') for a, b in shared_pairs(by_cat)}

    # Note concepts: is_a and shared finding site (no body structures are in the vocabulary)
    parents, site = collections.defaultdict(set), collections.defaultdict(set)
    for child, parent in umls.relations('SNOMEDCT_US', rel='PAR'):
        parents[child].add(parent)
    for structure, finding in umls.relations('SNOMEDCT_US', rela='has_finding_site'):
        if finding in cui_note:
            site[structure].add(finding)
    cur = set(cui_note)
    for kind, found in [('note-note isa', isa_pairs(cur, parents, isa == 'transitive')),
                        ('note-note finding site', shared_pairs(site))]:
        pairs[kind] = {(f'note:{a}', f'note:{b}') for x, y in found for a in cui_note[x] for b in cui_note[y]}

    # Drug-indication (MED-RT may_treat: CUI2 may treat CUI1); disease concepts via ICD-10-CM or the SNOMED CT map
    s2i = umls.snomed_to_icd()
    drugs = rx_cuis(umls, set(rx), rx_groups)
    treat = umls.relations('MED-RT', rela='may_treat')
    diseases = {d for d, _ in treat}
    icd = collections.defaultdict(set)
    for cui, code, _ in umls.codes(diseases, 'ICD10CM'):
        icd[cui].add(code)
    for cui, code, _ in umls.codes(diseases, 'SNOMEDCT_US'):
        icd[cui] |= s2i.get(code, set())
    disease_phe = {d: {p for c in icd[d] for p in icd_to_phecodes(c, exact, prefix) if p in phe} for d in diseases}
    pairs['rx-phe'] = {(f'rx:{r}', f'phe:{p}') for d, drug in treat for r in drugs.get(drug, ())
                       for p in disease_phe[d]}

    # A note concept that is itself an RxNorm ingredient
    pairs['note-rx'] = {(f'note:{n}', f'rx:{r}') for cui in cur & set(drugs) for n in cui_note[cui] for r in drugs[cui]}

    # Note concept -> SNOMED CT -> ICD-10-CM (NLM map) -> phecode
    pairs['note-phe'] = {(f'note:{n}', f'phe:{p}') for cui in cur for n in cui_note[cui]
                         for code in snomed[cui] for i in s2i.get(code, ()) for p in icd_to_phecodes(i, exact, prefix)
                         if p in phe}

    # Member tokens -> vocabulary tokens
    index = {t: i for i, t in enumerate(vocab)}
    owner = {m: t for t in vocab for m in expand[t]}
    adj = np.zeros((len(vocab), len(vocab)), bool)
    counts = {}
    for kind in EDGE_TYPES:
        edges = {tuple(sorted((index[owner[a]], index[owner[b]]))) for a, b in pairs[kind]}
        edges = {e for e in edges if e[0] != e[1]}
        counts[kind] = {'edges': len(edges), 'tokens': len({i for e in edges for i in e})}
        for i, j in edges:
            adj[i, j] = adj[j, i] = True
    kinds = collections.Counter(t.split(':')[0] for t in vocab)
    linked = collections.Counter(vocab[i].split(':')[0] for i in np.flatnonzero(adj.any(1)))
    info['edges by type'] = counts
    info['edges total'] = int(adj.sum() // 2)
    info['tokens with at least one edge'] = {k: f'{linked[k]}/{n}' for k, n in sorted(kinds.items())}
    deg = adj.sum(1)
    info['degree'] = {'median': float(np.median(deg)), 'max': int(deg.max()), 'max token': vocab[int(deg.argmax())]}
    info['isa'] = isa
    info['map set'] = ' '.join(umls.mapset)
    return adj, info


def main(argv=None):
    home = os.path.expanduser('~/data/mimic')
    parser = argparse.ArgumentParser(description='Knowledge edges for the knowledge-edge GAT (A2)')
    parser.add_argument('--build_dir', type=str, default=f'{home}/derived/vignette_abnlab_rx24_notes')
    parser.add_argument('--umls_dir', type=str, default=f'{home}/maps/umls_full', help='MRCONSO, MRREL, MRCUI')
    parser.add_argument('--mrmap', type=str, default=f'{home}/maps/umls_full/2026AB/META/MRMAP.RRF')
    parser.add_argument('--phecode_map', type=str, default=f'{home}/maps/Phecode_map_v1_2_icd9_icd10cm.csv')
    parser.add_argument('--phecode_defs', type=str, default=f'{home}/maps/phecode_definitions1.2.csv')
    parser.add_argument('--isa', choices=['transitive', 'direct'], default='direct')
    args = parser.parse_args(argv)
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from build_cohort import RX_GROUPS
    with open(f'{args.build_dir}/vocab.json') as f:
        vocab = json.load(f)
    groups = {}
    if os.path.exists(f'{args.build_dir}/vocab_groups.json'):
        with open(f'{args.build_dir}/vocab_groups.json') as f:
            groups = json.load(f)
    umls = Umls(duckdb.connect(), args.umls_dir, args.mrmap)
    adj, info = build_edges(vocab, groups, umls, args.phecode_map, args.phecode_defs, RX_GROUPS, args.isa)
    with open(f'{args.umls_dir}/MRSAB.RRF') as f:
        info['sources'] = sorted({r.split('|')[2] for r in f if r.split('|')[3] in
                                  ('SNOMEDCT_US', 'MED-RT', 'RXNORM', 'ICD10CM') and r.split('|')[21] == 'Y'})
    np.save(f'{args.build_dir}/knowledge.npy', adj)
    with open(f'{args.build_dir}/knowledge.json', 'w') as f:
        json.dump(info, f, indent=2)
    print(json.dumps(info, indent=2))


if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        tb = traceback.extract_tb(e.__traceback__)
        print('ERROR', type(e).__name__, ' '.join(f'{os.path.basename(f.filename)}:{f.lineno}' for f in tb[-3:]))
        sys.exit(1)
