"""
Build an NDC -> RxNorm ingredient table from an RxNorm full release.
"""
import argparse
import os
from collections import defaultdict

import duckdb
import pandas as pd

# 11-digit NDC sources, in order of preference; NDDF and MMSL keep obsolete NDCs
NDC_SOURCES = ['RXNORM', 'NDDF', 'MMSL']
# Drug concept types ordered from packs down to ingredients
TTY_RANK = {'BPCK': 5, 'GPCK': 5, 'SBD': 4, 'SCD': 3, 'SCDC': 2, 'IN': 1}
RELAS = ['tradename_of', 'has_tradename', 'consists_of', 'constitutes', 'has_ingredient', 'ingredient_of',
         'contains', 'contained_in']
COLUMNS = {
    'RXNCONSO': ['RXCUI', 'LAT', 'TS', 'LUI', 'STT', 'SUI', 'ISPREF', 'RXAUI', 'SAUI', 'SCUI', 'SDUI', 'SAB', 'TTY',
                 'CODE', 'STR', 'SRL', 'SUPPRESS', 'CVF'],
    'RXNSAT': ['RXCUI', 'LUI', 'SUI', 'RXAUI', 'STYPE', 'CODE', 'ATUI', 'SATUI', 'ATN', 'SAB', 'ATV', 'SUPPRESS', 'CVF'],
    'RXNREL': ['RXCUI1', 'RXAUI1', 'STYPE1', 'REL', 'RXCUI2', 'RXAUI2', 'STYPE2', 'RELA', 'RUI', 'SRUI', 'SAB', 'SL',
               'RG', 'DIR', 'SUPPRESS', 'CVF'],
}


def rrf(rrf_dir, name):
    cols = ', '.join(f"'{c}': 'VARCHAR'" for c in COLUMNS[name] + ['_'])
    return (f"read_csv('{os.path.join(rrf_dir, name + '.RRF')}', delim='|', header=false, quote='', escape='', "
            f"null_padding=true, columns={{{cols}}})")


def ingredients(con):
    tty = dict(con.execute(f"""
        SELECT RXCUI, any_value(TTY) FROM conso WHERE TTY IN ({', '.join(f"'{t}'" for t in TTY_RANK)})
        GROUP BY 1""").fetchall())
    neighbours = defaultdict(set)
    for a, b in con.execute("SELECT RXCUI1, RXCUI2 FROM rel").fetchall():
        neighbours[a].add(b)
        neighbours[b].add(a)

    def walk(cui):
        # Follow relations only towards lower-ranked concept types until ingredients are reached
        found, stack, seen = set(), [cui], {cui}
        while stack:
            node = stack.pop()
            if tty.get(node) == 'IN':
                found.add(node)
                continue
            for nb in neighbours[node]:
                if nb not in seen and TTY_RANK.get(tty.get(nb), 99) < TTY_RANK.get(tty.get(node), 0):
                    seen.add(nb)
                    stack.append(nb)
        return found
    return walk


def main():
    home = os.path.expanduser('~/data/mimic')
    parser = argparse.ArgumentParser(description='NDC -> RxNorm ingredient table')
    parser.add_argument('--rrf_dir', type=str, default=f'{home}/maps/rxnorm/rrf')
    parser.add_argument('--out', type=str, default=f'{home}/maps/rxnorm_ndc_ingredients.csv')
    args = parser.parse_args()

    con = duckdb.connect()
    con.execute(f"""CREATE TABLE conso AS SELECT RXCUI, TTY, lower(STR) AS STR FROM {rrf(args.rrf_dir, 'RXNCONSO')}
                    WHERE SAB = 'RXNORM'""")
    con.execute(f"""CREATE TABLE rel AS SELECT RXCUI1, RXCUI2 FROM {rrf(args.rrf_dir, 'RXNREL')}
                    WHERE SAB = 'RXNORM' AND RELA IN ({', '.join(f"'{r}'" for r in RELAS)})""")
    order = ' '.join(f"WHEN '{s}' THEN {i}" for i, s in enumerate(NDC_SOURCES))
    ndc = con.execute(f"""
        SELECT ATV AS ndc, RXCUI AS rxcui, SAB AS source FROM {rrf(args.rrf_dir, 'RXNSAT')}
        WHERE ATN = 'NDC' AND SAB IN ({', '.join(f"'{s}'" for s in NDC_SOURCES)}) AND regexp_matches(ATV, '^[0-9]{{11}}$')
        QUALIFY dense_rank() OVER (PARTITION BY ATV ORDER BY CASE SAB {order} END) = 1""").df().drop_duplicates()

    walk = ingredients(con)
    names = dict(con.execute("SELECT RXCUI, STR FROM conso WHERE TTY = 'IN'").fetchall())
    cache = {c: sorted(names[i] for i in walk(c)) for c in ndc.rxcui.unique()}
    ndc['ingredients'] = ndc.rxcui.map(lambda c: ';'.join(cache[c]))
    # One row per NDC: union of ingredients over its concepts from the preferred source
    out = ndc[ndc.ingredients != ''].groupby('ndc').agg(
        ingredients=('ingredients', lambda s: ';'.join(sorted(set(';'.join(s).split(';'))))),
        source=('source', 'first')).reset_index()
    out.to_csv(args.out, index=False)
    print(f'NDCs: {ndc.ndc.nunique()}  with ingredients: {len(out)}  distinct ingredients: '
          f"{len(set(';'.join(out.ingredients).split(';')))}  by source: {out.source.value_counts().to_dict()}")


if __name__ == '__main__':
    main()
