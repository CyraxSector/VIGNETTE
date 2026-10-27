"""
Split MIMIC-IV-Note reports into sections by their template headers.
"""
import re
from collections import Counter

DISCHARGE_SECTIONS = {
    'chief_complaint': ['chief complaint'],
    'procedures': ['major surgical or invasive procedure'],
    'hpi': ['history of present illness'],
    'pmh': ['past medical history'],
    'social_history': ['social history'],
    'family_history': ['family history'],
    'physical_exam': ['physical exam', 'physical examination', 'admission physical exam',
                      'discharge physical exam'],
    'pertinent_results': ['pertinent results'],
    'hospital_course': ['brief hospital course', 'hospital course'],
    'meds_admission': ['medications on admission'],
    'meds_discharge': ['discharge medications'],
    'discharge_disposition': ['discharge disposition'],
    'discharge_diagnosis': ['discharge diagnosis', 'discharge diagnoses'],
    'discharge_condition': ['discharge condition'],
    'discharge_instructions': ['discharge instructions'],
    'followup': ['followup instructions', 'follow-up instructions'],
    'allergies': ['allergies'],
    'service': ['service'],
}

RADIOLOGY_SECTIONS = {
    'examination': ['examination', 'exam', 'type of examination'],
    'indication': ['indication', 'clinical indication', 'history', 'clinical history'],
    'technique': ['technique'],
    'comparison': ['comparison', 'comparisons'],
    'findings': ['findings'],
    'impression': ['impression', 'conclusion'],
}

HEADER = re.compile(r'^\s*([A-Za-z][A-Za-z /&()\-]{1,60}?)\s*:\s*(.*)$')


def _alias_map(sections):
    return {alias: name for name, aliases in sections.items() for alias in aliases}


def _norm(header):
    return ' '.join(header.lower().split())


def split_sections(text, sections=DISCHARGE_SECTIONS):
    aliases = _alias_map(sections)
    out = {}
    current, buf = 'preamble', []
    for line in (text or '').splitlines():
        m = HEADER.match(line)
        name = aliases.get(_norm(m.group(1))) if m else None
        if name is not None:
            out.setdefault(current, []).append('\n'.join(buf))
            current, buf = name, [m.group(2)] if m.group(2).strip() else []
        else:
            buf.append(line)
    out.setdefault(current, []).append('\n'.join(buf))
    return {k: '\n'.join(p for p in v if p.strip()).strip() for k, v in out.items()}


def to_long(notes, sections=DISCHARGE_SECTIONS, keep_preamble=False):
    rows = []
    for note_id, subject_id, hadm_id, text in notes:
        for section, body in split_sections(text, sections).items():
            if not body or (section == 'preamble' and not keep_preamble):
                continue
            rows.append((note_id, subject_id, hadm_id, section, body, len(body)))
    return rows


def header_stats(texts, sections=DISCHARGE_SECTIONS, min_notes=50):
    # Aggregate header frequencies: per-section coverage and frequent unrecognized headers.
    aliases = _alias_map(sections)
    coverage, unknown = Counter(), Counter()
    n = 0
    for text in texts:
        n += 1
        seen, seen_unknown = set(), set()
        for line in (text or '').splitlines():
            m = HEADER.match(line)
            if not m:
                continue
            h = _norm(m.group(1))
            if h in aliases:
                seen.add(aliases[h])
            else:
                seen_unknown.add(h)
        coverage.update(seen)
        unknown.update(seen_unknown)
    return {
        'n_notes': n,
        'coverage': {s: coverage[s] for s in sections},
        'frequent_unknown_headers': {h: c for h, c in unknown.most_common() if c >= min_notes},
    }
