'''
ADRD diagnosis codes for MIMIC-IV (icd_code is stored without dots).
'''

ICD10_ADRD = {
    'G30': 'alzheimer',
    'F00': 'alzheimer',
    'F01': 'vascular',
    'G3101': 'frontotemporal',
    'G3109': 'frontotemporal',
    'G311': 'senile_degeneration',
    'G3183': 'lewy_body',
    'F02': 'other_specified',
    'F03': 'unspecified',
}

ICD9_ADRD = {
    '3310': 'alzheimer',
    '29040': 'vascular',
    '29041': 'vascular',
    '29042': 'vascular',
    '29043': 'vascular',
    '33111': 'frontotemporal',
    '33119': 'frontotemporal',
    '3312': 'senile_degeneration',
    '33182': 'lewy_body',
    '29410': 'other_specified',
    '29411': 'other_specified',
    '2900': 'unspecified',
    '29010': 'unspecified',
    '29011': 'unspecified',
    '29012': 'unspecified',
    '29013': 'unspecified',
    '29020': 'unspecified',
    '29021': 'unspecified',
    '2903': 'unspecified',
    '29420': 'unspecified',
    '29421': 'unspecified',
}

SUBTYPES = ['alzheimer', 'vascular', 'frontotemporal', 'lewy_body',
            'senile_degeneration', 'other_specified', 'unspecified']

# Delirium (regex on codes without dots). ICD-9 has dementia-with-delirium combination codes; ICD-10-CM codes
# F05 next to the dementia code instead.
DELIRIUM = {
    9: r'^(2930|2931|29011|2903|29041|2910|29281)$',
    10: r'^(F05.*|F1[0-9][129][23]1)$',
}


def adrd_subtype(icd_code, icd_version):
    code = str(icd_code).strip().upper().replace('.', '')
    table = ICD10_ADRD if int(icd_version) == 10 else ICD9_ADRD
    matches = [p for p in table if code.startswith(p)]
    if not matches:
        return None
    return table[max(matches, key=len)]


def sql_rules():
    return [(10, p, s) for p, s in ICD10_ADRD.items()] + [(9, p, s) for p, s in ICD9_ADRD.items()]
