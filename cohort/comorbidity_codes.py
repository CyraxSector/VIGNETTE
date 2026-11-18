"""
Comorbidity and frailty scores from diagnosis codes.
"""
import csv


def rng(lo, hi):
    # Inclusive code range as prefixes: 3-character endpoints give whole categories; 4-character endpoints give
    # subcodes of the end categories and every whole category in between (e.g. 174.0-195.8)
    def cat(c):
        return c[0], int(c[1:3]) if c[0].isalpha() else int(c[:3])

    def fmt(head, n):
        return f'{head}{n:02d}' if head.isalpha() else f'{n:03d}'

    if len(lo) != len(hi) or len(lo) not in (3, 4):
        raise ValueError(f'bad range {lo}-{hi}')
    head = lo[0] if lo[0].isalpha() else ''
    (_, a), (_, b) = cat(lo), cat(hi)
    if len(lo) == 3:
        return [fmt(head, n) for n in range(a, b + 1)]
    if a == b:
        return [lo[:3] + str(d) for d in range(int(lo[3]), int(hi[3]) + 1)]
    return ([lo[:3] + str(d) for d in range(int(lo[3]), 10)] + [fmt(head, n) for n in range(a + 1, b)] +
            [hi[:3] + str(d) for d in range(0, int(hi[3]) + 1)])


def codes(*parts):
    out = []
    for p in parts:
        out += rng(*p.split('-')) if '-' in p else [p]
    return tuple(out)


def diabetes10(digits):
    return codes(*[f'E1{t}{d}' for t in range(4) for d in digits])


CHARLSON = {
    'icd9': {
        'mi': codes('410', '412'),
        'chf': codes('39891', '40201', '40211', '40291', '40401', '40403', '40411', '40413', '40491', '40493',
                     '4254-4259', '428'),
        'pvd': codes('0930', '4373', '440', '441', '4431-4439', '4471', '5571', '5579', 'V434'),
        'cevd': codes('36234', '430-438'),
        'dementia': codes('290', '2941', '3312'),
        'cpd': codes('4168', '4169', '490-505', '5064', '5081', '5088'),
        'rheumd': codes('4465', '7100-7104', '7140-7142', '7148', '725'),
        'pud': codes('531-534'),
        'mld': codes('07022', '07023', '07032', '07033', '07044', '07054', '0706', '0709', '570', '571', '5733',
                     '5734', '5738', '5739', 'V427'),
        'diab': codes('2500-2503', '2508', '2509'),
        'diabwc': codes('2504-2507'),
        'hp': codes('3341', '342', '343', '3440-3446', '3449'),
        'rend': codes('40301', '40311', '40391', '40402', '40403', '40412', '40413', '40492', '40493', '582',
                      '5830-5837', '585', '586', '5880', 'V420', 'V451', 'V56'),
        'canc': codes('140-172', '1740-1958', '200-208', '2386'),
        'msld': codes('4560-4562', '5722-5728'),
        'metacanc': codes('196-199'),
        'aids': codes('042-044'),
    },
    'icd10': {
        'mi': codes('I21', 'I22', 'I252'),
        'chf': codes('I099', 'I110', 'I130', 'I132', 'I255', 'I420', 'I425-I429', 'I43', 'I50', 'P290'),
        'pvd': codes('I70', 'I71', 'I731', 'I738', 'I739', 'I771', 'I790', 'I792', 'K551', 'K558', 'K559', 'Z958',
                     'Z959'),
        'cevd': codes('G45', 'G46', 'H340', 'I60-I69'),
        'dementia': codes('F00-F03', 'F051', 'G30', 'G311'),
        'cpd': codes('I278', 'I279', 'J40-J47', 'J60-J67', 'J684', 'J701', 'J703'),
        'rheumd': codes('M05', 'M06', 'M315', 'M32-M34', 'M351', 'M353', 'M360'),
        'pud': codes('K25-K28'),
        'mld': codes('B18', 'K700-K703', 'K709', 'K713-K715', 'K717', 'K73', 'K74', 'K760', 'K762-K764', 'K768',
                     'K769', 'Z944'),
        'diab': diabetes10('01689'),
        'diabwc': diabetes10('23457'),
        'hp': codes('G041', 'G114', 'G801', 'G802', 'G81', 'G82', 'G830-G834', 'G839'),
        'rend': codes('I120', 'I131', 'N032-N037', 'N052-N057', 'N18', 'N19', 'N250', 'Z490-Z492', 'Z940',
                      'Z992'),
        'canc': codes('C00-C26', 'C30-C34', 'C37-C41', 'C43', 'C45-C58', 'C60-C76', 'C81-C85', 'C88', 'C90-C97'),
        'msld': codes('I850', 'I859', 'I864', 'I982', 'K704', 'K711', 'K721', 'K729', 'K765-K767'),
        'metacanc': codes('C77-C80'),
        'aids': codes('B20-B22', 'B24'),
    },
}
# Quan et al. (2011); conditions with weight 0 still count as present
CHARLSON_WEIGHTS = {'mi': 0, 'chf': 2, 'pvd': 0, 'cevd': 0, 'dementia': 2, 'cpd': 1, 'rheumd': 1, 'pud': 0, 'mld': 2,
                    'diab': 0, 'diabwc': 1, 'hp': 2, 'rend': 1, 'canc': 2, 'msld': 4, 'metacanc': 6, 'aids': 4}
# (milder, more severe): the milder condition is not counted when the more severe one is present
CHARLSON_HIERARCHY = [('mld', 'msld'), ('diab', 'diabwc'), ('canc', 'metacanc')]

ELIXHAUSER = {
    'icd9': {
        'chf': codes('39891', '40201', '40211', '40291', '40401', '40403', '40411', '40413', '40491', '40493',
                     '4254-4259', '428'),
        'carit': codes('4260', '42613', '4267', '4269', '42610', '42612', '4270-4274', '4276-4279', '7850', '99601',
                       '99604', 'V450', 'V533'),
        'valv': codes('0932', '394-397', '424', '7463-7466', 'V422', 'V433'),
        'pcd': codes('4150', '4151', '416', '4170', '4178', '4179'),
        'pvd': codes('0930', '4373', '440', '441', '4431-4439', '4471', '5571', '5579', 'V434'),
        'hypunc': codes('401'),
        'hypc': codes('402-405'),
        'para': codes('3341', '342', '343', '3440-3446', '3449'),
        'ond': codes('3319', '3320', '3321', '3334', '3335', '33392', '334-335', '3362', '340', '341', '345',
                     '3481', '3483', '7803', '7843'),
        'cpd': codes('4168', '4169', '490-505', '5064', '5081', '5088'),
        'diabunc': codes('2500-2503'),
        'diabc': codes('2504-2509'),
        'hypothy': codes('2409', '243', '244', '2461', '2468'),
        'rf': codes('40301', '40311', '40391', '40402', '40403', '40412', '40413', '40492', '40493', '585', '586',
                    '5880', 'V420', 'V451', 'V56'),
        'ld': codes('07022', '07023', '07032', '07033', '07044', '07054', '0706', '0709', '4560-4562', '570',
                    '571', '5722-5728', '5733', '5734', '5738', '5739', 'V427'),
        'pud': codes('5317', '5319', '5327', '5329', '5337', '5339', '5347', '5349'),
        'aids': codes('042-044'),
        'lymph': codes('200-202', '2030', '2386'),
        'metacanc': codes('196-199'),
        'solidtum': codes('140-172', '174-195'),
        'rheumd': codes('446', '7010', '7100-7104', '7108', '7109', '7112', '714', '7193', '720', '725', '7285',
                        '72889', '72930'),
        'coag': codes('286', '2871', '2873-2875'),
        'obes': codes('2780'),
        'wloss': codes('260-263', '7832', '7994'),
        'fed': codes('2536', '276'),
        'blane': codes('2800'),
        'dane': codes('2801-2809', '281'),
        'alcohol': codes('2652', '2911-2913', '2915-2919', '3030', '3039', '3050', '3575', '4255', '5353', '5710-5713',
                         '980', 'V113'),
        'drug': codes('292', '304', '3052-3059', 'V6542'),
        'psycho': codes('2938', '295', '29604', '29614', '29644', '29654', '297', '298'),
        'depre': codes('2962', '2963', '2965', '3004', '309', '311'),
    },
    'icd10': {
        'chf': codes('I099', 'I110', 'I130', 'I132', 'I255', 'I420', 'I425-I429', 'I43', 'I50', 'P290'),
        'carit': codes('I441-I443', 'I456', 'I459', 'I47-I49', 'R000', 'R001', 'R008', 'T821', 'Z450', 'Z950'),
        'valv': codes('A520', 'I05-I08', 'I091', 'I098', 'I34-I39', 'Q230-Q233', 'Z952-Z954'),
        'pcd': codes('I26', 'I27', 'I280', 'I288', 'I289'),
        'pvd': codes('I70', 'I71', 'I731', 'I738', 'I739', 'I771', 'I790', 'I792', 'K551', 'K558', 'K559', 'Z958',
                     'Z959'),
        'hypunc': codes('I10'),
        'hypc': codes('I11-I13', 'I15'),
        'para': codes('G041', 'G114', 'G801', 'G802', 'G81', 'G82', 'G830-G834', 'G839'),
        'ond': codes('G10-G13', 'G20-G22', 'G254', 'G255', 'G312', 'G318', 'G319', 'G32', 'G35-G37', 'G40', 'G41',
                     'G931', 'G934', 'R470', 'R56'),
        'cpd': codes('I278', 'I279', 'J40-J47', 'J60-J67', 'J684', 'J701', 'J703'),
        'diabunc': diabetes10('019'),
        'diabc': diabetes10('2345678'),
        'hypothy': codes('E00-E03', 'E890'),
        'rf': codes('I120', 'I131', 'N18', 'N19', 'N250', 'Z490-Z492', 'Z940', 'Z992'),
        'ld': codes('B18', 'I85', 'I864', 'I982', 'K70', 'K711', 'K713-K715', 'K717', 'K72-K74', 'K760',
                    'K762-K769', 'Z944'),
        'pud': codes('K257', 'K259', 'K267', 'K269', 'K277', 'K279', 'K287', 'K289'),
        'aids': codes('B20-B22', 'B24'),
        'lymph': codes('C81-C85', 'C88', 'C96', 'C900', 'C902'),
        'metacanc': codes('C77-C80'),
        'solidtum': codes('C00-C26', 'C30-C34', 'C37-C41', 'C43', 'C45-C58', 'C60-C76', 'C97'),
        'rheumd': codes('L940', 'L941', 'L943', 'M05', 'M06', 'M08', 'M120', 'M123', 'M30', 'M310-M313',
                        'M32-M35', 'M45', 'M461', 'M468', 'M469'),
        'coag': codes('D65-D68', 'D691', 'D693-D696'),
        'obes': codes('E66'),
        'wloss': codes('E40-E46', 'R634', 'R64'),
        'fed': codes('E222', 'E86', 'E87'),
        'blane': codes('D500'),
        'dane': codes('D508', 'D509', 'D51-D53'),
        'alcohol': codes('F10', 'E52', 'G621', 'I426', 'K292', 'K700', 'K703', 'K709', 'T51', 'Z502', 'Z714',
                         'Z721'),
        'drug': codes('F11-F16', 'F18', 'F19', 'Z715', 'Z722'),
        'psycho': codes('F20', 'F22-F25', 'F28', 'F29', 'F302', 'F312', 'F315'),
        'depre': codes('F204', 'F313-F315', 'F32', 'F33', 'F341', 'F412', 'F432'),
    },
}
# van Walraven et al. (2009); hypertension uncomplicated and complicated together have weight 0
ELIXHAUSER_WEIGHTS = {'chf': 7, 'carit': 5, 'valv': -1, 'pcd': 4, 'pvd': 2, 'hypunc': 0, 'hypc': 0, 'para': 7,
                      'ond': 6, 'cpd': 3, 'diabunc': 0, 'diabc': 0, 'hypothy': 0, 'rf': 5, 'ld': 11, 'pud': 0,
                      'aids': 0, 'lymph': 9, 'metacanc': 12, 'solidtum': 4, 'rheumd': 0, 'coag': 3, 'obes': -4,
                      'wloss': 6, 'fed': 5, 'blane': -2, 'dane': -2, 'alcohol': 0, 'drug': -7, 'psycho': 0,
                      'depre': -3}
ELIXHAUSER_HIERARCHY = [('diabunc', 'diabc'), ('solidtum', 'metacanc'), ('hypunc', 'hypc')]

# Every patient in the cohort has dementia, so it carries no information (spec 0.14)
DEMENTIA = {'charlson': {'dementia'}, 'hfrs': {'F00', 'F01', 'F03', 'G30', 'G31'}}


def normalise(code):
    return code.strip().upper().replace('.', '')


def conditions(dx, mapping):
    # dx: iterable of (icd_version, code) with version 9 or 10
    found = set()
    for version, code in dx:
        code = normalise(code)
        for name, prefixes in mapping[f'icd{int(version)}'].items():
            if code.startswith(prefixes):
                found.add(name)
    return found


def score(found, weights, hierarchy, exclude=()):
    found = set(found) - set(exclude)
    for mild, severe in hierarchy:
        if severe in found:
            found.discard(mild)
    return sum(weights[c] for c in found)


def charlson(dx):
    return score(conditions(dx, CHARLSON), CHARLSON_WEIGHTS, CHARLSON_HIERARCHY, DEMENTIA['charlson'])


def elixhauser(dx):
    return score(conditions(dx, ELIXHAUSER), ELIXHAUSER_WEIGHTS, ELIXHAUSER_HIERARCHY)


def hfrs_points(path):
    with open(path) as f:
        return {r['icd10_category']: float(r['points']) for r in csv.DictReader(f)
                if r['icd10_category'] not in DEMENTIA['hfrs']}


def hfrs(icd10_codes, points):
    # Each ICD-10 category counts once
    return round(sum(points.get(c, 0.0) for c in {normalise(c)[:3] for c in icd10_codes}), 1)
