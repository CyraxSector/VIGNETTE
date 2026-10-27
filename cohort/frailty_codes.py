'''
Frailty and goals-of-care diagnosis categories, defined on ICD-10 (codes without dots).
ICD-9 codes reach these categories through the CMS 2018 GEMs.
'''

# HFRS categories (Gilbert et al., 2018) that overlap the ADRD cohort definition
HFRS_EXCLUDE = {'F00', 'F01', 'F03', 'G30', 'G31'}
# HFRS categories whose ICD-9 equivalents already map to phecodes, so the token would only mark ICD-10 admissions
HFRS_EXCLUDE |= {'T83'}

# Falls as one category (HFRS Appendix 1 groups W00-W19); the GEMs split some ICD-9 falls across W categories
FALLS = [f'W{i:02d}' for i in range(20)]

GOALS_OF_CARE = {
    'Z66': 'dnr',
    'Z515': 'palliative',
}
