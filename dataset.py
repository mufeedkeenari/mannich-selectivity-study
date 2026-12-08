"""Curate two-component Mannich reaction measurements from a pinned release."""

from collections import Counter, defaultdict
import csv
import hashlib
import io
import math
from functools import lru_cache

from rdkit import Chem
from rdkit.Chem.MolStandardize import rdMolStandardize

CLASSES = {'urea_thiourea_guanidine_isothiourea', 'squaramide', 'phosphoric_acid'}
MOL = dict(electrophile='electrophile', nucleophile='nucleophile', catalyst='organocatalyst')
CATEGORIES = dict(axial='axial_configuration', catalyst_class='organocatalyst_class',
                  solvent='solvent', acid='acid_additive', base='base_additive',
                  additive='additive')
NUMBERS = dict(temperature_c='temperature', time_h='time',
               catalyst_mol_pct='organocatalyst_concentration(mol%)',
               acid_mol_pct='acid_additive_concentration(mol%)',
               base_mol_pct='base_additive_concentration(mol%)',
               additive_mol_pct='additive_concentration(mol%)',
               electrophile_to_nucleophile='electrophile/nucleophile',
               sieves='molecular_sieves')
FEATURES = [*MOL, *CATEGORIES, *NUMBERS]
SOURCE_SHA = '903dd5d69bfe6c3b6a93bbde344f4df3bd7186a9f775eae18c954ffb252fd4a7'


def sha(value):
    return hashlib.sha256(value).hexdigest()


@lru_cache(maxsize=None)
def canon(smiles):
    mol = Chem.MolFromSmiles(smiles.strip())
    if mol is None or mol.GetNumAtoms() == 0:
        raise ValueError('unreadable structure')
    return Chem.MolToSmiles(mol, isomericSmiles=True)


@lru_cache(maxsize=None)
def group_catalyst(smiles):
    """Keep salts and stereochemical variants of the same parent together."""
    mol = rdMolStandardize.ChargeParent(Chem.MolFromSmiles(smiles))
    Chem.RemoveStereochemistry(mol)
    return Chem.MolToSmiles(mol, isomericSmiles=False)


def number(raw):
    if not raw.strip():
        return ''
    value = float(raw)
    if not math.isfinite(value):
        raise ValueError('nonfinite condition')
    return format(value, '.12g')


def projection(raw):
    result = {key: canon(raw[value]) for key, value in MOL.items()}
    result.update({key: raw[value].strip() for key, value in CATEGORIES.items()})
    result.update({key: number(raw[value]) for key, value in NUMBERS.items()})
    if any(not result[key] for key in ('temperature_c', 'time_h', 'catalyst_mol_pct',
                                      'electrophile_to_nucleophile', 'sieves', 'solvent')):
        raise ValueError('missing core conditions')
    if result['axial'] not in {'R', 'S', 'none'}:
        raise ValueError('invalid axial flag')
    if float(result['time_h']) <= 0 or float(result['temperature_c']) <= -273.15:
        raise ValueError('unphysical condition')
    return result


def prepare(source):
    payload = source.read_bytes()
    if sha(payload) != SOURCE_SHA:
        raise ValueError("CSV checksum differs from the pinned ChemAgents release.")
    raw_rows = csv.DictReader(io.StringIO(payload.decode("utf-8-sig"), newline=""))
    by_key = defaultdict(list)
    counts = Counter()
    for ordinal, raw in enumerate(raw_rows, 1):
        counts['source'] += 1
        if raw['organocatalyst_class'] not in CLASSES or raw['two_or_three_components'] != '0':
            counts['outside_prespecified_scope'] += 1
            continue
        try:
            features = projection(raw)
            group = group_catalyst(features['catalyst'])
        except ValueError as ex:
            counts[str(ex)] += 1
            continue
        if not raw['ee'].strip():
            counts['unusable_target'] += 1
            continue
        ee = float(raw['ee'])
        if not 0 <= ee < 100:
            counts['unusable_target'] += 1
            continue
        key = tuple(features[k] for k in FEATURES)
        doi = raw['paper_doi'].strip().lower().removeprefix("https://doi.org/")
        if not doi:
            counts['missing_publication'] += 1
            continue
        by_key[key].append(dict(features, ee=ee, catalyst_parent=group, source_row=ordinal, publication=doi))
    retained = []
    for key, rows in by_key.items():
        if len(rows) != 1:
            counts['duplicate_input_rows_removed'] += len(rows)
            counts['repeated_input_keys_removed'] += 1
        else:
            retained.append(rows[0])
    return retained, dict(counts)


def balanced_folds(groups, salt):
    """Keep groups intact while balancing record counts across five folds."""
    groups = list(groups)
    sizes = Counter(groups)
    fold_sizes = [0] * 5
    allocation = {}
    for group in sorted(sizes, key=lambda g: (-sizes[g], sha(g.encode()))):
        preference = int(sha((salt + group).encode())[:8], 16) % 5
        fold = min(range(5), key=lambda i: (fold_sizes[i], (i - preference) % 5))
        allocation[group] = fold
        fold_sizes[fold] += sizes[group]
    return [allocation[group] for group in groups]
