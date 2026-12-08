"""Catalyst transfer model using chiral molecular kernels and ridge regression."""

from functools import lru_cache

import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors, rdFingerprintGenerator

GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024, includeChirality=True)
DESCRIPTORS = [Descriptors.MolWt, Descriptors.MolLogP, Descriptors.TPSA,
               Descriptors.NumHDonors, Descriptors.NumHAcceptors,
               Descriptors.NumRotatableBonds, Descriptors.FractionCSP3,
               Descriptors.NumAromaticRings]
SCALES = {'temperature_c': 25., 'time_h': 1., 'catalyst_mol_pct': 10.,
          'acid_mol_pct': 10., 'base_mol_pct': 10., 'additive_mol_pct': 10.,
          'electrophile_to_nucleophile': .55, 'sieves': 1.}
CONDITIONS = ['solvent', 'acid', 'base', 'additive']


@lru_cache(maxsize=None)
def molecule(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError('invalid molecular structure')
    fingerprint = np.sqrt(GEN.GetCountFingerprintAsNumPy(mol).astype(float))
    values = [float(descriptor(mol)) for descriptor in DESCRIPTORS]
    return fingerprint, values


def squared_distance(values):
    norms = np.einsum('ij,ij->i', values, values)
    return np.maximum(norms[:, None] + norms[None, :] - 2 * (values @ values.T), 0)


def condition_matrix(rows):
    columns = []
    for name, scale in SCALES.items():
        raw = [row[name] for row in rows]
        numbers = [float(v) if v else 0. for v in raw]
        if name in ('time_h', 'electrophile_to_nucleophile'):
            numbers = np.log1p(numbers)
        columns.append(np.asarray(numbers) / scale)
        if name in ('acid_mol_pct', 'base_mol_pct', 'additive_mol_pct'):
            columns.append(np.asarray([v != '' for v in raw], dtype=float))
    return np.column_stack(columns)


def equal(rows, name):
    values = np.asarray([row[name] for row in rows])
    return (values[:, None] == values[None, :]).astype(float)


def chemical_matrix(rows, key, train_size):
    # Repeated structures have identical similarities. Expand the molecular
    # kernel to reaction rows only after evaluating each distinct structure.
    indices = {smiles: i for i, smiles in enumerate(dict.fromkeys(row[key] for row in rows))}
    row_index = np.array([indices[row[key]] for row in rows])
    fp, desc = zip(*(molecule(smiles) for smiles in indices))
    x = np.stack(fp)
    norm = np.einsum('ij,ij->i', x, x)
    dot = x @ x.T
    tanimoto = dot / np.maximum(norm[:, None] + norm[None, :] - dot, 1e-12)
    desc = np.asarray(desc, dtype=float)
    training_desc = desc[row_index[:train_size]]
    sigma = np.maximum(training_desc.std(axis=0), 1e-6)
    desc = (desc - training_desc.mean(axis=0)) / sigma
    dist = squared_distance(desc)
    kernel = .82 * tanimoto + .18 * np.exp(-dist / (2 * len(DESCRIPTORS)))
    return kernel[np.ix_(row_index, row_index)]


def kernels(rows, train_size):
    electrophile, nucleophile, catalyst = [chemical_matrix(rows, k, train_size) for k in
                                          ('electrophile', 'nucleophile', 'catalyst')]
    sub = .3 * electrophile + .3 * nucleophile + .4 * electrophile * nucleophile
    cond = condition_matrix(rows)
    continuous = np.exp(-squared_distance(cond) / 5)
    discrete = sum(equal(rows, name) for name in CONDITIONS) / len(CONDITIONS)
    protocol = .55 * continuous + .45 * discrete
    context = .75 * sub + .10 * protocol + .15 * sub * protocol
    catalyst = (.90 * catalyst + .10 * equal(rows, 'catalyst_class')) * (
        .92 + .08 * equal(rows, 'axial'))
    return context, catalyst


def fit_kernel(kernel, targets, alpha, *, transform_ee):
    """Fit kernel ridge regression and return percentage-point predictions."""
    y = np.arctanh(targets / 100) if transform_ee else targets
    center = y.mean()
    n = len(y)
    coefficients = np.linalg.solve(kernel[:n, :n] + alpha * np.eye(n), y - center)
    pred = kernel[n:, :n] @ coefficients + center
    if transform_ee:
        pred = 100 * np.tanh(pred)
    return np.clip(pred, 0, 100)


def mixture(context, catalyst, joint, main):
    return (1 - joint - main) * context + main * catalyst + joint * context * catalyst


def predict(train, query):
    context, catalyst = kernels(train + query, len(train))
    y = np.array([row['ee'] for row in train])
    return {
        "training_median": np.full(len(query), np.median(y)),
        "context_only": fit_kernel(context, y, .14, transform_ee=False),
        "additive": fit_kernel(mixture(context, catalyst, 0., .25), y, .09, transform_ee=True),
        "interaction": fit_kernel(mixture(context, catalyst, .65, .10), y, .025, transform_ee=True),
    }
