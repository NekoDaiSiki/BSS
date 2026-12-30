"""Dataset classes used by the maintained training and test configurations."""

import importlib

DATASET_MODULES = {
    'ImagenetValDataset': 'synthetic_datasets',
    'BasicValidateDataset': 'synthetic_datasets',
    'DataLoader_SIDD_Medium_Raw': 'raw_datasets',
    'DataLoader_SIDD_Medium_Raw_mod2': 'raw_datasets',
    'Val_SIDD_Medium_Raw': 'raw_datasets',
}


def create_dataset(dataset_opt):
    name = dataset_opt.type
    if name not in DATASET_MODULES:
        raise ValueError('Unknown dataset: {}'.format(name))
    module = importlib.import_module('src.datasets.' + DATASET_MODULES[name])
    return getattr(module, name)(dataset_opt)
