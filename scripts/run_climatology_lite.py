"""Step 1: end-to-end lite pipeline (climatology baseline) -> valid Kaggle parquet."""
import os, sys, json
os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")
sys.path.insert(0, os.getcwd())
from pathlib import Path
import numpy as np, xarray as xr
from src.utils.logging_utils import setup_logger, logging
setup_logger(logging.INFO)

DATA_VERSION, model_type = 'lite', 'climatology'
TARGET_VARIABLES = ['huss', 'pr', 'psl', 'sfcWind', 'tas', 'tasmax', 'tasmin']
pp = Path(f"preprocessing_data_{DATA_VERSION}/")

from src.utils.hugging_face_utils import open_climx_virtual_datasets
dataset = open_climx_virtual_datasets(Path('data/'), DATA_VERSION, parallel=False)

from src.data_preprocessing.preprocessing import preprocess_train, preprocess_test
X_train, y_train, metadata = preprocess_train(dataset, preprocessing_path=pp, version=DATA_VERSION, scaling_params_path=None)
print("train metadata keys:", list(metadata) if isinstance(metadata, dict) else type(metadata))
X_test, metadata_test = preprocess_test(dataset, preprocessing_path=pp, version=DATA_VERSION,
                                        scaling_params_path=metadata.get('scaling_params_path') if isinstance(metadata, dict) else None,
                                        load_into_memory=True)

from src.models.climatology_model import ClimatologyBaseline
emulator = ClimatologyBaseline(climatology_path=str(pp / f'climatology_{DATA_VERSION}.nc'))
emulator.fit(X_train, y_train, trainer_params={})

# Upstream bug: climatology_lite.nc stores pr/huss as log10(x + 1e-6) and
# ClimatologyBaseline.predict never inverts it -> negative pr, garbage precip indices.
_orig_predict = emulator.predict
def _predict_physical(X, **kw):
    out = _orig_predict(X, **kw)
    for v in ('pr', 'huss'):
        out[v] = (10.0 ** out[v] - 1e-6).clip(min=0.0)
    return out
emulator.predict = _predict_physical

res = Path(f'results_{DATA_VERSION}'); res.mkdir(exist_ok=True)
y_pred, indices_pred = emulator.evaluate(X_test, metadata_test, res / f'{model_type}_evaluation.json',
                                         res / f'{model_type}_predictions.zarr', dataset.hist,
                                         TARGET_VARIABLES=TARGET_VARIABLES, LOAD_PREDICTIONS=False, compute_indices=True)

import src.utils.kaggle_submission as ks
from src.utils.indices_utils import format_indices
from src.utils.original_data_values import LAT, LON
indices_pred = xr.Dataset(format_indices(indices_pred, model_type, DATA_VERSION, save_indices=True))
indices_pred = indices_pred.sortby('lat').sortby('lon').interp(
    lat=np.asarray(LAT, float), lon=np.asarray(LON, float), method='nearest', kwargs={'fill_value': 'extrapolate'})
out = Path(f'submission_{DATA_VERSION}/submission_{model_type}.parquet')
ks.write_kaggle_submission_parquet(indices_pred, out)
print("WROTE", out)
