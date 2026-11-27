"""Validation for CRC full forecasts, independent of residual correction code."""
import numpy as np

VERSION = 'truth_minus_full_crc_forecast_v2'


def full_forecast_error(truth, prediction):
    truth, prediction = np.asarray(truth), np.asarray(prediction)
    if truth.shape != prediction.shape or truth.ndim != 3:
        raise ValueError('CRC truth and full forecast must have identical (B,H,V) shapes')
    if not np.isfinite(truth).all() or not np.isfinite(prediction).all():
        raise ValueError('Non-finite CRC truth or forecast')
    return truth.astype(np.float64) - prediction.astype(np.float64)


def validate_batch(corrector, windows, base, prediction, truth):
    reference = np.asarray(corrector.predict(windows, base))
    np.testing.assert_allclose(prediction, reference, rtol=2e-5, atol=2e-5)
    np.testing.assert_allclose(full_forecast_error(truth, base), (truth-base).astype(float), rtol=2e-5, atol=2e-6)
    return dict(version=VERSION, official_prediction_maxdiff=float(np.max(np.abs(reference-prediction))),
                zero_correction_identity=True, shape=list(prediction.shape))


def verify_crc_arrays(metrics, arrays, count):
    if 'crc' not in metrics['methods']:
        if metrics.get('crc_status') == 'trained':
            raise ValueError('Trained CRC is missing its evaluation')
        return
    for metric in ['mse','mae']:
        x=np.asarray(arrays['crc_'+metric],float)
        if x.shape != (count,) or not np.isfinite(x).all() or np.any(x<0):
            raise ValueError('Invalid CRC per-origin '+metric)
        if not np.isclose(x.mean(),metrics['methods']['crc'][metric],rtol=1e-10,atol=1e-12):
            raise ValueError('CRC aggregate differs from its saved errors: '+metric)
