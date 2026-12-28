"""Use the public validation API where available and support scikit-learn 1.2–1.5."""

try:
    from sklearn.utils.validation import validate_data
except ImportError:
    def validate_data(estimator, *args, **kwargs):
        return estimator._validate_data(*args, **kwargs)


__all__ = ["validate_data"]
