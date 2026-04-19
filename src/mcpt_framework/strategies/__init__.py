"""
strategies
----------
Collection of signal functions for strategy validation.

Each strategy module must expose a callable with signature:
    signal(df: pd.DataFrame, **kwargs) -> pd.Series
        where df has columns [date, open, high, low, close, volume]
        and the returned Series has values in {-1, 0, 1}
"""
