from typing import cast, overload
import warnings

import numpy as np
import pandas as pd

from arch._typing import Float64Array, Literal, NDArrayOrFrame
from arch.utility._validation import check_bool, check_int, check_option
from arch.utility.array import ensure1d, ensure2d


class ColumnNameConflict(Warning):
    """Warning issued if column names are renamed to be unique."""


column_name_conflict_doc: str = """\
Some of the column names being added were not unique and have been renamed.

             {0}
"""


def _enforce_unique_col_name(existing: list[str], new: list[str]) -> list[str]:
    converted_names = []
    unique_names = list(new[:])
    for i, n in enumerate(new):
        if n in existing:
            original_name = n
            fixed_name = n
            duplicate_count = 0
            while fixed_name in existing:
                fixed_name = n + "_" + str(duplicate_count)
                duplicate_count += 1
            unique_names[i] = fixed_name
            converted_names.append(f"{original_name}   ->   {fixed_name}")
    if converted_names:

        ws = column_name_conflict_doc.format("\n    ".join(converted_names))
        warnings.warn(ws, ColumnNameConflict, stacklevel=2)

    return unique_names


@overload
def add_trend(
    x: None = ...,
    trend: Literal["n", "c", "t", "ct", "ctt"] = ...,
    prepend: bool = ...,
    nobs: int = ...,
    has_constant: Literal["raise", "add", "skip"] = ...,
) -> Float64Array:  # pragma: no cover
    ...  # pragma: no cover


@overload
def add_trend(
    x: Float64Array,
    trend: Literal["n", "c", "t", "ct", "ctt"] = ...,
    prepend: bool = ...,
    nobs: None = ...,
    has_constant: Literal["raise", "add", "skip"] = ...,
) -> Float64Array:  # pragma: no cover
    ...  # pragma: no cover


@overload
def add_trend(
    x: pd.DataFrame,
    trend: Literal["n", "c", "t", "ct", "ctt"] = ...,
    prepend: bool = ...,
    nobs: None = ...,
    has_constant: Literal["raise", "add", "skip"] = ...,
) -> pd.DataFrame:  # pragma: no cover
    ...  # pragma: no cover


def add_trend(
    x: NDArrayOrFrame | None = None,
    trend: Literal["n", "c", "t", "ct", "ctt"] = "c",
    prepend: bool = False,
    nobs: int | None = None,
    has_constant: Literal["raise", "add", "skip"] = "skip",
) -> Float64Array | pd.DataFrame:
    """
    Add a trend and/or constant to an array.

    Parameters
    ----------
    x : array_like or DataFrame, optional
        Original array of data. If None, then nobs must be a positive integer.
        Integer, unsigned integer, Boolean and float32 data are converted to
        float64, and complex data to complex128. float16 data are not accepted.
        NaN and inf in x are not checked and are returned unchanged.
    trend : {"n", "c", "t", "ct", "ctt"}, optional
        The trend(s) to add. Not case sensitive. Supported options are:

        * "n" no trend (no-op)
        * "c" add constant only
        * "t" add trend only
        * "ct" add constant and linear trend
        * "ctt" add constant and linear and quadratic trend.
    prepend : bool, optional
        If True, prepends the new data to the columns of x.
    nobs : int, optional
        Positive integer containing the length of the trend series. Must be
        None if x is provided.
    has_constant : {"raise", "add", "skip"}, optional
        Controls what happens when trend is "c", "ct" or "ctt" and a constant
        already exists in x. "raise" will raise an error. "add" will duplicate a
        constant. "skip" will return the data without change. "skip" is the
        default. Not case sensitive.

    Returns
    -------
    ndarray or DataFrame
        The trend if x is None, an ndarray with nobs rows. Otherwise x with the
        trend columns added, which is a DataFrame if x is a DataFrame and an
        ndarray otherwise. The trend columns of a DataFrame are named "const",
        "trend" and "quadratic_trend". The trend columns are real, and the data are
        complex128 if x is complex.

    Raises
    ------
    TypeError
        If trend or has_constant is not a str, prepend is not a bool, nobs is
        not an integer, or x cannot be converted to float64 or complex128 data
        (it is float16, or contains strings or objects that are not numbers).
    ValueError
        If trend or has_constant is not one of the supported options, if both
        or neither of x and nobs are provided, if nobs is not positive, or if
        has_constant is "raise" and x already contains a constant.

    Notes
    -----
    The columns of the trend are ordered constant, linear trend and quadratic
    trend whenever applicable. There is currently no checking for an existing
    trend.
    """
    trend_name = check_option("trend", trend, ("n", "c", "ct", "ctt", "t"))
    has_constant = cast(
        "Literal['raise', 'add', 'skip']",
        check_option("has_constant", has_constant, ("raise", "add", "skip")),
    )
    prepend = check_bool("prepend", prepend)
    nobs = check_int("nobs", nobs, lower=1, allow_none=True)
    if (x is None and nobs is None) or (x is not None and nobs is not None):
        raise ValueError("One and only one of x or nobs must be provided.")
    if x is not None:
        # A Series is stacked into an ndarray, as before
        x = cast(
            "NDArrayOrFrame",
            (
                ensure1d(x, "x", allow_complex=True)
                if isinstance(x, pd.Series)
                else ensure2d(x, "x", allow_complex=True)
            ),
        )
    if trend_name == "n":
        if x is not None:
            return x
        assert nobs is not None
        return np.empty((nobs, 0))
    elif trend_name == "c":
        trend_order = 0
    elif trend_name in {"ct", "t"}:
        trend_order = 1
    else:  # trend_name == "ctt":
        trend_order = 2

    if x is not None:
        nobs = len(np.asanyarray(x))
    assert nobs is not None
    trend_array = np.vander(np.arange(1, nobs + 1, dtype=np.double), trend_order + 1)
    # put in order ctt
    trend_array = np.fliplr(trend_array)
    if trend_name == "t":
        trend_array = trend_array[:, 1:]
        # check for constant
    if x is None:
        return np.asarray(trend_array, dtype=float)
    x_array = np.asarray(x)
    skipped_constant = False
    if (
        "c" in trend_name
        and x_array.shape[0] > 0
        and np.any(
            np.logical_and(np.ptp(x_array, axis=0) == 0, np.all(x_array != 0, axis=0))
        )
    ):
        if has_constant == "raise":
            raise ValueError("x already contains a constant")
        elif has_constant == "add":
            pass
        elif has_constant == "skip" and trend_name in ("c", "ct", "ctt"):
            trend_array = trend_array[:, 1:]
            skipped_constant = True
    if isinstance(x, pd.DataFrame):
        columns: list[str] = ["const", "trend", "quadratic_trend"]
        if trend_name == "t":
            columns = [columns[1]]
        else:
            columns = columns[0 : trend_order + 1]
        if skipped_constant:
            columns = columns[1:]
        columns = _enforce_unique_col_name([str(col) for col in x.columns], columns)
        trend_array_df = pd.DataFrame(trend_array, index=x.index, columns=columns)
        if prepend:
            x = pd.concat((trend_array_df, x), axis=1)
        else:
            x = pd.concat((x, trend_array_df), axis=1)
    elif prepend:
        x = np.column_stack((trend_array, x))
    else:
        x = np.column_stack((x, trend_array))
    assert x is not None
    return x
