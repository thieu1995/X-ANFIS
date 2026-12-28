#!/usr/bin/env python
# Created by "Thieu" at 21:39, 10/08/2023 ----------%
#       Email: nguyenthieu2102@gmail.com            %                                                    
#       Github: https://github.com/thieu1995        %                         
# --------------------------------------------------%

import numpy as np
from numbers import Real


SEQUENCE = (list, tuple, np.ndarray)
DIGIT = (int, np.integer)
REAL = (float, np.floating)


def is_in_bound(value, bound):
    """Tuples specify open intervals, lists specify closed intervals."""
    if not isinstance(bound, (tuple, list)) or len(bound) != 2:
        raise ValueError("A bound must contain two endpoints")
    lower, upper = bound
    return lower < value < upper if isinstance(bound, tuple) else lower <= value <= upper


def is_str_in_sequence(value, my_list):
    return isinstance(value, str) and isinstance(my_list, SEQUENCE) and value in my_list


def check_int(name: str, value, bound=None):
    if isinstance(value, DIGIT) and not isinstance(value, bool):
        if bound is None:
            return int(value)
        elif is_in_bound(value, bound):
            return int(value)
    bound = "" if bound is None else f"and value should be in range: {bound}"
    raise ValueError(f"'{name}' is an integer {bound}.")


def check_float(name: str, value, bound=None):
    if isinstance(value, Real) and not isinstance(value, bool):
        if bound is None:
            return float(value)
        elif is_in_bound(value, bound):
            return float(value)
    bound = "" if bound is None else f"and value should be in range: {bound}"
    raise ValueError(f"'{name}' is a float {bound}.")


def check_str(name: str, value: str, bound=None):
    if type(value) is str:
        if bound is None or is_str_in_sequence(value, bound):
            return value
    bound = "" if bound is None else f"and value should be one of this: {bound}"
    raise ValueError(f"'{name}' is a string {bound}.")


def check_bool(name: str, value: bool, bound=(True, False)):
    if type(value) is bool:
        if bound is None or value in bound:
            return value
    bound = "" if bound is None else f"and value should be one of this: {bound}"
    raise ValueError(f"'{name}' is a boolean {bound}.")


def _check_sequence(name, values, bounds, check):
    if not isinstance(values, SEQUENCE) or len(values) < 2:
        raise ValueError(f"{name} must contain at least two numbers")
    if bounds is not None and len(bounds) != len(values):
        raise ValueError(f"{name} needs one bound per value")
    for index, value in enumerate(values):
        check(f"{name}[{index}]", value, None if bounds is None else bounds[index])
    return values


def check_tuple_int(name, values, bounds=None):
    return _check_sequence(name, values, bounds, check_int)


def check_tuple_float(name, values, bounds=None):
    return _check_sequence(name, values, bounds, check_float)
