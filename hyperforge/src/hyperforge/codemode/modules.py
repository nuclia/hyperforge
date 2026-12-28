import bisect
import collections
import datetime
import decimal
import heapq
import itertools
import math
import re
import statistics
from collections.abc import Callable
from types import ModuleType
from typing import Any

# Shared by the worker's globals/attribute guard and the harness tool description.
ALLOWED_GLOBAL_MODULES: dict[str, ModuleType] = {
    "re": re,
    "math": math,
    "statistics": statistics,
    "itertools": itertools,
    "decimal": decimal,
    "datetime": datetime,
    "collections": collections,
    "heapq": heapq,
    "bisect": bisect,
}

# Explicitly provided builtins so availability never depends on the installed
# RestrictedPython version's `safe_builtins` contents.
ALLOWED_EXTRA_BUILTINS: dict[str, Callable[..., Any]] = {
    "len": len,
    "range": range,
    "sum": sum,
    "sorted": sorted,
    "min": min,
    "max": max,
    "any": any,
    "all": all,
    "map": map,
    "filter": filter,
    "reversed": reversed,
    "enumerate": enumerate,
    "zip": zip,
    "iter": iter,
    "next": next,
}

# Allow useful JSON/container operations without exposing the builtins module.
SAFE_BUILTIN_TYPES = frozenset({list, dict, set, str, tuple})
WRITABLE_CONTAINER_TYPES = frozenset(
    {
        list,
        dict,
        collections.Counter,
        collections.defaultdict,
        collections.OrderedDict,
        collections.deque,
    }
)
