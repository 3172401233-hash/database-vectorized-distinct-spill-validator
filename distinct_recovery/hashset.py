"""Collision-safe hash set used by the DISTINCT state machine and the planner.

The vectorized engine supplies a hash for each vector; a hash bucket may still
contain collisions, so values are compared for equality inside each bucket.
This keeps DISTINCT semantics correct instead of treating equal hashes as
equal values.
"""

from __future__ import annotations

from typing import Any, Dict, List, Sequence

from .model import Row


def values_equal(left: Any, right: Any) -> bool:
    """Equality that treats vector sequences element-wise.

    Plain ``==`` already handles tuples/lists element-wise; this wrapper keeps
    the comparison explicit and guards against ``numpy``-style array
    comparisons returning arrays (not used by this stdlib-only simulator).
    """
    if isinstance(left, (tuple, list)) and isinstance(right, (tuple, list)):
        if len(left) != len(right):
            return False
        return all(values_equal(a, b) for a, b in zip(left, right))
    return bool(left == right)


class DistinctHashSet:
    """A set of distinct vector values bucketed by their supplied hash."""

    def __init__(self) -> None:
        self._buckets: Dict[int, List[Row]] = {}
        self._size = 0

    def add(self, row: Row) -> bool:
        """Insert ``row``; return ``True`` iff its value was newly seen."""
        bucket = self._buckets.setdefault(row.hash_key(), [])
        value = row.value
        for existing_row in bucket:
            if values_equal(existing_row.value, value):
                return False
        bucket.append(row)
        self._size += 1
        return True

    def contains_value(self, value: Any, row_hash: int) -> bool:
        bucket = self._buckets.get(row_hash)
        if not bucket:
            return False
        return any(values_equal(existing_row.value, value) for existing_row in bucket)

    def __len__(self) -> int:
        return self._size

    def __contains__(self, row: Row) -> bool:
        return self.contains_value(row.value, row.hash_key())

    def values(self) -> List[Any]:
        """Return distinct values in first-seen insertion order."""
        result: List[Any] = []
        for bucket in self._buckets.values():
            result.extend(existing_row.value for existing_row in bucket)
        return result

    def rows(self) -> List[Row]:
        """Return the first-seen :class:`Row` for each distinct value."""
        result: List[Row] = []
        for bucket in self._buckets.values():
            result.extend(bucket)
        return result


def distinct_rows(rows: Sequence[Row]) -> List[Row]:
    """Return rows de-duplicated with :class:`DistinctHashSet`, preserving order."""
    seen = DistinctHashSet()
    result: List[Row] = []
    for row in rows:
        if seen.add(row):
            result.append(row)
    return result
