import unittest

from distinct_recovery import DistinctHashSet, Row, distinct_rows
from distinct_recovery.model import canonical_bytes, stable_hash


class TestDistinctHashSet(unittest.TestCase):
    def test_deduplicates_equal_vector_values(self):
        seen = DistinctHashSet()
        self.assertTrue(seen.add(Row((1, 2))))
        self.assertFalse(seen.add(Row((1, 2))))
        self.assertTrue(seen.add(Row((1, 3))))
        self.assertEqual(len(seen), 2)
        self.assertEqual(seen.values(), [(1, 2), (1, 3)])

    def test_hash_collision_is_resolved_by_value_equality(self):
        seen = DistinctHashSet()
        self.assertTrue(seen.add(Row((1,), row_hash=999)))
        self.assertTrue(seen.add(Row((2,), row_hash=999)))
        self.assertFalse(seen.add(Row((1,), row_hash=999)))
        self.assertEqual(seen.values(), [(1,), (2,)])

    def test_distinct_rows_preserves_first_occurrence(self):
        rows = [Row((1,)), Row((1,)), Row((2,)), Row((1,))]
        result = distinct_rows(rows)
        self.assertEqual([row.value for row in result], [(1,), (2,)])

    def test_stable_hash_is_deterministic(self):
        self.assertEqual(stable_hash((1, 2, 3)), stable_hash((1, 2, 3)))
        self.assertNotEqual(stable_hash((1, 2, 3)), stable_hash((1, 2, 4)))
        self.assertEqual(canonical_bytes((1, ["a", True, None])),
                         canonical_bytes((1, ["a", True, None])))


if __name__ == "__main__":
    unittest.main()
