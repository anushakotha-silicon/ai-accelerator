import unittest
from lift import Contract, compile_contracts, eco_demo, simulate

class TestLift(unittest.TestCase):
    def test_eco(self):
        self.assertEqual(set(eco_demo()["invalidated"]), {"T15","NoC"})
    def test_cycle(self):
        with self.assertRaises(ValueError):
            compile_contracts([Contract("a",dependencies=("b",)),Contract("b",dependencies=("a",))])
    def test_missing(self):
        with self.assertRaises(ValueError):
            compile_contracts([Contract("a",dependencies=("b",))])
    def test_reproducible(self):
        self.assertEqual(simulate("lift",1,n=4,steps=256,deadline=32),simulate("lift",1,n=4,steps=256,deadline=32))
    def test_deadlines(self):
        for seed in range(5):
            r=simulate("lift",seed,n=4,steps=256,deadline=32)
            self.assertEqual(r["deadline_violation_group_ticks"],0)
            self.assertEqual(r["tests"],256)
    def test_infeasible(self):
        with self.assertRaises(ValueError):
            simulate("lift",0,n=4,deadline=8)
if __name__ == "__main__":
    unittest.main()
