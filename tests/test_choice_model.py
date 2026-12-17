from itertools import permutations
from types import SimpleNamespace
import unittest

import numpy as np

from CG_MultiplePricing import ColGenMP
from CG_SinglePricing import ColGenSP
from InstanceGenerator import Instance
from OptColSelect import CGColSelect
from choice_model import ExhaustiveSolver, PricingProblem, assortment_rows, choice_column


class ChoiceModelTests(unittest.TestCase):
    def test_exact_pricing_against_exhaustive_top_columns(self):
        instance = Instance(4, 8, nCustomers=100, seed=13).generate_instance()
        menus = assortment_rows(instance)
        self.assertEqual(len({tuple(menu) for menu in menus}), 8)
        duals = np.random.default_rng(8).normal(size=len(instance.v_train))
        expected = {}
        for ranking in permutations(instance.options):
            pattern = tuple(sorted(choice_column(ranking, menus)))
            expected[pattern] = sum(duals[j] for j in pattern)
        best = PricingProblem(instance.options, menus).best(duals, 10)
        self.assertEqual(len({pattern for _, pattern, _ in best}), 10)
        np.testing.assert_allclose([score for score, _, _ in best],
                                   sorted(expected.values(), reverse=True)[:10])
        for _, pattern, ranking in best:
            self.assertEqual(tuple(sorted(choice_column(ranking, menus))), pattern)

    def test_regular_and_inconsistent_data(self):
        feasible = {(0, 1): .75, (1, 1): .25}
        inconsistent = {(0, 1): 0, (1, 1): 1, (0, 2): 1, (1, 2): 0, (2, 2): 0}
        for target, menus, products, error in (
            (feasible, {1: [1]}, 1, 0),
            (inconsistent, {1: [1], 2: [1, 2]}, 2, 2),
        ):
            instance = SimpleNamespace(options=range(products+1), assortments=menus,
                                       v_train=target, v_val=target)
            baseline = ExhaustiveSolver(instance).build_model().optimize()
            self.assertAlmostEqual(baseline.objVal, error)
            for solver in (ColGenSP(instance), ColGenMP(instance, 20),
                           CGColSelect(instance, 20, 0)):
                model = solver.CG_solve()
                self.assertAlmostEqual(model.objVal, error)
                self.assertAlmostEqual(model.validation_error, error)
                self.assertAlmostEqual(sum(model.weights), 1)
                for m, items in menus.items():
                    self.assertAlmostEqual(sum(model.probabilities[i,m] for i in [0, *items]), 1)

    def test_penalty_can_reject_all_candidates(self):
        instance = Instance(1, 1).generate_instance()
        solver = CGColSelect(instance, 20, 10)
        model = solver.CG_solve()
        self.assertEqual(solver.stop_reason, "column penalty")
        self.assertGreater(model.objVal, 0)
        self.assertAlmostEqual(sum(model.weights), 1)

    def test_assortments_are_unique(self):
        with self.assertRaises(ValueError):
            Instance(2, 4)
        instance = Instance(3, 7).generate_instance()
        self.assertEqual(len(set(map(tuple, instance.assortments.values()))), 7)
        for m, products in instance.assortments.items():
            for shares in (instance.v_train, instance.v_val):
                self.assertAlmostEqual(sum(shares[i, m] for i in [0, *products]), 1)


if __name__ == "__main__":
    unittest.main()
