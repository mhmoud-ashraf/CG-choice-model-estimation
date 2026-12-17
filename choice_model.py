"""LP fitting and exact pricing for mixtures of preference rankings."""

from itertools import permutations
from time import perf_counter

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linprog, milp
from scipy.sparse import csc_matrix, eye, hstack, vstack


class MasterProblem:
    def __init__(self, instance, columns):
        self.instance = instance
        self.keys = tuple(instance.v_train)
        self.rankings = list(columns.values())
        self.n_columns = len(columns)
        rows = np.asarray(list(columns), dtype=np.int32)
        self.matrix = csc_matrix(
            (np.ones(rows.size), (rows.ravel(), np.repeat(np.arange(len(rows)), rows.shape[1]))),
            shape=(len(self.keys), self.n_columns),
        )
        slack = eye(len(self.keys), format="csc")
        self.constraints = vstack([
            hstack([self.matrix, slack, -slack]),
            np.r_[np.ones(self.n_columns), np.zeros(2 * len(self.keys))],
        ], format="csc")
        self.rhs = np.r_[[instance.v_train[key] for key in self.keys], 1]
        self.cost = np.r_[np.zeros(self.n_columns), np.ones(2 * len(self.keys))]

    def optimize(self):
        start = perf_counter()
        result = linprog(self.cost, A_eq=self.constraints, b_eq=self.rhs, method="highs")
        if not result.success:
            raise RuntimeError(f"Master LP failed: {result.message}")
        self.Runtime = perf_counter() - start
        self.objVal = float(result.fun)
        self.duals = result.eqlin.marginals
        self.weights = result.x[:self.n_columns]
        self.probabilities = dict(zip(self.keys, self.matrix @ self.weights))
        self.validation_error = sum(
            abs(self.probabilities[key] - self.instance.v_val[key]) for key in self.keys
        )
        return self

    def select(self, count, penalty):
        links = csc_matrix(
            (np.ones(count), (range(count), range(self.n_columns - count, self.n_columns))),
            shape=(count, len(self.cost)),
        )
        equalities = hstack([self.constraints, csc_matrix((len(self.rhs), count))])
        result = milp(
            np.r_[self.cost, np.full(count, penalty)],
            integrality=np.r_[np.zeros(len(self.cost)), np.ones(count)],
            bounds=Bounds(0, np.r_[np.full(len(self.cost), np.inf), np.ones(count)]),
            constraints=[
                LinearConstraint(equalities, self.rhs, self.rhs),
                LinearConstraint(hstack([links, -eye(count)]), -np.inf, 0),
            ],
            options={"mip_rel_gap": 0},
        )
        if not result.success:
            raise RuntimeError(f"Subset MILP failed: {result.message}")
        return np.flatnonzero(result.x[-count:] > 0.5)


def assortment_rows(instance):
    rows = {key: j for j, key in enumerate(instance.v_train)}
    return [{i: rows[i, m] for i in (*products, 0)}
            for m, products in instance.assortments.items()]


def choice_column(ranking, assortments):
    return tuple(next(menu[i] for i in ranking if i in menu) for menu in assortments)


class PricingProblem:
    def __init__(self, options, assortments):
        bits = {i: 1 << j for j, i in enumerate(options)}
        masks = [sum(bits[i] for i in menu) for menu in assortments]
        self.transitions = [[] for _ in range(1 << len(bits))]
        for remaining in range(1, len(self.transitions)):
            for i, bit in bits.items():
                if remaining & bit:
                    rows = [menu[i] for mask, menu in zip(masks, assortments)
                            if remaining & mask == mask and i in menu]
                    self.transitions[remaining].append((i, remaining ^ bit, rows))

    def best(self, duals, count):
        # Each transition scores the assortments whose winner it determines.
        best = [[(0.0, (), ())]]
        values = duals.tolist()
        for transitions in self.transitions[1:]:
            candidates = {}
            for i, suffix, rows in transitions:
                gain = sum(values[row] for row in rows)
                for score, pattern, ranking in best[suffix]:
                    picks = tuple(sorted((*rows, *pattern)))
                    candidates[picks] = (score + gain, picks, (i, *ranking))
            best.append(sorted(candidates.values(), reverse=True)[:count])
        return best[-1]


class ColumnGeneration:
    def __init__(self, instance, nPricing=1, penalty=None):
        if nPricing < 1 or (penalty is not None and not 0 <= penalty < np.inf):
            raise ValueError("Use a positive pricing count and a finite nonnegative penalty.")
        self.instance = instance
        self.nPricing = nPricing
        self.penalty = penalty

    def CG_solve(self, gap=1e-8):
        if not 0 < gap < np.inf:
            raise ValueError("The reduced-cost tolerance must be finite and positive.")
        start = perf_counter()
        menus = assortment_rows(self.instance)
        # Column keys use the same sorted choice-row convention as pricing.
        ranking = tuple(self.instance.options)
        columns = {tuple(sorted(choice_column(ranking, menus))): ranking}
        pricing = PricingProblem(ranking, menus)
        self.iter = 0
        self.objVal_history = {}
        self.stop_reason = "optimal within tolerance"
        while True:
            master = MasterProblem(self.instance, columns).optimize()
            self.objVal_history[self.iter] = master.objVal
            if master.objVal <= 1e-12:
                break
            best = pricing.best(master.duals[:-1], self.nPricing)
            candidates = [(pattern, ranking) for score, pattern, ranking in best
                          if score + master.duals[-1] > gap and pattern not in columns]
            if not candidates:
                break
            if self.penalty is not None:
                selection = MasterProblem(self.instance, columns | dict(candidates))
                keep = selection.select(len(candidates), self.penalty)
                if not len(keep):
                    self.stop_reason = "column penalty"
                    break
                candidates = [candidates[j] for j in keep]
            columns.update(candidates)
            self.iter += 1
        self.sigma = dict(enumerate(columns.values(), start=1))
        self.K = list(self.sigma)
        self.Runtime = perf_counter() - start
        return master


class ExhaustiveSolver:
    def __init__(self, instance, sigma=None):
        self.instance = instance
        self.rankings = sigma

    def build_model(self):
        menus = assortment_rows(self.instance)
        rankings = self.rankings.values() if self.rankings else permutations(self.instance.options)
        columns = {}
        for ranking in rankings:
            columns.setdefault(choice_column(ranking, menus), ranking)
        self.sigma = dict(enumerate(columns.values(), start=1))
        return MasterProblem(self.instance, columns)


def run_demo(estimator):
    from InstanceGenerator import Instance

    instance = Instance(5, 5).generate_instance()
    solver = estimator(instance)
    model = solver.CG_solve()
    print(f"Training L1 {model.objVal:.6f} | Validation L1 {model.validation_error:.6f}")
