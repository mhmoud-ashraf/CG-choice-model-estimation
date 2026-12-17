"""Legacy entry point for the exhaustive LP, now solved with HiGHS."""

from choice_model import ExhaustiveSolver

GurobiSolver = ExhaustiveSolver


if __name__ == "__main__":
    from InstanceGenerator import Instance

    model = GurobiSolver(Instance(5, 5).generate_instance()).build_model().optimize()
    print(f"Training L1 {model.objVal:.6f} | Validation L1 {model.validation_error:.6f}")
