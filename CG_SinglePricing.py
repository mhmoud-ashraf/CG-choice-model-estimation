from choice_model import ColumnGeneration, run_demo


class ColGenSP(ColumnGeneration):
    """Column generation with one exact pricing column per iteration."""


if __name__ == "__main__":
    run_demo(ColGenSP)
