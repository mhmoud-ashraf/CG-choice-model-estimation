from choice_model import ColumnGeneration, run_demo


class ColGenMP(ColumnGeneration):
    def __init__(self, instance, nPricing=3):
        super().__init__(instance, nPricing)


if __name__ == "__main__":
    run_demo(ColGenMP)
