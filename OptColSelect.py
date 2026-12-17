from choice_model import ColumnGeneration, run_demo


class CGColSelect(ColumnGeneration):
    def __init__(self, instance, nPricing=10, new_col_penality=0.01):
        super().__init__(instance, nPricing, penalty=new_col_penality)


if __name__ == "__main__":
    run_demo(CGColSelect)
