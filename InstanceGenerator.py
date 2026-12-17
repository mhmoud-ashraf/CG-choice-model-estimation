"""Generate synthetic training and validation choice shares."""

from collections import Counter
import random


class Instance:
    def __init__(self, nProducts, nAssortments, nCustomers=10000, seed=42):
        if nProducts < 1 or not 1 <= nAssortments <= 2**nProducts - 1:
            raise ValueError("Choose a feasible number of distinct nonempty assortments.")
        if nCustomers < 2:
            raise ValueError("At least two customers per assortment are required.")
        self.nProducts = nProducts
        self.nAssortments = nAssortments
        self.nCustomers = nCustomers
        self.products = range(1, nProducts + 1)
        self.options = range(nProducts + 1)
        self.rng = random.Random(seed)

    def assortments_generator(self):
        masks = self.rng.sample(range(1, 2**self.nProducts), self.nAssortments)
        return {
            m: [i for i in self.products if mask & (1 << (i - 1))]
            for m, mask in enumerate(masks, start=1)
        }

    def transaction_data_generator(self, train_prop=0.8):
        n_train = int(self.nCustomers * train_prop)
        n_val = self.nCustomers - n_train
        if min(n_train, n_val) < 1:
            raise ValueError("The split must leave customers in both samples.")
        train, validation = {}, {}
        for m, products in self.assortments.items():
            options = products + [0]
            for size, target in ((n_train, train), (n_val, validation)):
                counts = Counter(self.rng.choices(options, k=size))
                target.update({(i, m): counts[i] / size for i in options})
        return train, validation

    def generate_instance(self):
        self.assortments = self.assortments_generator()
        self.v_train, self.v_val = self.transaction_data_generator()
        return self
