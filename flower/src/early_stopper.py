class EarlyStopper:
    def __init__(self, patience: int = 20, min_delta: float = 1e-6):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_accuracy = 0.0

    def should_stop(self, accuracy: float) -> bool:
        if accuracy > self.best_accuracy + self.min_delta:
            self.best_accuracy = accuracy
            self.counter = 0
        else:
            self.counter += 1

        return self.counter >= self.patience