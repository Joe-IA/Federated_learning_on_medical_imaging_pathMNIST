from typing import Iterable, Callable
from flwr.serverapp import Grid
from flwr.serverapp.strategy import FedAvg
from flwr.app import ArrayRecord, ConfigRecord, Message

class CustomFedAvg(FedAvg):
    def __init__(self, fun_get_weights: Callable, fun_update_weights: Callable,  **kwargs):
        super().__init__(**kwargs)
        self.fun_get_weights = fun_get_weights
        self.fun_update_weights = fun_update_weights

    def aggregate_fit(self, server_round, replies):
        aggregated_results = super().aggregate_fit(server_round, replies)
        
        metrics_list = []
        for msg in replies:
            if "metrics" in msg.content:
                metrics_list.append((1, msg.content["metrics"]))

        self.fun_update_weights(metrics_list)
        return aggregated_results
    
    def configure_train(self, server_round, arrays, config, grid):
        weights_list = self.fun_get_weights()
        config["weights"] = ",".join(map(str, weights_list))
        if server_round % 15 == 0 and server_round > 0:
            config["lr"] *= 0.5
        return super().configure_train(server_round, arrays, config, grid)