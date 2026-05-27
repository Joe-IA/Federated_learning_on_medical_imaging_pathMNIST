import torch
from flwr.app import ArrayRecord, ConfigRecord, Context, MetricRecord
from flwr.serverapp import Grid, ServerApp

from flower.src.strategy import CustomFedAvg
from flower.src.task import test
from flower.src.model import Net
from flower.src.load_data import load_centralized_dataset

NUM_CLASSES = 9
global_weights = torch.ones(NUM_CLASSES)

def get_global_weights_list():
    return global_weights.tolist()

def aggregate_f1_and_update_weights(metrics):
    global global_weights
    from src.loss_function import update_weights_from_f1

    all_f1 = []
    for _, metric_record in metrics:
        
        f1 = []
        for i in range(NUM_CLASSES):
            key = f"f1_class_{i}"
            if key in metric_record:
                f1.append(metric_record[key])
        if f1:
            all_f1.append(torch.tensor(f1))

    if all_f1:
        global_weights = update_weights_from_f1(all_f1, global_weights, 0.5)

def global_evaluate(server_round: int, arrays: ArrayRecord) -> MetricRecord:
    model = Net(NUM_CLASSES)
    model.load_state_dict(arrays.to_torch_state_dict())
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model.to(device)

    test_dataloader = load_centralized_dataset()
    test_loss, test_acc = test(model, test_dataloader, device, global_weights)

    return MetricRecord({"accuracy": float(test_acc), "loss": float(test_loss)})

app = ServerApp()

@app.main()
def main(grid: Grid, context: Context) -> None:
    fraction_evaluate: float = context.run_config["fraction-evaluate"]
    num_rounds: int = context.run_config["num-server-rounds"]
    lr: float = context.run_config["learning-rate"]

    global_model = Net(NUM_CLASSES)
    arrays = ArrayRecord(global_model.state_dict())

    strategy = CustomFedAvg(
        fraction_evaluate=fraction_evaluate, 
        fun_get_weights=get_global_weights_list,
        fun_update_weights=aggregate_f1_and_update_weights
    )
    
    weights_str = ",".join(map(str, global_weights.tolist()))
    
    result = strategy.start(
        grid=grid,
        initial_arrays=arrays,
        train_config=ConfigRecord({"lr": str(lr), "weights": weights_str}),
        num_rounds=num_rounds,
        evaluate_fn=global_evaluate,
    )

    print("\nSaving final model to disk...")
    state_dict = result.arrays.to_torch_state_dict()
    torch.save(state_dict, "final_model.pt")