import torch
from flwr.app import ArrayRecord, Context, Message, MetricRecord, RecordDict
from flwr.clientapp import ClientApp

from flower.src.model import Net
from flower.src.load_data import load_data
from flower.src.task import test as test_fn
from flower.src.task import train as train_fn

app = ClientApp()
NUM_CLASSES = 9

@app.train()
def train(msg: Message, context: Context):
    model = Net(num_classes=NUM_CLASSES)
    model.load_state_dict(msg.content["arrays"].to_torch_state_dict())
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model.to(device)

    partition_id = context.node_config["partition-id"]
    num_partitions = context.node_config["num-partitions"]
    batch_size = context.run_config["batch-size"]
    trainloader, _ = load_data(partition_id, num_partitions, batch_size)

    if "config" in msg.content and "weights" in msg.content["config"]:
        weights_str = msg.content["config"]["weights"]
        weights_list = [float(w) for w in weights_str.split(",")]
        weights = torch.tensor(weights_list).to(device)
    else:
        weights = torch.ones(NUM_CLASSES).to(device)
        
    train_loss, f1_scores, epochs_time, gpu_stats, acc = train_fn(
        model,
        trainloader,
        context.run_config["local-epochs"],
        context.run_config["learning-rate"],  
        device,
        weights
    )
    
    f1_dict = {f"f1_class_{i}": float(f1_scores[i].item()) for i in range(NUM_CLASSES)}
    model_record = ArrayRecord(model.state_dict())
    
    metrics = {
        "train_loss": float(train_loss),
        "eval_acc": float(acc),
        "num-examples": int(len(trainloader.dataset)),
        "gpu_memory_allocated_mb": float(gpu_stats.get("gpu_memory_allocated_mb", 0.0)),
        "gpu_peak_memory_mb": float(gpu_stats.get("gpu_peak_memory_mb", 0.0)),
        **f1_dict
    }
    
    content = RecordDict({"arrays": model_record, "metrics": MetricRecord(metrics)})
    return Message(content=content, reply_to=msg)


@app.evaluate()
def evaluate(msg: Message, context: Context):
    model = Net(num_classes=NUM_CLASSES)
    model.load_state_dict(msg.content["arrays"].to_torch_state_dict())
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model.to(device)

    partition_id = context.node_config["partition-id"]
    num_partitions = context.node_config["num-partitions"]
    batch_size = context.run_config["batch-size"]
    _, valloader = load_data(partition_id, num_partitions, batch_size)
    
    
    if "config" in msg.content and "weights" in msg.content["config"]:
        weights_str = msg.content["config"]["weights"]
        weights_list = [float(w) for w in weights_str.split(",")]
        weights = torch.tensor(weights_list).to(device)
    else:
        weights = torch.ones(NUM_CLASSES).to(device)

    eval_loss, eval_acc = test_fn(model, valloader, device, weights)

    metrics = {
        "eval_loss": float(eval_loss),
        "eval_acc": float(eval_acc),
        "num-examples": int(len(valloader.dataset)),
    }
    content = RecordDict({"metrics": MetricRecord(metrics)})
    return Message(content=content, reply_to=msg)