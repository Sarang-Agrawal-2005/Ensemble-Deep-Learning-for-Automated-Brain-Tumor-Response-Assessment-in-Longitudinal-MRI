import argparse
import json
import yaml
import torch
from pathlib import Path
from torch.utils.data import DataLoader
from torch.nn.functional import softmax
from utils.dataset import LUMIEREDatasetRevised  # Your dataset class
from models import ResNet34_3D, DenseNet121_3D, EfficientNet3D  # Your models

def load_model(cls, ckpt_path: Path, in_ch: int, n_cls: int, device: torch.device):
    mdl = cls(in_ch, n_cls, pretrained_path=None)
    if ckpt_path.is_file():
        sd = torch.load(ckpt_path, map_location="cpu")
        mdl.load_state_dict(sd.get("model_state_dict", sd), strict=False)
    return mdl.to(device).eval()

def main(args):
    # Load config (assume config.yaml is in the container)
    cfg = yaml.safe_load(Path("config.yaml").read_text())
    device = torch.device(cfg["hardware"]["device"])
    ic, nc = cfg["models"]["input_channels"], cfg["models"]["num_classes"]

    # Load models (paths should be relative to container)
    nets = {
        "resnet34": load_model(ResNet34_3D, Path("checkpoints/resnet34_best.pth"), ic, nc, device),
        "densenet121": load_model(DenseNet121_3D, Path("checkpoints/densenet121_best.pth"), ic, nc, device),
        "efficientnet3d": load_model(EfficientNet3D, Path("checkpoints/efficientnet3d_best.pth"), ic, nc, device),
    }
    weights = {"resnet34": 0.4, "densenet121": 0.35, "efficientnet3d": 0.25}

    # Load input JSON and remove 'response' for inference mode
    with open(args.input_json, 'r') as f:
        patients_data = json.load(f)
    for patient in patients_data.values():
        for case in patient.values():
            case.pop('response', None)  # Ensure no labels are used

    # Dataset and loader for inference
    ds = LUMIEREDatasetRevised(
        args.input_json, cfg["base_path"],
        split="all", augment=False, cache_data=False, use_all_data=True
    )
    loader = DataLoader(ds, batch_size=1, num_workers=4, pin_memory=True)

    results = {}
    for batch in loader:
        x = batch["volume"].to(device)
        pid, cid = batch["patient_id"][0], batch["case_id"][0]
        results.setdefault(pid, {})

        ensemble = None
        for name, mdl in nets.items():
            with torch.no_grad():
                prob = softmax(mdl(x)["class_logits"], dim=1).cpu().numpy().squeeze()
                if ensemble is None:
                    ensemble = prob * weights[name]
                else:
                    ensemble += prob * weights[name]

        results[pid][cid] = {"response": ensemble.tolist()}  # List of 4 probabilities

    # Save only predicted.json
    output_path = Path(args.output_path) / "predicted.json"
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_json", type=str, required=True, help="Path to input patients.json")
    parser.add_argument("--output_path", type=str, required=True, help="Directory for predicted.json")
    args = parser.parse_args()
    main(args)
