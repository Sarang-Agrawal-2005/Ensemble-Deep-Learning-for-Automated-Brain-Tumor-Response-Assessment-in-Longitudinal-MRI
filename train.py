import yaml
import logging
import torch
from pathlib import Path
from tqdm import tqdm
from torch.amp import autocast, GradScaler
from torch.utils.tensorboard import SummaryWriter
import numpy as np

from utils.dataset import create_optimized_data_loaders
from utils.losses import CombinedLoss
from utils.evaluation import compute_all_metrics, compute_ranked_scores
from models import ResNet34_3D, DenseNet121_3D, EfficientNet3D

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[logging.FileHandler("training.log"), logging.StreamHandler()]
)

class Trainer:
    def __init__(self, cfg_path="config.yaml"):
        with open(cfg_path, "r") as f:
            self.cfg = yaml.safe_load(f)

        self.device = torch.device(self.cfg["hardware"]["device"])
        if torch.cuda.is_available():
            torch.backends.cudnn.benchmark = True
            torch.cuda.empty_cache()
            torch.cuda.set_per_process_memory_fraction(0.95)
        logging.info(f"Using device: {self.device}")

        self.train_loader, self.val_loader = create_optimized_data_loaders(
            patients_json_path=self.cfg["patients_json"],
            base_path=self.cfg["base_path"],
            config=self.cfg
        )

        p        = self.cfg["pretrained_paths"]
        ic, nc   = self.cfg["models"]["input_channels"], self.cfg["models"]["num_classes"]
        self.models = {
            "resnet34":       ResNet34_3D(ic, nc, p["resnet34"]).to(self.device),
            "densenet121":    DenseNet121_3D(ic, nc, p["densenet121"]).to(self.device),
            "efficientnet3d": EfficientNet3D(ic, nc, p["efficientnet_b3"]).to(self.device),
        }

        self.opts  = {
            name: torch.optim.AdamW(
                model.parameters(),
                lr=self.cfg["training"]["learning_rate"],
                weight_decay=self.cfg["training"]["weight_decay"]
            )
            for name, model in self.models.items()
        }
        self.sched = {
            name: torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
                opt, T_0=30, T_mult=2, eta_min=1e-7
            )
            for name, opt in self.opts.items()
        }

        self.loss_fn = CombinedLoss(self.cfg).to(self.device)
        self.scalers = {name: GradScaler() for name in self.models}

        tb_dir = Path(self.cfg["output"]["log_dir"]); tb_dir.mkdir(parents=True, exist_ok=True)
        self.writer = SummaryWriter(tb_dir)

        # Track best rank score
        self.best_rank_score = {name: float("inf") for name in self.models}

    def _epoch(self, loader, model, opt, scaler, train=True):
        if train:
            model.train()
        else:
            model.eval()

        total_loss, y_true, y_prob = 0.0, [], []
        desc = f"{'Train' if train else 'Val'} Epoch {self.epoch+1}"
        for batch in tqdm(loader, desc=desc, leave=False):
            x = batch["volume"].to(self.device)
            y = batch["label"].to(self.device)

            with autocast(device_type="cuda", enabled=self.cfg["hardware"]["mixed_precision"]):
                out = model(x)
                loss, _ = self.loss_fn(out, {"labels": y})

            if train:
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), self.cfg["training"]["gradient_clip_norm"]
                )
                scaler.step(opt)
                scaler.update()

            total_loss += loss.item()
            probs = out["class_logits"].softmax(dim=1).detach().cpu().numpy()
            y_prob.extend(probs.tolist())
            y_true.extend(y.cpu().tolist())

        avg_loss = total_loss / len(loader)
        return avg_loss, y_true, y_prob

    def run(self):
        E   = self.cfg["training"]["epochs"]
        pat = self.cfg["training"]["early_stopping_patience"]
        no_imp = {name: 0 for name in self.models}

        for epoch in range(E):
            self.epoch = epoch
            logging.info(f"===== Epoch {epoch+1}/{E} =====")

            # collect metrics for ranking
            epoch_metrics = {}

            for name, model in self.models.items():
                # Train
                tr_loss, tr_true, tr_prob = self._epoch(
                    self.train_loader, model, self.opts[name], self.scalers[name], True
                )
                # Validate
                val_loss, val_true, val_prob = self._epoch(
                    self.val_loader, model, None, None, False
                )

                # Compute per-class metrics
                per_class = compute_all_metrics(val_true, val_prob)
                epoch_metrics[name] = per_class

                # Compute macro metrics
                y_pred = [int(np.argmax(p)) for p in val_prob]
                macro_f1 = np.mean([m["F1"] for m in per_class.values()])
                macro_ap = np.mean([m["AveragePrecision"] for m in per_class.values()])
                macro_roc = np.mean([m["AUROC"] for m in per_class.values()])

                # Compute average rank (F1 & AP)
                ranks = compute_ranked_scores({name: per_class})
                avg_rank = ranks[name]

                # Update best
                if avg_rank < self.best_rank_score[name]:
                    self.best_rank_score[name] = avg_rank

                # Step scheduler
                self.sched[name].step()

                # Logging
                logging.info(
                    f"{name} TrainLoss={tr_loss:.3f} | ValLoss={val_loss:.3f} | "
                    f"MacroF1={macro_f1:.3f} | MacroAP={macro_ap:.3f} | "
                    f"MacroROC={macro_roc:.3f} | AvgRank={avg_rank:.2f}"
                )

                # TensorBoard
                self.writer.add_scalars(f"{name}/Loss", {"train": tr_loss, "val": val_loss}, epoch+1)
                self.writer.add_scalar(f"{name}/MacroF1", macro_f1, epoch+1)
                self.writer.add_scalar(f"{name}/MacroAP", macro_ap, epoch+1)
                self.writer.add_scalar(f"{name}/MacroROC", macro_roc, epoch+1)
                self.writer.add_scalar(f"{name}/AverageRank", avg_rank, epoch+1)

                # Log per-class metrics
                for cls, m in per_class.items():
                    for metric_name, val in m.items():
                        self.writer.add_scalar(f"{name}/{cls}/{metric_name}", val, epoch+1)

            # early stopping on no improvement
            for name in self.models:
                if self.best_rank_score[name] < float("inf"):
                    no_imp[name] = 0
                else:
                    no_imp[name] += 1
            if all(no_imp[name] >= pat for name in self.models):
                logging.info(f"🛑 Early stopping at epoch {epoch+1}")
                break

        logging.info("🎉 Training complete")
        self.writer.close()

if __name__ == "__main__":
    Trainer().run()
