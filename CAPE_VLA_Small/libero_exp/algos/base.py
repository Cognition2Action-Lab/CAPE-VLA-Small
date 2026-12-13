import os
import gc
import math
import time
import datetime
import torch
import torch.nn as nn
import torch.distributed as dist
from torch.utils.data import DataLoader, RandomSampler
from torch.utils.data import ConcatDataset, DataLoader, RandomSampler
import logging
from tqdm import tqdm
from lightning.fabric import Fabric
from libero.libero.benchmark import get_benchmark
from libero.lifelong.datasets import SequenceVLDataset

from ..data.get_dataset import get_dataset
from ..models import BCRNNPolicy, BCTransformerPolicy, BCViLTPolicy, BCMLPPolicy, BCDPPolicy
from ..utils.data_utils import get_task_embs
from ..utils.env_utils import build_env
from ..utils.train_utils import setup_optimizer, setup_lr_scheduler
from ..utils.video_utils import VideoWriter
from ..utils.results_utils import rollout, merge_results, save_success_rate
from ..utils.record_utils import MetricLogger, BestAvgLoss, AverageMeter, MetricMeter

REGISTERED_ALGOS = {}


def register_algo(policy_class):
    """Register a policy class with the registry."""
    policy_name = policy_class.__name__.lower()
    if policy_name in REGISTERED_ALGOS:
        raise ValueError("Cannot register duplicate policy ({})".format(policy_name))

    REGISTERED_ALGOS[policy_name] = policy_class


def get_algo_class(algo_name):
    """Get the policy class from the registry."""
    if algo_name.lower() not in REGISTERED_ALGOS:
        raise ValueError(
            "Policy class with name {} not found in registry".format(algo_name)
        )
    return REGISTERED_ALGOS[algo_name.lower()]


def get_algo_list():
    return REGISTERED_ALGOS


class AlgoMeta(type):
    """Metaclass for registering environments"""

    def __new__(meta, name, bases, class_dict):
        cls = super().__new__(meta, name, bases, class_dict)

        # List all algorithms that should not be registered here.
        _unregistered_algos = []

        if cls.__name__ not in _unregistered_algos:
            register_algo(cls)
        return cls


class BaseAlgo(nn.Module, metaclass=AlgoMeta):
    def __init__(self, cfg, inference=False, device='cuda'):
        super().__init__()
        if cfg.data.env_name == 'libero_10':
            cfg.env.max_steps = 550

        if cfg.data.env_name == 'libero_spatial':
            cfg.env.max_steps = 220

        if cfg.data.env_name == 'libero_goal':
            cfg.env.max_steps = 300

        if cfg.data.env_name == 'libero_object':
            cfg.env.max_steps = 280

        if inference:
            self.device = device
            cfg.train.device = device
            if device == 'cuda':
                # Evaluation is intentionally single-GPU only.  Do not launch
                # Fabric/DDP here; DDP startup and result gathering are wasted
                # overhead for the target single-A100 environment.
                torch.cuda.set_device(0)
            self.fabric = None

            load_path = cfg.eval.load_path
            result_dirname = str(cfg.eval.get("result_dirname", "eval_results"))
            if os.path.isabs(result_dirname):
                self.eval_result_dir = result_dirname
            else:
                self.eval_result_dir = os.path.join(load_path, result_dirname)
            os.makedirs(self.eval_result_dir, exist_ok=True)
            if cfg.eval.eval_all:
                model_list = ["model_final.ckpt", "model_10.ckpt", "model_20.ckpt", "model_30.ckpt", "model_40.ckpt"]
            else:
                model_list = ["model_final.ckpt"]
            self.ckp_paths_to_eval = [
                os.path.join(load_path, model_i) for model_i in model_list if os.path.exists(os.path.join(load_path, model_i))
            ]
            if not self.ckp_paths_to_eval:
                raise FileNotFoundError(f"No checkpoints found for evaluation under: {load_path}")
            self.summary_file_path = os.path.join(self.eval_result_dir, f"summary_{cfg.env.env_name}.csv")
            cfg.env.env_name = [cfg.env.env_name]

        else:  # train
            shape_meta = self.build_dataloader(cfg)
            self.device = cfg.train.device
            self.fabric = Fabric(accelerator="cuda", devices=list(cfg.train.train_gpus),
                                 precision="bf16-mixed" if cfg.train.mix_precision else None, strategy="deepspeed")
            self.fabric.launch()
            self.build_model(cfg, shape_meta)

            if cfg.eval.enable_rollout:
                cfg.env.env_num, cfg.env.num_env_rollouts = 10, 10
                cfg.env.render_gpu_ids = cfg.env.render_gpu_ids[self.fabric.global_rank] if isinstance(
                    cfg.env.render_gpu_ids, list) else cfg.env.render_gpu_ids
                cfg.env.env_name = [cfg.env.env_name]
                env_num_each_rank = math.ceil(len(cfg.env.env_name) / self.fabric.world_size)
                env_idx_start_end = (env_num_each_rank * self.fabric.global_rank,
                                     min(env_num_each_rank * (self.fabric.global_rank + 1), len(cfg.env.env_name)))
                print("\nInitialing val enviroment...")
                self.rollout_env = build_env(cfg, img_size=cfg.data.img_size, env_idx_start_end=env_idx_start_end,
                                             **cfg.env)

            self.fabric.barrier()
            self.model, self.optimizer = self.fabric.setup(self.model, self.optimizer)
            self.train_loader = self.fabric.setup_dataloaders(self.train_loader)
            self.val_loader = self.fabric.setup_dataloaders(self.val_loader)

        self.cfg = cfg
        self.epoch = 0

    def build_dataloader(self, cfg):
        # load dataset
        benchmark = get_benchmark(cfg.data.env_name)(cfg.data.task_order_index)
        n_tasks = benchmark.n_tasks
        train_manip_datasets, val_manip_datasets = [], []
        descriptions = []

        for i in range(n_tasks):
            try:
                if cfg.data.imbalance:
                    if i < 5:
                        cfg.data.train_ratio = cfg.data.train_ratio1
                    else:
                        cfg.data.train_ratio = cfg.data.train_ratio2
                print(f"Loading task {i}: {benchmark.get_task_names()[i]} with train ratio {cfg.data.train_ratio}...")
                task_i_train_dataset, shape_meta = get_dataset(
                    cfg=cfg,
                    dataset_path=os.path.join(cfg.data.root_dir, benchmark.get_task_demonstration(i)),
                    obs_modality=cfg.data.obs.modality,
                    initialize_obs_utils=(i == 0),
                    seq_len=cfg.data.seq_len,
                    train_ratio=cfg.data.train_ratio,
                    train=True,
                    val_demo_num=cfg.data.val_demo_num,
                )
                task_i_val_dataset, _ = get_dataset(
                    cfg=cfg,
                    dataset_path=os.path.join(cfg.data.root_dir, benchmark.get_task_demonstration(i)),
                    obs_modality=cfg.data.obs.modality,
                    initialize_obs_utils=False,
                    seq_len=cfg.data.seq_len,
                    train_ratio=cfg.data.train_ratio,
                    train=False,
                    val_demo_num=cfg.data.val_demo_num,
                )
            except Exception as e:
                print(f"[error] failed to load task {i}: {benchmark.get_task_names()[i]}")
                print(f"[error] {e}")
                raise
            train_manip_datasets.append(task_i_train_dataset)
            val_manip_datasets.append(task_i_val_dataset)
            task_description = benchmark.get_task(i).language
            descriptions.append(task_description)
            print(f"{i + 1}. Loaded form {benchmark.get_task_demonstration(i)}.")

        embedding_model_path = cfg.data.embedding_model_path
        cwd = os.path.dirname(os.path.abspath(__file__))
        file_path = f"{cwd}/../data/{cfg.data.env_name}_task_embeddings.pt"
        if os.path.exists(file_path):
            task_embs = torch.load(file_path)
        else:
            task_embs = get_task_embs(cfg, descriptions, embedding_model_path)
            torch.save(task_embs, file_path)
        benchmark.set_task_embs(task_embs)

        train_datasets = [SequenceVLDataset(ds, emb) for (ds, emb) in zip(train_manip_datasets, task_embs)]
        train_concat_dataset = ConcatDataset(train_datasets)
        self.train_loader = DataLoader(
            train_concat_dataset,
            batch_size=cfg.train.batch_size,
            num_workers=cfg.train.num_workers,
            sampler=RandomSampler(train_concat_dataset),
            persistent_workers=True,
        )

        val_datasets = [SequenceVLDataset(ds, emb) for (ds, emb) in zip(val_manip_datasets, task_embs)]
        val_concat_dataset = ConcatDataset(val_datasets)
        self.val_loader = DataLoader(
            val_concat_dataset,
            batch_size=cfg.eval.batch_size,
            num_workers=cfg.eval.num_workers,
            sampler=RandomSampler(val_concat_dataset),
            persistent_workers=True,
        )

        return shape_meta

    def build_model(self, cfg, shape_meta):
        self.model = eval(cfg.policy.policy_type)(cfg, shape_meta)
        self.optimizer = setup_optimizer(cfg.train.optimizer, self.model)
        self.scheduler = setup_lr_scheduler(self.optimizer, cfg.train.scheduler)

        # resume
        self.start_epoch = 1
        if cfg.train.resume:
            resume_optimizer = bool(cfg.train.get("resume_optimizer", True))
            optimizer = self.optimizer if resume_optimizer else None
            scheduler = self.scheduler if resume_optimizer else None
            self.start_epoch = self.model.load(cfg.train.resume_path, optimizer, scheduler)

    def train(self):
        cfg = self.cfg
        self.before_train()

        print('\nTraining...')
        self.fabric.barrier()
        for self.epoch in self.metric_logger.log_every(range(self.start_epoch, cfg.train.n_epochs + 1),
                                                       cfg.eval.eval_every, ""):
            self.before_epoch()
            train_metrics = self.run_epoch()
            self.after_epoch(train_metrics)

        self.after_train()

    def before_train(self):
        cfg = self.cfg
        self.metric_logger = MetricLogger(delimiter=" ")
        self.best_loss_logger = BestAvgLoss(window_size=5)
        self.losses = MetricMeter()
        self.batch_time = AverageMeter()
        self.data_time = AverageMeter()

    def before_epoch(self):
        pass

    def run_epoch(self):
        tot_loss_dict, tot_items = {}, 0

        self.model.train()
        end = time.time()
        for batch_id, data in enumerate(self.train_loader):
            self.data_time.update(time.time() - end)

            ret_dict = self.forward_backward(data)  # backward propagation

            self.batch_time.update(time.time() - end)
            self.losses.update(ret_dict)

            for k, v in ret_dict.items():
                if k not in tot_loss_dict:
                    tot_loss_dict[k] = 0
                tot_loss_dict[k] += v
            tot_items += 1

            if (batch_id + 1) % 100 == 0 or len(self.train_loader) < 100:
                nb_remain = 0
                nb_remain += len(self.train_loader) - batch_id - 1
                nb_remain += (self.cfg.train.n_epochs - self.epoch) * len(self.train_loader)
                eta_seconds = self.batch_time.avg * nb_remain
                eta = str(datetime.timedelta(seconds=int(eta_seconds)))
                logging.info("epoch [{0}/{1}][{2}/{3}]\t"
                             "time {batch_time.val:.3f} ({batch_time.avg:.3f})\t"
                             "data {data_time.val:.3f} ({data_time.avg:.3f})\t"
                             "eta {eta}\t"
                             "{losses}\t"
                             "lr {lr:.6e}".format(
                    self.epoch,
                    self.cfg.train.n_epochs,
                    batch_id + 1,
                    len(self.train_loader),
                    batch_time=self.batch_time,
                    data_time=self.data_time,
                    eta=eta,
                    losses=self.losses,
                    lr=self.optimizer.param_groups[0]["lr"],
                ))

            end = time.time()

            if self.cfg.train.debug:
                break

        out_dict = {}
        for k, v in tot_loss_dict.items():
            out_dict[f"train/{k}"] = tot_loss_dict[f"{k}"] / tot_items

        if self.scheduler is not None:
            self.scheduler.step()

        return out_dict

    def forward_backward(self, data):
        loss = self.compute_loss(data)

        self.optimizer.zero_grad()
        self.fabric.backward(loss)
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=self.cfg.train.grad_clip)
        self.optimizer.step()

        ret_dict = {
            "loss": loss.item(),
        }

        return ret_dict

    def compute_loss(self, data, augmentation=None):
        bc_loss = self.model.compute_loss(data, augmentation=augmentation)

        return bc_loss

    def after_epoch(self, train_metrics):
        cfg = self.cfg
        train_metrics["train/lr"] = self.optimizer.param_groups[0]["lr"]
        self.metric_logger.update(**train_metrics)

        if self.fabric.is_global_zero:

            if self.epoch == 1 or self.epoch % cfg.train.val_freq == 0 or self.epoch == cfg.train.n_epochs:
                val_metrics = self.evaluate()
                self.metric_logger.update(**val_metrics)
                val_metrics = {**val_metrics}
                loss_metric = val_metrics["val/loss"]

                is_best = self.best_loss_logger.update_best(loss_metric, self.epoch)
                if is_best:
                    # self.model.save(f"{cfg.experiment_dir}/model_best.ckpt", self.epoch, self.optimizer, self.scheduler)
                    with open(f"{cfg.experiment_dir}/best_epoch.txt", "a") as f:
                        f.write(
                            "Best epoch: %d, Best %s: %.4f\n"
                            % (self.epoch, "loss", self.best_loss_logger.best_loss)
                        )

        if self.epoch % cfg.train.save_freq == 0:
            self.model.save(f"{cfg.experiment_dir}/model_{self.epoch}.ckpt", self.epoch, self.optimizer, self.scheduler)
            self.rollout_tasks()

        self.fabric.barrier()

    def after_train(self):
        cfg = self.cfg
        if self.fabric.is_global_zero:
            self.model.save(f"{cfg.experiment_dir}/model_final.ckpt", self.epoch, self.optimizer, self.scheduler)

    @torch.no_grad()
    def evaluate(self, tag="val"):
        cfg = self.cfg
        tot_loss_dict, tot_items = {}, 0
        self.model.eval()

        print('Evaluating...')
        for data in tqdm(self.val_loader):
            loss = self.compute_loss(data, augmentation=False)

            ret_dict = {
                "loss": loss.item(),
            }

            for k, v in ret_dict.items():
                if k not in tot_loss_dict:
                    tot_loss_dict[k] = 0
                tot_loss_dict[k] += v
            tot_items += 1

            if cfg.train.debug:
                break

        out_dict = {}
        for k, v in tot_loss_dict.items():
            out_dict[f"{tag}/{k}"] = tot_loss_dict[f"{k}"] / tot_items

        return out_dict

    def rollout_tasks(self):
        cfg = self.cfg
        if cfg.eval.enable_rollout:
            if cfg.train.debug:
                cfg.env.horizon = 10

            results = rollout(cfg, self.rollout_env, self.model, cfg.env.num_env_rollouts // cfg.env.env_num,
                              horizon=cfg.env.horizon)

            self.fabric.barrier()
            gathered_results = [{} for _ in range(self.fabric.world_size)]
            dist.all_gather_object(gathered_results, results)
            if self.fabric.is_global_zero:
                gathered_results = merge_results(gathered_results)


                for k in list(gathered_results.keys()):
                    if k.startswith("rollout/vis_"):
                        results.pop(k)

                self.metric_logger.update(**results)

    def reset(self):
        self.policy.reset()

    def inference(self):
        cfg = self.cfg
        if not bool(cfg.eval.get("quiet", False)):
            logging.info("Inference...")
        save_video = bool(cfg.eval.get("save_video", False))
        for ckp_path in self.ckp_paths_to_eval:
            epoch_name = os.path.basename(ckp_path).split('.ckpt')[0].split('_')[-1]
            video_save_dir = None
            if save_video:
                video_save_dir = os.path.join(self.eval_result_dir, f"video_{cfg.env.env_name[0]}/epoch_{epoch_name}")
                os.makedirs(video_save_dir, exist_ok=True)

            if self.device == 'cpu':
                results = self.inference_evaluate(
                    checkpoint=ckp_path,
                    video_save_dir=video_save_dir,
                    save_video=save_video,
                )
                gathered_results = [results]
                gathered_results = merge_results(gathered_results)
                success_metrics = {k: round(v, 3) for k, v in gathered_results.items() if
                                   k.startswith("rollout/success_env")}
                save_success_rate(epoch_name, success_metrics, self.summary_file_path)
            else:
                results = self.inference_evaluate(
                    checkpoint=ckp_path,
                    video_save_dir=video_save_dir,
                    save_video=save_video,
                )
                gathered_results = merge_results([results])
                success_metrics = {k: round(v, 3) for k, v in gathered_results.items() if
                                   k.startswith("rollout/success_env")}
                save_success_rate(epoch_name, success_metrics, self.summary_file_path)

    def inference_evaluate(self, checkpoint, video_save_dir=None, save_video=False):
        cfg = self.cfg
        quiet = bool(cfg.eval.get("quiet", False))
        if not quiet:
            logging.info("inference evaluating ...")
        # load model
        benchmark = get_benchmark(cfg.data.env_name)(cfg.data.task_order_index)
        shape_meta = get_dataset(cfg=cfg,
                                 dataset_path=os.path.join(cfg.data.root_dir, benchmark.get_task_demonstration(0)),
                                 obs_modality=cfg.data.obs.modality, return_shape_meta=True)
        model = eval(cfg.policy.policy_type)(cfg, shape_meta)
        _ = model.load(checkpoint)

        # set optimizer
        cfg.train.optimizer.kwargs.lr = 0.
        optimizer = setup_optimizer(cfg.train.optimizer, model)

        task_ids = list(range(benchmark.n_tasks))
        if cfg.eval.debug:
            cfg.env.max_steps = 10
            task_ids = [0]

        if self.device == 'cpu':
            runtime_device = torch.device("cpu")
        else:
            runtime_device = torch.device("cuda:0")
            model = model.to(runtime_device)

        rank_task_ids = task_ids
        if not rank_task_ids:
            del model
            del optimizer
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            return {}

        # save video
        video_writer = VideoWriter(video_save_dir, save_video=save_video, single_video=False) if save_video else None

        total_rollouts = int(cfg.env.env_num)
        parallel_rollouts = max(1, min(int(cfg.env.num_env_rollouts), total_rollouts))
        rollout_batches = math.ceil(total_rollouts / parallel_rollouts)
        all_results = []
        # Match the faster VLA-TMEE evaluation structure: build only one task's
        # vector env at a time, evaluate it, then close it.  Building envs for
        # all tasks up front can create tens of MuJoCo render envs at once and
        # dominates runtime / memory in single-GPU evaluation.
        for task_id in rank_task_ids:
            cfg.env.task_id = [task_id]
            task_parallel_rollouts = parallel_rollouts
            task_rollout_batches = rollout_batches
            env = build_env(
                cfg,
                img_size=cfg.data.img_size,
                env_idx_start_end=(0, 1),
                vector_env_num=task_parallel_rollouts,
                use_subproc_vector_env=bool(cfg.eval.get("use_subproc_vector_env", False)),
                **cfg.env,
            )
            actual_parallel_rollouts = min(
                getattr(env_obj, "env_num", task_parallel_rollouts)
                for _, (_, _, env_obj, _, _) in env.items()
            )
            if actual_parallel_rollouts != task_parallel_rollouts:
                task_parallel_rollouts = max(1, min(int(actual_parallel_rollouts), total_rollouts))
                task_rollout_batches = math.ceil(total_rollouts / task_parallel_rollouts)
            try:
                result = rollout(
                    cfg, env, model,
                    env_num=task_rollout_batches,
                    num_env_rollouts=task_parallel_rollouts,
                    horizon=cfg.env.max_steps,
                    success_vid_first=False,
                    fail_vid_first=False,
                    video_writer=video_writer,
                    device=runtime_device,
                    total_rollouts=total_rollouts,
                )
                all_results.append(result)
            finally:
                for _, (_, _, env_obj, _, _) in env.items():
                    try:
                        env_obj.close()
                    except Exception:
                        pass
                del env

        all_results = merge_results(all_results, compute_avg=False)

        del model
        del optimizer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        return all_results
