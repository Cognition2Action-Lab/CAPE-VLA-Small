import torch
from tqdm import tqdm
from .base import BaseAlgo
from ..models.modules.mcc_losses import mcc_loss
from ..utils.action_noise import apply_output_action_noise_from_batch

class BC_MCC_Policy(BaseAlgo):
    def __init__(self, cfg, inference=False, device='cuda'):
        super().__init__(cfg, inference, device)

    def _mcc_weight(self):
        return self.cfg.train.get("mcc_weight", self.cfg.train.get("mee_weight", 1.0))

    def _mcc_type(self):
        return self.cfg.train.get("mcc_type", "mcc")

    def _total_loss(self, mcc_loss_val):
        return self._mcc_weight() * mcc_loss_val

    def forward_backward(self, data):
        loss_dict = self.compute_loss(data)
        loss = self._total_loss(loss_dict['mcc_loss'])
        self.optimizer.zero_grad()
        self.fabric.backward(loss)
        self.optimizer.step()

        ret_dict = {
            "loss": loss.detach(),
            "bc_loss": loss_dict['bc_loss'].detach(),
            "mcc_loss": loss_dict['mcc_loss'].detach(),
        }


        return ret_dict

    def compute_loss(self, data, augmentation=None):
        data = self.model.preprocess_input(data, augmentation=augmentation)
        x, z, dist = self.model(data, return_latent=True)
        sigma = self.cfg.train.sigma
        mcc_type = self._mcc_type()

        if self.cfg.policy.policy_type == 'BCMLPPolicy':
            dist_for_loss, _ = apply_output_action_noise_from_batch(dist, data)
            bc_loss = self.model.policy_head.loss_fn(dist_for_loss, data["actions"][:, -1], reduction="mean")
            mcc_loss_val = mcc_loss(dist_for_loss, data["actions"][:, -1], sigma=sigma, mcc_type=mcc_type)
        elif self.cfg.policy.policy_type == 'BCDPPolicy':
            repeated_diffusion_steps = self.cfg.policy.policy_head.network_kwargs.repeated_diffusion_steps
            actions = data["actions"]
            actions_repeated = actions.repeat(repeated_diffusion_steps, 1, 1)
            dist = dist.mean(dim=1, keepdim=True)
            features_repeated = dist.repeat(repeated_diffusion_steps, 1, 1)
            bc_loss, mcc_loss_val = self.model.policy_head.loss(
                actions_repeated,
                features_repeated,
                sigma=sigma,
                mcc_type=mcc_type,
            )
        else:
            dist_for_loss, _ = apply_output_action_noise_from_batch(dist, data)
            bc_loss = self.model.policy_head.loss_fn(dist_for_loss, data["actions"], reduction="mean")
            mcc_loss_val = mcc_loss(dist_for_loss, data["actions"], sigma=sigma, mcc_type=mcc_type)

        return {
            'bc_loss': bc_loss,
            'mcc_loss': mcc_loss_val,
        }

    @torch.no_grad()
    def evaluate(self, tag="val"):
        cfg = self.cfg
        tot_loss_dict, tot_items = {}, 0
        self.model.eval()

        print('Evaluating...')
        for data in tqdm(self.val_loader):
            loss_dict = self.compute_loss(data, augmentation=False)
            mcc_loss = loss_dict['mcc_loss']
            bc_loss = loss_dict['bc_loss']
            loss = self._total_loss(mcc_loss)
            ret_dict = {
                "loss": loss.item(),
                "bc_loss": bc_loss.item(),
                "mcc_loss": mcc_loss.item(),
            }

            for k, v in ret_dict.items():
                if k not in tot_loss_dict:
                    tot_loss_dict[k] = 0.0
                tot_loss_dict[k] += v
            tot_items += 1

            if cfg.train.debug:
                break

        out_dict = {}
        for k, v in tot_loss_dict.items():
            out_dict[f"{tag}/{k}"] = v / max(tot_items, 1)

        return out_dict
