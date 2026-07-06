<div align="center">

<h1>DAWN</h1>

Official implementation of

<b>What Makes Value Learning Efficient in Residual Reinforcement Learning?</b>

Guozheng Ma, Lu Li, Haoyu Wang, Zixuan Liu, Pierre-Luc Bacon, Dacheng Tao

ICML 2026

<img src="assets/DAWN_cover.png" width="95%"></br>

</div>

----

## Overview

Residual reinforcement learning refines a frozen pretrained policy by learning a bounded correction. While this is stable and model-agnostic, value learning can be inefficient: the critic starts without an anchor around the base policy, and the residual action is structurally small compared with the base action.

**DAWN** (**D**ata-**A**nchored **W**armup and **N**ormalization) addresses these two bottlenecks with a minimal recipe:

- **Data-anchored warmup**: collect initial transitions using the base policy alone before actor-critic updates begin.
- **Critic normalization**: apply Layer Normalization in the critic to restore sensitivity to residual actions.

DAWN builds on residual online refinement and improves sample efficiency across ManiSkill and Adroit with different base policy architectures.

----

## Installation

The codebase follows the dependency setup of [Policy Decorator](https://github.com/tongzhoumu/policy_decorator).

1. Install all dependencies via `mamba` or `conda`:

```bash
mamba env create -f environment.yml
mamba activate pi-dec
```

`mamba` is a drop-in replacement for `conda`; using `conda env create -f environment.yml` is also fine.

2. Download and link the necessary ManiSkill assets:

```bash
python -m mani_skill2.utils.download_asset partnet_mobility_faucet
python -m mani_skill2.utils.download_asset partnet_mobility_chair
```

The assets are downloaded to `./data` by default. You may move them to another location and then add the following line to your `~/.bashrc` or `~/.zshrc`:

```bash
export MS2_ASSET_DIR=<path>/<to>/<data>
```

Restart your terminal after setting `MS2_ASSET_DIR`.

----

## Run Experiments

DAWN performs online residual RL on top of an offline-trained base policy. The main ManiSkill state-observation entry point is:

```bash
python online_dawn/pi_dec_diffusion_maniskill2_dawn.py \
    --env-id PegInsertionSide-v2 \
    --base-policy-ckpt checkpoints/diffusion_PegInsertionSide/checkpoints/best.pt \
    --res-scale 0.1 \
    --learning-starts 20000 \
    --warmup-strategy none \
    --prog-explore 0 \
    --critic-warmup-updates 0
```

We also provide task wrappers for the ManiSkill experiments:

```bash
# PegInsertionSide-v2
bash online_dawn/run_dawn_maniskill.sh Peg --seed 0 --exp-name Peg_seed0

# TurnFaucet-v2
bash online_dawn/run_dawn_maniskill.sh Turn --seed 0 --exp-name Turn_seed0

# PushChair-v2
bash online_dawn/run_dawn_maniskill.sh Push --seed 0 --exp-name Push_seed0
```

### Base Policy Checkpoints

You can use the pretrained base policy checkpoints from [Policy Decorator](https://github.com/tongzhoumu/policy_decorator). Put the checkpoints under `./checkpoints` following the same directory layout, for example:

```text
checkpoints/
  diffusion_PegInsertionSide/
    checkpoints/
      best.pt
  diffusion_TurnFaucet/
    checkpoints/
      best.pt
  diffusion_PushChair/
    checkpoints/
      best.pt
```

### Offline Imitation Learning

This repository focuses on DAWN's online value-learning improvements. To train base imitation policies such as Diffusion Policy or Behavior Transformer from demonstrations, please follow the offline imitation learning instructions in the original [Policy Decorator](https://github.com/tongzhoumu/policy_decorator) repository.

----

## Citation

If you find DAWN useful, please consider citing:

```bibtex
@inproceedings{dawn,
  title={What Makes Value Learning Efficient in Residual Reinforcement Learning?},
  author={Ma, Guozheng and Li, Lu and Wang, Haoyu and Liu, Zixuan and Bacon, Pierre-Luc and Tao, Dacheng},
  booktitle={International Conference on Machine Learning},
  year={2026}
}
```

Please also consider citing Policy Decorator, which this implementation builds upon:

```bibtex
@inproceedings{pi_dec,
  title={Policy Decorator: Model-Agnostic Online Refinement for Large Policy Model},
  author={Yuan, Xiu and Mu, Tongzhou and Tao, Stone and Fang, Yunhao and Zhang, Mengke and Su, Hao},
  booktitle={The Thirteenth International Conference on Learning Representations},
  year={2025}
}
```

----

## Acknowledgments

This codebase is built on top of [Policy Decorator](https://github.com/tongzhoumu/policy_decorator), and we sincerely thank the authors for releasing their implementation. We also inherit components and ideas from the repositories acknowledged by Policy Decorator, including [ManiSkill Baselines](https://github.com/tongzhoumu/ManiSkill_Baselines), [CleanRL](https://github.com/vwxyzjn/cleanrl), [minGPT](https://github.com/karpathy/minGPT), [BeT](https://github.com/notmahi/bet), and [Diffusion Policy](https://github.com/real-stanford/diffusion_policy).

## License

This project is licensed under the MIT License - see the `LICENSE` file for details. Note that the repository relies on third-party code, which is subject to their respective licenses.
