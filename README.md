# Cross Attention Network for Few-Shot Classification

A PyTorch implementation of Cross Attention Network (CAN) for episodic
few-shot image classification. The released weights cover both 5-way 1-shot
and 5-way 5-shot evaluation on miniImageNet. Each checkpoint supports CAN and
CAN+T inference.

## miniImageNet results

Mean test accuracy (%) and 95% confidence intervals over 2,000 episodes with
15 query images per class. Each checkpoint was selected by CAN accuracy on
the validation split. These are results from this implementation.

| Setting | CAN | CAN+T | Checkpoint |
| --- | ---: | ---: | --- |
| 5-way 1-shot | 64.50 ± 0.45 | 68.77 ± 0.53 | `checkpoints/mini-1shot.pt` |
| 5-way 5-shot | 80.10 ± 0.32 | 81.48 ± 0.33 | `checkpoints/mini-5shot.pt` |

## Setup

Tested with Python 3.10, PyTorch 2.5.1, torchvision 0.20.1 and CUDA 12.1.
Run the commands from the repository root.

```bash
pip install -r requirements.txt
```

Download [mini-imagenet.zip](https://huggingface.co/datasets/pancake/few_shot_datasets/resolve/f157539/mini-imagenet.zip)
and save it as `datasets/mini-imagenet.zip`. The preparation command verifies
the archive and writes class folders under `datasets/mini/{train,val,test}`.
The dataset is distributed separately.

```bash
python prepare.py mini datasets
```

## Evaluate the released checkpoints

```bash
python can.py eval --dataset mini --root datasets/mini --shots 1 --checkpoint checkpoints/mini-1shot.pt
python can.py eval --dataset mini --root datasets/mini --shots 5 --checkpoint checkpoints/mini-5shot.pt
```

Each command prints CAN and CAN+T scores for the same episodes. The default
seed is 42. CUDA is used when available. Pass `--device cpu` to evaluate on CPU.

## Train from scratch

```bash
python train_mini.py --shots 1
python train_mini.py --shots 5
```

Training runs for 80 epochs. The launcher saves the selected checkpoint under
`runs/`, using a separate directory for each shot setting. To evaluate a
newly trained model, pass its `best.pt` path to the evaluation command above.

## Citation

Ruibing Hou, Hong Chang, Bingpeng Ma, Shiguang Shan, and Xilin Chen.
*Cross Attention Network for Few-Shot Classification*. NeurIPS 2019.
[Paper](https://proceedings.neurips.cc/paper_files/paper/2019/hash/01894d6f048493d2cacde3c579c315a3-Abstract.html)
