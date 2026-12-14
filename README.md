# MedMoLE: A Mixture of LoRA Experts for Multi-Task Medical Image Classification

Can one frozen image model learn five different medical tasks at once if it gets a few small trainable add-ons, and does a learned **router** that mixes those add-ons beat simpler ways of sharing them?

MedMoLE (Medical Mixture of LoRA Experts) adds four small LoRA experts and a router to each of the 12 transformer blocks of a frozen [BiomedCLIP](https://huggingface.co/microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224) image encoder. It trains 1.24 M parameters, next to 86.2 M frozen ones, on a laptop GPU with 6 GB of memory.

**Short answer: the experts help a lot, the router does not.** Training lifts the macro-F1 on the four MedMNIST tasks from 0.816 to 0.922, but a single LoRA of about the same size does just as well (0.925).

- **New here?** Start with the [beginner's guide](docs/medmole_project_guide.md), which explains everything in plain language.
- **Full write-up:** [project report (PDF, 31 pages)](docs/report/medmole_project_report.pdf)

<img src="docs/images/demo_derma_test.png" alt="Demo page: a skin image, the answers of three models, and the router's weights per layer" width="760">

*The demo page: one test image, the answers before training, with the frozen backbone and with MedMoLE, and how the router split the image over its four experts.*

By Miraj Ahsan Ullah. Started as a course project in Computational Social Science at Northwestern Polytechnical University (NWPU), 2026. **This is a research project, not a medical tool.**

## Try the demo

The repo holds the trained weights and a [sample of 138 test images](demo/README.md), so you need neither the datasets nor a GPU. The model was trained on a GPU, but once trained it answers in under a second on a laptop CPU.

```bash
git clone https://github.com/ahsanullahmiraj/medmole.git
cd medmole
conda create -n medmole python=3.12 -y
conda activate medmole
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python app.py
```

Then open http://localhost:7860. The first start downloads BiomedCLIP (about 800 MB). The page uses up to 3.3 GB of memory.

Pick a task and a test image, or upload your own. The page compares three models on it: BiomedCLIP before training, the frozen baseline and MedMoLE. For the phone photos you can also edit the patient's notes and see whether the answer changes.

For an NVIDIA GPU, use `cu124` instead of `cpu` at the end of the first `pip` line.

## How it works

<img src="docs/images/fig_architecture.png" alt="MedMoLE architecture: four LoRA experts and a router on the qkv projection of each frozen block" width="620">

1. A frozen ViT-B/16 reads the image. In every block, four LoRA experts each propose a small correction to the attention layer (`qkv`).
2. The router, one small linear layer per block, decides how much each expert counts. It never sees which task the image belongs to.
3. Each task has its own head, which starts from BiomedCLIP's text vectors of the class names.
4. For PAD-UFES-20, a short patient note adds its own vote to the scores.

| Task | Images | Classes | Train / val / test |
|---|---|---|---|
| BloodMNIST | Blood cells, microscopy | 8 | 11,959 / 1,712 / 3,421 |
| DermaMNIST | Skin lesions, dermatoscopy | 7 | 7,007 / 1,003 / 2,005 |
| OrganAMNIST | Abdominal organs, CT | 11 | 34,561 / 6,491 / 17,778 |
| PathMNIST | Colon tissue, histology | 9 | 89,996 / 10,004 / 7,180 |
| PAD-UFES-20 | Skin lesions, phone photos with patient notes | 6 | 1,608 / 230 / 460 |

## Results

Test split, macro-F1, last checkpoint, mean ± standard deviation over 3 seeds.

| Setup | Trained parameters | MedMNIST (4 tasks) | PAD-UFES-20 | Mean of 5 |
|---|---|---|---|---|
| BiomedCLIP without training (zero-shot) | 0 | 0.235 | 0.341 | 0.256 |
| Frozen backbone, trained heads | 0.02 M | 0.816 ± 0.002 | 0.631 ± 0.008 | 0.779 ± 0.001 |
| One shared LoRA, rank 8 | 0.32 M | 0.917 ± 0.003 | 0.647 ± 0.028 | 0.863 ± 0.008 |
| One shared LoRA, rank 32 | 1.20 M | 0.925 ± 0.002 | 0.641 ± 0.011 | 0.868 ± 0.001 |
| Four LoRAs, equal mix | 1.20 M | 0.923 ± 0.003 | 0.638 ± 0.028 | 0.866 ± 0.006 |
| One LoRA per task, chosen by task label | 1.50 M | **0.929 ± 0.003** | 0.649 ± 0.012 | **0.873 ± 0.005** |
| **MedMoLE v2b** (main model, one routing choice per image) | 1.24 M | 0.922 ± 0.005 | 0.638 ± 0.020 | 0.866 ± 0.008 |
| MedMoLE v2b on an ImageNet ViT-B/16 (ablation) | 1.25 M | 0.946 ± 0.002 | 0.654 ± 0.043 | 0.887 ± 0.009 |

All tasks and setups: [`12.7_results_table.csv`](results/tables/12.7_results_table.csv), and [`12.9_ablation_table.csv`](results/tables/12.9_ablation_table.csv) for the ImageNet and random-head runs.

| Question | Answer |
|---|---|
| Does training the experts help? | **Yes.** At least +0.10 on MedMNIST over the frozen backbone, in every seed |
| Does the learned router help? | **No.** It ties with an equal mix and with a single LoRA of about the same size |
| Do the tasks get in each other's way? | Only a little. One LoRA per task is best, ahead of MedMoLE by 0.005 to 0.008 in every seed |
| Do the tasks use different experts? | Barely: 0.05 to 0.06 on a scale from 0 (all alike) to 1. But in all 3 seeds the two skin tasks lean on the same expert in the most specialised layer, and CT is the task routed most differently |
| Is the medical backbone better? | **No.** A general ImageNet model beats BiomedCLIP under the same recipe |
| Do the patient notes help? | No measurable effect once the fields that give the diagnosis away are removed |

<img src="results/figures/12.2_setups.png" alt="Test macro-F1 of all setups, with one circle per seed" width="760">

## Limitations

- **DermaMNIST's official split leaks.** Photos of the same lesion can be in both train and test ([Abhishek et al., 2025](https://www.nature.com/articles/s41597-025-04382-5)), so its scores are flattering for every model, including this one.
- **PAD-UFES-20 is small and noisy.** Its test split has 11 melanomas. Squamous cell carcinoma, a cancer, is found only 19% of the time.
- **The test split was used in three rounds.** The main model was chosen on validation data before the first round (23 runs). Seven runs came later: two extra seeds of the rank-32 LoRA and five ablation runs. No setting was changed because of a test score.
- **One setting for all.** Every setup uses the same learning rate and schedule, with no tuning per setup.
- **Some checks have one seed:** MedMoLE v2a, random heads, and the frozen ImageNet backbone.
- **The models always answer**, often confidently, even for an image that belongs to none of the tasks.

## Train it yourself

Install it as [above](#try-the-demo), with `cu124`: training needs an NVIDIA GPU. Tested with Python 3.12 on Ubuntu (WSL), with an RTX 2060 Max-Q (6 GB) and 7.5 GB of memory.

### Data

The full datasets are not in this repo. Everything together takes 42 GB of disk space.

1. **MedMNIST+** (about 17 GB, from [Zenodo](https://zenodo.org/records/10519652)): install `aria2` (`sudo apt install aria2`), then run `python scripts/00_download_data.py`.
2. **PAD-UFES-20** (3.4 GB): download it by hand from [Mendeley Data](https://data.mendeley.com/datasets/zr7vgbcyr2/1) and unpack it so that you have `data/pad_ufes20/metadata.csv` and the photos under `data/pad_ufes20/images/`.

Then prepare it. Step 02 also downloads BiomedCLIP, which the later steps need.

```bash
python scripts/02_check_backbone.py
python scripts/03_build_medmnist.py
python scripts/05_build_pad.py
python scripts/07_text_embeddings.py
```

### Training

```bash
python scripts/09_train.py --smoke                                          # quick test, 2 tiny epochs
python scripts/09_train.py --mode mole --route image --balance 0 --epochs 30 # MedMoLE v2b
python scripts/11_test_eval.py                                              # score on the test split
python scripts/12_figures.py                                                # figures and tables
```

With the data in place, the demo offers every test image instead of the sample. One full run (30 epochs) took 2.7 to 5 hours on the laptop GPU. The [guide](docs/medmole_project_guide.md#5-run-it) lists the commands for every setup.

> **Note:** the result files in this repo are the originals. Scripts write to the same names, and step 11 skips runs that are already in its table, so copy `results/` somewhere before you retrain.

## Folder map

| Folder | Content |
|---|---|
| `app.py` | Starts the demo page |
| `demo/` | The sample of test images for the demo |
| `scripts/` | Numbered steps `00` to `14`, the training queues, and the shared modules `medmole_*.py` |
| `results/` | `tables/`, `figures/`, `logs/` (one per training run), `router/`, `network/` (Gephi) |
| `checkpoints/` | The trained parts of MedMoLE v2b and the frozen baseline, seed 0 |
| `docs/` | The guide with its images, and the project report (PDF) |

Every output starts with the number of the script that made it: `12.2_setups.png` comes from `12_figures.py`.

## Data and model sources

- MedMNIST+: Doerrich et al., *Scientific Reports*, 2025; MedMNIST v2: Yang et al., *Scientific Data*, 2023. CC BY 4.0, except DermaMNIST, which is CC BY-NC 4.0 (non-commercial).
- PAD-UFES-20: Pacheco et al., *Data in Brief*, 2020. CC BY 4.0.
- BiomedCLIP: Zhang et al., 2023.
- LoRA: Hu et al., 2022. Mixture of experts: Shazeer et al., 2017.

The full list of references is in the [report](docs/report/medmole_project_report.pdf).

The images in `demo/`, `results/figures/` and `docs/images/` come from these datasets and keep their licences.
