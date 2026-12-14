# MedMoLE: a beginner's guide

This guide explains the project from zero: what it does, how it works, how to run it and what came out. No background in medical imaging is needed. The [project report](report/medmole_project_report.pdf) has the details.

1. [The project in plain words](#1-the-project-in-plain-words)
2. [One image from start to finish](#2-one-image-from-start-to-finish)
3. [The ideas behind it](#3-the-ideas-behind-it)
4. [The data](#4-the-data)
5. [Run it](#5-run-it)
6. [What was compared](#6-what-was-compared)
7. [Results](#7-results)
8. [Limitations](#8-limitations)
9. [Where everything is](#9-where-everything-is)
10. [Glossary](#10-glossary)

## 1. The project in plain words

Training a large image model from scratch takes far more computing power than a laptop has. A cheaper way is to take a model that somebody already trained, keep it **frozen** (its numbers never change), and train only small add-ons.

This project does that for five medical tasks at once: recognising blood cells, two kinds of skin photos, organs in CT scans and colon tissue. The frozen model is **BiomedCLIP**. The add-ons are four **LoRA experts** in each of its 12 blocks, and a small **router** decides how much each expert counts for each image.

The hope was that the router would send different tasks to different experts, so that learning one task does not disturb another. The project tests that hope against simpler alternatives.

**What came out:**

- Training the experts helps a lot: macro-F1 on the four MedMNIST tasks rises from 0.816 to 0.922.
- The router itself adds nothing measurable. One LoRA of about the same total size reaches 0.925.
- A general model trained on everyday photos (ImageNet) turned out to be a better starting point than the medical one.

The name stands for **Med**ical **M**ixture **o**f **L**oRA **E**xperts.

## 2. One image from start to finish

This is DermaMNIST test image number 1958, shown in the demo page:

![Demo page with a skin image and the answers of three models](images/demo_derma_test.png)

1. The image has 224 × 224 pixels. The model cuts it into 196 small squares (patches) and turns each into a list of 768 numbers.
2. The patches pass through 12 blocks. In each, the router looks at the whole image and gives the four experts a share. In layer 11, expert E4 gets 98% of the weight.
3. The last block gives one summary of the image: 512 numbers.
4. The head of the skin task compares that summary with one vector per diagnosis. The closest one is the answer.

The true answer is *melanocytic nevi* (ordinary moles). The three models say:

| Model | Answer | Confidence |
|---|---|---|
| BiomedCLIP before any training | Dermatofibroma (wrong) | 62% |
| Frozen backbone with trained heads | Melanocytic nevi | 81% |
| MedMoLE v2b | Melanocytic nevi | 100% |

This is one example, not evidence. The results in [part 7](#7-results) use the whole test split.

## 3. The ideas behind it

**Vision Transformer (ViT).** An image model that cuts a picture into patches and lets every patch look at every other patch. That "looking" is called attention, and in each block it goes through one layer named `qkv`. This is where the experts are attached.

**BiomedCLIP.** A model trained on 15 million pictures and captions from biomedical articles. It has an image half and a text half, which put a picture and its caption close together. So it can sort images without any training: compare the image with a sentence per class and take the closest. This is called **zero-shot** classification.

**LoRA (low-rank adaptation).** A small correction next to a frozen layer. It squeezes the input down to a few numbers (the **rank**, here 8) and expands it again. It starts at zero, so training begins from exactly what the frozen model already does.

**Mixture of experts.** Several LoRAs side by side, plus a router that gives each a share. The shares are positive and add up to 1. MedMoLE comes in three versions:

| Version | The router decides | Push towards equal use of all experts |
|---|---|---|
| v1 | for every patch | yes |
| v2a | for every patch | no |
| **v2b** (main model) | once per image | no |

![MedMoLE architecture](images/fig_architecture.png)

**Multi-task learning.** One model learns several tasks. They can help each other, or pull the shared parts in different directions (task conflict). Two things keep small tasks from being drowned out: each task is picked with a chance proportional to the square root of its size, and rare classes count more in the loss.

**Macro-F1.** The main score, from 0 to 1. Two thirds of the DermaMNIST images are ordinary moles, so a model that always says "mole" looks accurate and misses every melanoma. Macro-F1 scores each class separately and averages them, so rare classes count as much as common ones.

**Train, validation, test.** Training images teach the model, validation images guide choices, and test images give the final score.

**Seeds.** Training has random parts. Repeating it with another seed shows how much a score moves by luck. The main setups ran with three seeds, and results are written as mean ± standard deviation.

## 4. The data

| Task | Images | Classes | Train | Val | Test |
|---|---|---|---|---|---|
| BloodMNIST | Blood cells under a microscope | 8 | 11,959 | 1,712 | 3,421 |
| DermaMNIST | Skin lesions through a dermatoscope | 7 | 7,007 | 1,003 | 2,005 |
| OrganAMNIST | Organs in abdominal CT scans | 11 | 34,561 | 6,491 | 17,778 |
| PathMNIST | Colon tissue under a microscope | 9 | 89,996 | 10,004 | 7,180 |
| PAD-UFES-20 | Skin lesions on phone photos, with patient notes | 6 | 1,608 | 230 | 460 |

The first four come from MedMNIST+ and keep their official splits. PAD-UFES-20 has no official split. It is split **by patient**, because the same person's skin in both train and test would make the task too easy.

### Notes that give the answer away

PAD-UFES-20 comes with a table of patient information. Before using it, step 04 asked of every field: *how often could you guess the diagnosis from this field alone?* Always guessing the most common diagnosis is right 36.8% of the time.

| Field | Right on its own | Decision |
|---|---|---|
| Biopsy taken | 60.8% | Removed: all three cancers were always biopsied |
| 13 background fields (parents, smoking, gender, ...) | 56.2 to 56.7% | Removed: the pattern of missing entries gives the diagnosis away |
| Lesion grew / changed | 55.9% / 45.5% | Removed |
| Elevation, region, bleeding, pain, age, itching | 37.8 to 54.3% | Kept |

The kept fields become one sentence: *"Patient aged 55. Lesion on the neck. It itches. It does not hurt. It has bled. It is raised."*

## 5. Run it

To only look at the result, start with the [demo](#use-the-demo): it needs no data. For everything else, install the project and download the data as the [README](../README.md#train-it-yourself) says, then run the scripts from the project folder in the order of the numbers.

| Step | Script | What it does |
|---|---|---|
| 00 | `00_download_data.py` | Downloads the four MedMNIST+ files |
| 01 | `01_inspect_data.py` | Counts classes and saves sample images |
| 02 | `02_check_backbone.py` | Downloads BiomedCLIP, tests it without training, measures GPU speed and memory |
| 03 | `03_build_medmnist.py` | Unpacks the data into files that can be read one image at a time |
| 04 | `04_check_pad_fields.py` | Checks which patient fields give the diagnosis away |
| 05 | `05_build_pad.py` | Splits PAD-UFES-20 by patient and writes the note sentences |
| 06 | `06_check_loader.py` | Tests the data loader before training |
| 07 | `07_text_embeddings.py` | Turns class descriptions and patient notes into vectors |
| 08 | `08_check_model.py` | Tests the model before training |
| 09 | `09_train.py` | Trains one setup |
| 10 | `10_router_analysis.py` | Measures how the router shares the tasks over the experts |
| 11 | `11_test_eval.py` | Scores the trained runs on the test split |
| 12 | `12_figures.py` | Draws figures and tables |
| 13 | `13_task_network.py` | Exports the router's behaviour as a network for Gephi |
| 14 | `14_demo.py` | Starts the demo page |

### Train the setups

```bash
python scripts/09_train.py --mode frozen --epochs 30                          # frozen backbone
python scripts/09_train.py --mode lora --epochs 30                            # one LoRA, rank 8
python scripts/09_train.py --mode lora --rank 32 --epochs 30                  # one LoRA, rank 32
python scripts/09_train.py --mode lora_per_task --epochs 30                   # one LoRA per task
python scripts/09_train.py --mode mole_avg --epochs 30                        # four LoRAs, equal mix
python scripts/09_train.py --mode mole --epochs 30                            # MedMoLE v1
python scripts/09_train.py --mode mole --no_text --epochs 30                  # v1 without patient notes
python scripts/09_train.py --mode mole --balance 0 --epochs 30                # MedMoLE v2a
python scripts/09_train.py --mode mole --balance 0 --route image --epochs 30  # MedMoLE v2b
```

Add `--seed 1` for another seed and `--resume` to carry on after an interruption. Add `--backbone imagenet` for the ImageNet model, or `--head_init random` to start the heads from random numbers.

A run took 2.7 to 5 hours on an RTX 2060 Max-Q; all 30 runs together took about 5.6 days. The `09_queue*.sh` scripts train a whole list and restart after a crash. They work offline, so start one run by hand first with each backbone you want, so that it gets downloaded.

### Read a run name

`mole_e4_r8_routeimage_b0_s0` means: MedMoLE, 4 experts, rank 8, routing per image, balance loss 0, seed 0. `imnet` marks the ImageNet backbone, `randhead` random heads and `imgonly` a run without patient notes.

### Use the demo

`python app.py`, then open http://localhost:7860 (the [README](../README.md#try-the-demo) has the installation). It starts step 14, `scripts/14_demo.py`.

1. Pick a task. The page loads a random test image of it.
2. Compare the three answers with the true one.
3. Under *Kind of test image*, choose for example "MedMoLE right, frozen wrong" to see what training added, or "MedMoLE wrong" to see its mistakes.
4. For PAD-UFES-20, edit the patient notes and see whether the answer changes.
5. Upload your own image. The page warns you when the router handles it like another task.

Without the `data/` folder the page uses the [sample of 138 test images](../demo/README.md) that comes with the project. With it, every test image is available.

| Option | What it does |
|---|---|
| `--cpu` | Runs without the GPU |
| `--sample` | Uses the sample even if the full data is there |
| `--port 7861` | Uses another port |
| `--check` | Compares the page with the saved test results, then stops. On 100 images per task, 99.9% of the answers were the same |

## 6. What was compared

All setups share the same data, training schedule and heads. They differ in how the experts are shared.

![Ways of sharing the LoRA experts](images/fig_setups_diagram.png)

| Comparison | Question it answers |
|---|---|
| Frozen against the rest | Does training the experts help at all? |
| One LoRA against one per task | Do the tasks get in each other's way? |
| Equal mix against MedMoLE v1 | Does the router add anything? |
| One LoRA of rank 32 against four of rank 8 | Is it the number of experts, or only their total size? |
| v1 with and without notes | Do the patient notes help? |
| BiomedCLIP against ImageNet | Does medical pretraining help? |

## 7. Results

Test split, last checkpoint, mean ± standard deviation over 3 seeds. "MedMNIST" is the average of the first four tasks.

![Test scores of all setups](../results/figures/12.2_setups.png)

**Training the experts gives a large boost.** MedMNIST rises from 0.816 ± 0.002 to 0.922 ± 0.005 with MedMoLE v2b. The gain is at least 0.10 in every seed, mostly from the skin (Derma) and CT (Organ) tasks.

**The router adds nothing measurable.** An equal mix scores 0.923 ± 0.003 and one rank-32 LoRA 0.925 ± 0.002. A small rank-8 LoRA gets 0.917 ± 0.003, so the extra gain comes from having more trainable numbers, not from routing. One LoRA per task is best (0.929 ± 0.003).

**The router hardly tells tasks apart.** On a scale from 0 (all tasks alike) to 1 (each task has its own expert), v2b averages 0.05 to 0.06. Two patterns still repeat. In the most specialised layer of every seed, the two skin tasks lean on the same expert, although the router is never told the task. And CT, the only greyscale task, is routed most differently from the others:

![Tasks that the router treats alike](../results/figures/13.4_gephi_task_network.png)

*A link means that two tasks are routed more alike than the average pair. Made in Gephi.*

**The ImageNet backbone is better than the medical one.** With the same recipe it reaches 0.946 ± 0.002. Random heads instead of text vectors made no real difference (0.864 against 0.866 on all five tasks, one seed).

**The patient notes do not help measurably.** On PAD-UFES-20, v1 scores 0.657 ± 0.015 with notes and 0.640 ± 0.043 without. The difference is smaller than the spread between seeds.

**Where it goes wrong.** In DermaMNIST, 17% of the melanomas are called ordinary moles, the most dangerous mistake. In PAD-UFES-20, only 19% of the squamous cell carcinomas are found; 48% are called basal cell carcinoma and 27% actinic keratosis.

![Confusion matrices of MedMoLE v2b](../results/figures/12.4_confusion.png)

## 8. Limitations

- **This is not a medical tool.** It was never tested on patients or by doctors.
- **DermaMNIST's official split leaks:** photos of one lesion can be in both train and test. This flatters every model on it.
- **PathMNIST's test images come from another source** than its training images.
- **PAD-UFES-20 is small.** With 11 melanomas in the test split, its score moves by up to 0.08 between seeds.
- **The test split was scored in three rounds.** 23 runs came first; the main model had been chosen on validation data by then. Two more seeds of the rank-32 LoRA and five ablation runs followed. Nothing was tuned on test scores, but these runs were added after the first scores were known.
- **One seed only** for v2a, random heads and the frozen ImageNet model. The ImageNet backbone has no LoRA comparison.
- **No tuning per setup.** A router might do better with its own learning rate, more experts or a different place in the network.
- **The model always answers**, even for a picture that has nothing to do with any task.

## 9. Where everything is

```
medmole/
├── app.py          starts the demo page
├── demo/           sample of 138 test images for the demo
├── scripts/        steps 00 to 14, training queues and shared modules
├── results/
│   ├── tables/     numbers as CSV, and the test predictions
│   ├── figures/    all plots
│   ├── logs/       one CSV per training run, one row per epoch
│   ├── router/     how the router shares the tasks, per run
│   └── network/    task network for Gephi
├── checkpoints/    trained parts of MedMoLE v2b and the frozen baseline
├── docs/           this guide, its images and the project report (PDF)
└── data/           created by you, not in the repo
```

Shared modules: `medmole_model.py` (the model), `medmole_data.py` (loading and sampling), `medmole_train.py` (loss, schedule, scoring), `medmole_samples.py` (the demo's test images) and `medmole_paths.py` (where files are stored).

The router files and some output names say **notebook** where this guide says **expert**. They mean the same: `notebook_1` is expert 1.

## 10. Glossary

| Term | Meaning |
|---|---|
| Backbone | The large pretrained image model, kept frozen |
| Checkpoint | Saved copy of the trained parts. `model` = best epoch on validation, `last` = final epoch |
| Expert | One LoRA module; MedMoLE has four per block |
| Head | The small final part of a task that turns the image summary into class scores |
| Late fusion | Image and patient note are scored separately and the scores are added |
| Macro-F1 | Average F1 over the classes, each class counting equally |
| Router | The small layer that decides each expert's share |
| Specialisation | How much knowing the task tells you about which expert is used, 0 to 1 |
| Token, patch | One 16 × 16 pixel square of the image, as a list of 768 numbers |
| Zero-shot | Classifying with no training on the task |
