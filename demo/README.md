# The demo's sample

138 test images, so that `python app.py` runs without the 42 GB of data. They are exact copies of the images the models were scored on. The file name is the image's number in its test split.

| Folder | Images | From | Original data | Licence |
|---|---|---|---|---|
| `images/bloodmnist/` | 26 | BloodMNIST (MedMNIST+) | Acevedo et al., 2020 | CC BY 4.0 |
| `images/dermamnist/` | 27 | DermaMNIST (MedMNIST+) | HAM10000: Tschandl et al., 2018 | CC BY-NC 4.0 (non-commercial) |
| `images/organamnist/` | 33 | OrganAMNIST (MedMNIST+) | LiTS: Bilic et al., 2023 | CC BY 4.0 |
| `images/pathmnist/` | 29 | PathMNIST (MedMNIST+) | Kather et al., 2019 | CC BY 4.0 |
| `images/pad_ufes20/` | 23 | PAD-UFES-20, cropped and resized to 224 × 224 | Pacheco et al., 2020 | CC BY 4.0 |

| File | Content |
|---|---|
| `samples.csv` | One row per image: true class, the answers of the frozen baseline and of MedMoLE, and the patient note (PAD-UFES-20) |
| `pad_note_vectors.npy` | The 23 patient notes as vectors |
| `text_class_embeddings.pt` | The class descriptions as vectors (made by step 07) |

## How the images were chosen

By a fixed rule. Per task, evenly spaced over the test split:

- two images of every class that both models get right
- four that only MedMoLE gets right
- four that only the frozen baseline gets right
- four that MedMoLE gets wrong

Two exceptions: DermaMNIST 1958, the example in the README, was added, and PAD-UFES-20 number 342 was left out because it shows part of a face.

**The sample holds more mistakes than the real test split, so it says nothing about accuracy.** The real scores are in the [README](../README.md#results).

`python scripts/medmole_samples.py` packs the sample again. It needs the full `data/` folder.
