# CNN & Transfer Learning — Student Project

The student assignment applies scratch CNNs and transfer learning to **NEU-CLS steel surface defect classification**.

## Files

- `proj2-q.pdf` — student-facing assignment brief.
- `proj2-q.ipynb` — student question notebook.
- `data_changer.py` — helper for preparing the images and reproducible data splits.

## Dataset setup

Download the **NEU-CLS** image-classification archive from the [official dataset page](https://faculty.neu.edu.cn/songkc/en/zdylm/263265/). Do not use NEU-DET; that is an object-detection dataset.

NEU-CLS contains 1,800 grayscale images (200 × 200 pixels), with 300 images in each of six classes: Crazing, Inclusion, Patches, Pitted surface, Rolled-in scale, and Scratches.

- If you have a ZIP archive, place it at `data/NEU-CLS.zip`; the notebook/helper can extract it.
- If the official archive is RAR, extract it manually with 7-Zip into `data/raw/`.
- Keep the data local. The image archive is not committed to this repository.

Keep the question notebook and `data_changer.py` together when running the project. See the assignment notebook for the course seed rule, experiments, and submission requirements.
