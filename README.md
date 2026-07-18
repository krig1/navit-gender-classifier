# NaViT Gender Classifier

A minimal, from-scratch image classifier built with a NaViT-style (native resolution) Vision Transformer in PyTorch. Instead of resizing every image to a fixed square, it patchifies each image at its native resolution, so aspect ratio and detail are preserved. Trainable on a Mac using MPS (Apple Silicon GPU) or CPU.

## How it works

Most ViTs force every image into the same fixed size before patchifying, which distorts aspect ratio and can crop out useful detail. This project instead follows a NaViT-style approach:

1. Each image is padded to a multiple of 8 pixels along both dimensions.
2. It is split into non-overlapping 8x8x3 patches, flattened to 192-dim vectors.
3. If the resulting sequence is longer than a max patch count, the image is downscaled (preserving aspect ratio) until it fits.
4. Sequences are zero-padded to a fixed max length, with a boolean mask marking real vs. padding patches.
5. A single transformer encoder block processes the sequence, using the mask so padding never contributes to attention or pooling.
6. Real (non-padding) patch tokens are masked mean-pooled into a single 192-dim vector, then passed through a linear + sigmoid head for binary classification.

## Project structure

```
.
├── templates/
│   └── index.html      # drag-and-drop upload UI
├── app.py                # Flask inference server
├── data_utils.py         # patchify, padding, mask, Dataset/DataLoader
├── model.py               # NaViT-style ViT
├── model.pt                # trained weights (produced by train.py)
├── train.py                 # training loop, saves model.pt
├── train.log                # training run output
├── requirements.txt
└── README.md
```

Note: the `data/` folder is not included in this repo (see [Data](#data) below for expected structure and dataset source).

## Model architecture

| Component | Detail |
|---|---|
| Patch size | 8x8x3 (192-dim flattened) |
| Patch embedding | Linear 192 -> 128 |
| Position embedding | Learned, added per patch position |
| Encoder blocks | 1 |
| Attention | 2 heads, Q/K/V projected to 192 total (96/head), masked softmax |
| Feed-forward | Linear 192->768 -> GELU -> Dropout -> Linear 768->192 |
| Pooling | Masked mean pool over real (non-padding) tokens |
| Head | Linear 192 -> 1 -> Sigmoid |
| Dropout | 0.1 throughout |

This is intentionally minimal (a single encoder block, no data augmentation, no pretrained weights) to keep the pipeline easy to read end to end. It's a proof of concept, not a production-grade model.

## Setup

```bash
python -m venv venv
source venv/bin/activate
pip install torch torchvision flask pillow numpy
```

Requires Python 3.9+. PyTorch will automatically use MPS on Apple Silicon Macs if available, and falls back to CPU otherwise.

## Data

Place training and validation images in:

```
data/Training/female/
data/Training/male/
data/Validation/female/
data/Validation/male/
```

Images can be any size or aspect ratio; no manual resizing or cropping is needed.

### Dataset source and known issues

Training/validation data used for this project came from the [Gender Classification Dataset on Kaggle](https://www.kaggle.com/datasets/cashutosh/gender-classification-dataset).

This dataset is fairly noisy:
- Some images are duplicated across the set.
- Some images in the "female" folder are actually male, and vice versa.

This label noise puts a real ceiling on achievable accuracy, both during training and at inference time, independent of the model architecture. If you want better results, cleaning or re-labeling the dataset first will likely help more than any change to the model.

## Training

```bash
python train.py
```

- 10% of the training set is held out for validation during training.
- Trains for 20 epochs with Adam (lr=0.0001, weight_decay=1e-4).
- Prints train/val loss and accuracy each epoch.
- Evaluates on the validation set at the end and prints final accuracy.
- Saves trained weights to `./model.pt`.

## Running the web app

```bash
python app.py
```

Then open `http://localhost:5000` in a browser. Drag and drop an image, hit Submit, and the app will run it through the same patchify pipeline used in training and return a prediction of "Male" or "Female".

## Results

Final accuracy after 20 epochs:

| Split | Accuracy |
|---|---|
| Train | 91.56% |
| Validation | 89.96% |
| Test | 90.43% |

## Notes and limitations

- This is a minimal reference implementation meant for learning and experimentation, not production use.
- With only one encoder block and no pretraining, accuracy will depend heavily on dataset size and quality.
- The model classifies based on visual patterns in the training images provided; it does not infer gender identity, and predictions should be treated as a demonstration of the architecture rather than a reliable real-world classifier.
- No data augmentation is included by default. Adding it would likely improve generalization.
- **This project was built to get hands-on exposure to transformer architectures, not to compete on accuracy.** A CNN (or a pretrained ViT) will outperform this from-scratch, single-block model on a task like this. The point here was implementing native-resolution patchify, masked attention, and masked pooling by hand rather than chasing state-of-the-art numbers.
- **Validation accuracy plateaus around epoch 5.** The most likely cause is label noise in the source dataset (mislabeled and duplicated images, see [Dataset source and known issues](#dataset-source-and-known-issues)), which puts a hard ceiling on achievable accuracy regardless of training time. Limited model capacity (a single transformer block) and the lack of a learning rate schedule may also be contributing factors.

## License

This project is licensed under the MIT License. See the `LICENSE` file for details.