# Plant disease detection with VGG16

*Team project from my IBM AI internship (Jun–Jul 2024), which I led, directing a team of three
interns. The original repository was hosted by teammate Suraj Singh Sajwan:
https://github.com/surajsajwan00/Plant-Disease-Detection. Tidied up in December 2026.*

A VGG16 image classifier, fine-tuned from ImageNet weights, that identifies 38 plant/disease
classes from a photo of a leaf, with a small Streamlit app for trying it out.

![Streamlit app classifying a tomato leaf](docs/ui-screenshot.jpg)

## Data

The [New Plant Diseases Dataset](https://www.kaggle.com/datasets/vipoooool/new-plant-diseases-dataset)
on Kaggle, an augmented version of PlantVillage: 38 classes across 14 plants (apple, corn, grape,
potato, tomato and others), with healthy and diseased leaves. The notebook trained on its
`train` folder (70,295 images, 256×256), validated on its `valid` folder, and spot-checked its
33-image `test` folder.

## Model and training

From [`Plant Disease Detection_Vgg16.ipynb`](Plant%20Disease%20Detection_Vgg16.ipynb), run on a
Kaggle P100 GPU:

- torchvision `vgg16` with ImageNet weights; the last classifier layer replaced with a 38-way linear
  layer; all layers trained
- Adam (lr 0.001), cross-entropy loss, batch size 128, 5 epochs
- Images used as-is at 256×256, scaled to [0, 1] (`ToTensor()`, no normalisation or augmentation in
  the notebook; the dataset is already augmented)
- The weights are saved whenever validation loss improves, so the saved file is from epoch 4

## Results

These are the outputs recorded in the notebook.

| Epoch | Train accuracy | Validation accuracy | Validation loss |
|---|---|---|---|
| 1 | 0.3482 | 0.7110 | 0.8940 |
| 2 | 0.7785 | 0.8359 | 0.5041 |
| 3 | 0.8719 | 0.9001 | 0.3094 |
| 4 | 0.9016 | **0.9006** | **0.3047** |
| 5 | 0.9189 | 0.8871 | 0.3506 |

Best validation accuracy is **90.06%** (epoch 4, the saved weights); after the last epoch it was
88.71%. On the dataset's 33-image test folder, the notebook's predictions are correct for 28 of 33
images.

Re-checked in December 2026: with the saved weights, the fixed app below gets 27 of the same 33
test images right. (The notebook's test predictions came from the model after epoch 5; the saved
file is from epoch 4.)

## Run the app

The trained weights (538 MB) **aren't stored in this repository**. Download
`Plant_Disease_Detection_Model_VGG.pth` from the
[original repository](https://github.com/surajsajwan00/Plant-Disease-Detection/tree/main/Model)
into this repo's `Model/` folder. [`Model/README.md`](Model/README.md) has the expected size and
checksum.

```bash
git clone https://github.com/SuryanshD/Plant-Disease-Detection.git
cd Plant-Disease-Detection
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# put the downloaded .pth in Model/, then:
streamlit run Ui_Streamlit.py
```

Upload a leaf photo (JPG or PNG) to see the predicted class and the top three probabilities.
[`Demonstrate/`](Demonstrate) has six images from the dataset's test folder to try; each file name
is its true class.

### Fixed in December 2026

- **Wrong class names.** The app listed the classes in the order Kaggle's file system happened to
  return them, but PyTorch's `ImageFolder` numbers classes alphabetically, so every prediction was
  shown with the wrong name. The list is now sorted to match.
- The demo images were named after the wrong plants (which hid the bug above); they now use the
  dataset's own file names.
- `requirements.txt` couldn't be installed (it pinned a nonexistent `opencv-python==4.8.0` and
  mismatched `torch`/`torchvision` versions, plus libraries the app doesn't use). It now lists
  only what the app imports.
- The model loads once instead of on every interaction, and a missing weights file gives a clear
  message.
- `Model/` held a 134-byte Git LFS pointer named like the weights, but the weights themselves were
  never uploaded to this repository, so loading it failed. It's replaced by
  [`Model/README.md`](Model/README.md), which says where to download them.

## Team

- **Suryansh Deoli** ([@SuryanshD](https://github.com/SuryanshD)): project lead
- **Suraj Singh Sajwan** ([@surajsajwan00](https://github.com/surajsajwan00)): hosted the original
  repository

Built during an AI internship at IBM, with a team of three interns.

## Acknowledgements

Thanks to the creators of the PlantVillage data and its Kaggle augmentation.

## License

[MIT](LICENSE)
