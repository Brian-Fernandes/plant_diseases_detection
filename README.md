# Plant Disease Detector

A web app that detects plant diseases from leaf photos. Upload a photo of a tomato, potato, or pepper leaf, and the app returns the predicted disease, a confidence score, a Grad-CAM heatmap showing which regions drove the prediction, and suggested next steps.

## Problem Statement

Plant diseases cut crop yields and threaten food security. Farmers often depend on manual inspection, which is slow and can miss early symptoms. This project builds a lightweight, user-friendly tool that gives a fast first assessment from a leaf photo.

## Objectives

- Build a custom CNN as a benchmark.
- Improve accuracy with transfer learning using EfficientNetB0 and ResNet50.
- Evaluate models with test accuracy, precision, recall, F1-score, and a confusion matrix.
- Explain predictions with Grad-CAM heatmaps.
- Deploy a browser app that returns a diagnosis and recommended next steps.

## Use Cases

- **Farmers and smallholders:** a quick first check before calling an expert.
- **Agri-tech teams:** a starting point for crop health monitoring tools.
- **Students and educators:** a worked example of transfer learning for plant disease detection.

## Dataset

The project uses the PlantVillage dataset, available on Kaggle as `emmarex/plantdisease`. The notebook downloads it with `kagglehub`, so no local copy is needed.

The full dataset has 38 classes. This project uses 15 of them: tomato, potato, and pepper leaves, both healthy and diseased. The selected set contains 20,638 images, each 256×256 pixels.

The download includes a duplicate `plantvillage/` folder alongside `PlantVillage/`. Only the `PlantVillage/` folder is used, so that no image appears in more than one split.

## Method

1. **Preprocessing:** images are resized to 224×224. Augmentation (flips, rotation, zoom, brightness) is applied to the training set only.
2. **Split:** 70% training, 15% validation, and 15% test.
3. **Models:** a custom CNN benchmark, then transfer learning with EfficientNetB0 and ResNet50. Each transfer model is trained in two phases: first the new classification head with the base frozen, then fine-tuning the top layers of the base at a lower learning rate.
4. **Evaluation:** test accuracy, per-class precision, recall, and F1-score, plus a confusion matrix.

## Results

| Model | Test accuracy | Parameters (millions) | Epochs |
|---|---|---|---|
| Custom CNN (benchmark) | 82.51% | 11.17 | 10 |
| EfficientNetB0 | 88.23% | 4.07 | 6 |
| ResNet50 | 92.85% | 23.62 | 6 |

*Replace these values with the final numbers from your latest notebook run.*

ResNet50 reached the 90% accuracy target and is the model used in the app. Its macro F1-score is 0.926 across 3,134 test images. The weakest classes were Tomato Target Spot (F1 0.761) and Tomato Early Blight (F1 0.824), which were often confused with each other and with Septoria leaf spot.

![Confusion matrix](docs/confusion_matrix.png)

*ResNet50 confusion matrix on the test set.*

## Field Testing
![App screenshot](docs/app_screenshot.png)

*The app showing a diagnosis and Grad-CAM heatmap.*

## Trade-offs

- **Accuracy versus size:** ResNet50 (about 211 MB) is the only model that reached the 90% target. EfficientNetB0 (about 29 MB) is much lighter but reached 88%, below the target. ResNet50 was chosen for accuracy, and its larger size and slower first load are the cost.
- **Crop context:** the model predicts a disease label without confirming the crop. In testing, a potato leaf photographed in a field was labeled as tomato late blight with 92% confidence. The model is most reliable on a single leaf against a plain background, similar to the training images.
- **Similar diseases:** early blight, Septoria leaf spot, and target spot look alike on tomato leaves, and the model confuses them most often.
- **General advice:** recommendations are generic and must be checked with a local agricultural extension office before any treatment.

## Setup

```bash
git clone https://github.com/<your-username>/<your-repo>.git
cd <your-repo>
pip install -r requirements.txt
streamlit run app.py
```

The first run downloads the ResNet50 model from Hugging Face (`BrianFerns/plant-disease-models`). The download is 211 MB, so the first start takes longer.

To retrain, open `notebooks/plant_disease_training.ipynb` in Google Colab with a GPU runtime. The notebook downloads the dataset automatically.

## Project Structure

```
├── app.py                              # Streamlit app
├── requirements.txt                    # Python dependencies
├── README.md
├── docs/                               # Screenshots and figures
└── notebooks/
    └── plant_disease_training.ipynb    # Training and evaluation notebook
```

## Limitations and Future Work

- Accuracy drops on field photos with busy backgrounds, since most training images are close-ups on plain backgrounds.
- The model can't reliably identify the crop when diseases look similar across crops.
- Future work: add field photos to training, add crop identification as a first step, and test on a larger set of real farm images.
