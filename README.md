# U-Net Semantic Segmentation – Pedestrians & Liver Ultrasound

Binary semantic segmentation with a **U-Net implemented in TensorFlow/Keras**, trained on two datasets and deployed as a web app.

🔗 **Live demo:** https://huggingface.co/spaces/aysekinay/unet-segmentation-lab4

Lab 4 – Deep Learning course, VIZJA University · Author: **Ayse Kinay**

---

## Results (unseen test sets)

| Dataset | Test images | Dice | IoU | Pixel accuracy |
|---|---:|---:|---:|---:|
| Penn-Fudan Pedestrians | 26 | **0.729** | **0.587** | 0.908 |
| Annotated Ultrasound Liver Images | 110 | **0.903** | **0.831** | 0.962 |

*Dice and IoU are the mean over test images. The threshold was tuned on the validation set (0.35 pedestrians, 0.30 liver).*

### Pedestrians – original | ground truth | prediction
![Pedestrian results](ped_results.png)
![Pedestrian training curves](ped_training_curves.png)

### Liver ultrasound – original | ground truth | prediction
![Liver results](liver_results.png)
![Liver training curves](liver_training_curves.png)

---

## Model

U-Net (Ronneberger, Fischer & Brox, 2015) with an encoder–decoder structure:

| Stage | Operation | Purpose |
|---|---|---|
| Encoder | Conv–ReLU–Conv–ReLU–MaxPool (32 → 64 → 128 → 256 filters) | Extract features, reduce resolution |
| Bottleneck | Conv block (512 filters) | Deep contextual features |
| Decoder | 2×2 transposed conv + **skip connection (concatenation)** + conv block | Restore resolution and fine details |
| Output | 1×1 conv + sigmoid | Foreground probability per pixel |

**Training:** 128×128×3 input · Adam (lr = 0.001) · binary cross-entropy · batch size 8 · 25 epochs (best validation loss kept) · 70 / 15 / 15 split at image level.

## Data preparation
- **Penn-Fudan:** 170 street images with instance masks. All pedestrian IDs (1, 2, 3 …) are merged into one foreground class (1), background = 0.
- **Liver ultrasound (Kaggle, orvile):** 735 images with polygon annotations (`liver`, `mass`, `outline`). The `liver` polygons are rasterised into binary masks (732 image–mask pairs).
- Images resized with **bilinear** interpolation, masks with **nearest-neighbour** interpolation; images normalised to [0, 1].

## Evaluation metrics
- **IoU** = TP / (TP + FP + FN)
- **Dice** = 2TP / (2TP + FP + FN)
- **Pixel accuracy** = (TP + TN) / all pixels — can be misleading because most pixels are background.

## Web app
The trained Keras weights were exported to **ONNX** and run in the browser with **ONNX Runtime Web** (Hugging Face Static Space).
- Upload an image or click a sample test image
- Original image, ground-truth mask, predicted mask and overlay
- Live Dice / IoU / pixel accuracy for sample images
- Adjustable threshold
- **Out-of-domain check:** a colour photo in the liver model or an ultrasound in the pedestrian model is rejected with *"Please upload a compatible image"*

The model files (`ped_model.onnx`, `liver_model.onnx`, ~31 MB each) are hosted in the Hugging Face Space.

## Limitations and improvements
1. Small datasets (especially Penn-Fudan, 170 images) → results vary between runs, risk of overfitting.
2. 128×128 resolution loses thin details (arms, legs, organ boundaries).
3. Ultrasound images are noisy (speckle), which causes some false-positive regions.

**Improvements:** data augmentation, a pretrained encoder (e.g. ResNet-UNet), Dice + BCE loss, higher input resolution.

## Files
| File | Description |
|---|---|
| `Lab4_UNet_Ayse_Kinay.ipynb` | Colab notebook: data loading, U-Net, training, evaluation, export |
| `index.html` | Web app source (Hugging Face Static Space) |
| `*_results.png`, `*_training_curves.png` | Result figures and training curves |
| `*_metrics.json` | Test metrics and training history |

## References
- Ronneberger, O., Fischer, P., & Brox, T. (2015). *U-Net: Convolutional Networks for Biomedical Image Segmentation.* MICCAI, 234–241.
- Penn-Fudan Pedestrian Dataset – https://www.cis.upenn.edu/~jshi/ped_html/
- Annotated Ultrasound Liver Images – https://www.kaggle.com/datasets/orvile/annotated-ultrasound-liver-images-dataset
