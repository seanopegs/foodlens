# FoodLens

Take a photo of a meal and get its nutrition label: which foods and drinks are on it, how much of each, and how many calories, protein, fat and carbohydrate that makes.

Final project for COMP6826001 Deep Learning, BINUS University, Group 4.

![A photo of a meal and its nutrition label in FoodLens](report/app.jpg)

[Demo video, 46 seconds](report/FoodLens_Demo.mp4) | [Slides](report/FoodLens_Slides.pdf)

* Recognises 686 foods and drinks, 181 of them Indonesian dishes. Another 5,957 foods and extras, such as cooking oil, can be added by name.
* Finds several foods in one photo and estimates the weight of each.
* Every answer can be corrected: pick another name, change the weight, remove or add an item.
* Works on a phone or a computer, in Indonesian and English. Photos stay on your computer and are not saved.

## Run the app

**Windows:** download the repository and double-click `run_app.bat`. The first start installs the packages; after that the app opens in the browser at http://localhost:8000. Close the window to stop it.

**Any system** (Python 3.10 or newer):

```bash
pip install -r requirements.txt
python app.py
```

**On a phone:** connect the phone to the same Wi-Fi as the computer, start the app with `python app.py --host 0.0.0.0`, allow the connection if Windows asks, and open the address that the app prints.

The trained models are in `checkpoints/`. A GPU is not needed: one photo takes about one second on a laptop CPU.

## How it works

1. **Find.** A YOLO11n detector draws a box around every plate, bowl, glass and separate food.
2. **Name.** The image encoder of SigLIP 2 (ViT-B), fine-tuned on 341,747 photos, compares every box and the whole photo with one vector per food.
3. **Weigh.** Every food starts with its usual serving. An EfficientNet-B0 that was trained on weighed plates and on phone photos of real meals makes it larger or smaller.
4. **Calculate.** Weight times nutrition per 100 g, from USDA FNDDS 2021-2023 and the Indonesian food composition table (TKPI).

## Results

**E1 to E6: seven runs on Food-101** (101 dishes, 25,250 test photos)

| ID | Model | Accuracy | Top-5 | Training |
|---|---|---:|---:|---:|
| Baseline | Custom CNN, trained from scratch | 68.2% | 89.8% | 58 min |
| E1 | Custom CNN, learning rate 1e-4 | 62.9% | 87.0% | 59 min |
| E2 | Custom CNN, batch size 16 | 67.8% | 89.3% | 62 min |
| E5 | Custom CNN, up to 30 epochs | 72.8% | 92.0% | 108 min |
| E3 | MobileNetV2, pretrained | 78.0% | 94.6% | 40 min |
| E4 | EfficientNet-B0, pretrained | 81.6% | 95.8% | 35 min |
| E6 | EfficientNet-B0, learning rate 1e-4 | 82.7% | 96.3% | 38 min |

**E7: the recogniser of the app** (accuracy on test photos)

| Test photos | EfficientNet-B0 (E7a) | SigLIP 2 B/32 (E7b) | SigLIP 2 B/16 (E7c) | E7c, right name in the first three |
|---|---:|---:|---:|---:|
| Food-101, only its 101 dishes allowed | 83.8% | 91.6% | 94.4% | 98.9% |
| Food-101, all 686 foods allowed | 80.0% | 88.6% | 92.7% | 98.1% |
| Indonesian dishes and snacks | 82.4% | 87.2% | 91.6% | 97.4% |
| Indonesian dishes, collection never used for training | 47.5% | 68.0% | 67.3% | 85.2% |
| WorldCuisines, never used for training | 51.4% | 70.0% | 75.2% | 88.1% |
| All test photos | 74.9% | 82.8% | 87.1% | 95.6% |

E7a may only answer with the 671 foods that it saw in training. SigLIP 2 also knows the other 15 from their names.

**E8: weight from one photo** (average error in % of the average weight)

| Test photos | Always the same weight | E8a: light augmentation | E8b: strong | E8c: light, with phone photos | E8d: strong, with phone photos |
|---|---:|---:|---:|---:|---:|
| Nutrition5k, camera above the plate | 57% | 17% | 18% | 16% | 18% |
| Nutrition5k, cameras at the side | 59% | 22% | 24% | 22% | 23% |
| SNAPMe, phone photos of 30 other people | 61% | 62% | 52% | 42% | 43% |
| NutritionVerse-Real, phone photos | 68% | 76% | 67% | 51% | 55% |

**The whole app** (share of the foods that it names)

| Test photos | Photos | Right name | Right name in the first three |
|---|---:|---:|---:|
| Food-101 | 1,010 | 91% | 97% |
| Indonesian dishes | 1,712 | 86% | 95% |
| WorldCuisines | 496 | 76% | 90% |
| Meals with several foods (Food Recognition 2022) | 900 | 55% | 77% |
| Tables with several dishes (UEC Food-256) | 1,000 | 80% | 90% |

**Real meals:** SNAPMe has phone photos of everything that people ate and their food diaries. For 30 people whose photos were not used for training, the calories of one photo are wrong by 165 kcal on average (53%), and the total of a whole day by 437 kcal (27%).

The two notebooks and the [slides](report/FoodLens_Slides.pdf) show the experiments, the errors and the limits.

## Repository

```
app.py, run_app.bat           starts the app (FastAPI)
web/                          the page: plain HTML, CSS and JavaScript
foodlens/
  pipeline.py                 photo -> foods with weights: all rules in one place
  detector.py                 where is food? (YOLO11n)
  recognizer.py, vit.py       which food is it? (vision transformer in plain PyTorch)
  portion.py                  how much is on the plate? (EfficientNet-B0)
  foods.py                    names, servings and nutrition
  data.py, models.py, engine.py, robustness.py, gradcam.py    experiments E1 to E6 on Food-101
nutrition/
  labels.csv                  the list of foods: names, usual serving, matching entries in FNDDS or TKPI
  foods.csv                   nutrition per 100 g, made by build_foods.py
  more_foods.csv              all other foods of FNDDS and TKPI, for the search box
training/
  fetch_commons.py            downloads the photos that we chose on Wikimedia Commons
  prepare_photos.py           collects the photos of all sources, removes copies, makes the splits
  train_recognizer.py         E7: compare, train, test and export the recogniser
  train_detector.py           the detector
  train_portion.py, snapme.py E8: the weight model, and the phone photos of real meals
  evaluate_app.py             tests the whole app and chooses its settings
  class_map.csv, worldcuisines_map.csv    which class of a source is which food
  commons_photos.csv          authors and licences of the Commons photos
  results/                    the numbers of our runs (JSON)
FoodLens_Experiments.ipynb    E1 to E6: training, results and figures
FoodLens_App_Models.ipynb     the models of the app (E7, E8, detector): results and figures
checkpoints/                  the models of the app, and best.pt (E4), the start of the weight model
report/                       slides, demo video, and the form for the user test
```

## Train it yourself

Everything was trained on free Kaggle GPUs (Tesla T4).

* **E1 to E6:** open `FoodLens_Experiments.ipynb` in Kaggle or [Colab](https://colab.research.google.com/github/seanopegs/foodlens/blob/main/FoodLens_Experiments.ipynb), pick a GPU and run all cells. Finished runs are skipped, and an interrupted run continues from its last epoch.
* **The models of the app:** add the datasets below to a Kaggle notebook, then run the scripts in `training/` in the order of the list above. Each script starts with a description of its steps.

```bash
pip install -r training/requirements.txt
python training/prepare_photos.py
python training/train_recognizer.py zeroshot
torchrun --nproc_per_node=2 training/train_recognizer.py train --model b16
python training/train_recognizer.py evaluate --model b16
```

## Data

| Source | Used for | Licence |
|---|---|---|
| [Food-101](https://huggingface.co/datasets/ethz/food101) | E1 to E6, recogniser | not stated; photos from foodspotting.com, for research |
| [ISIA Food-500](https://huggingface.co/datasets/advancedcv/isiafoodcap_all) | recogniser | not stated |
| [Food Recognition 2022](https://www.kaggle.com/datasets/awsaf49/food-recognition-2022-dataset) | recogniser, detector | CC0 |
| [UEC Food-256](https://www.kaggle.com/datasets/rkuo2000/uecfood256) | recogniser, detector | not stated; non-commercial research |
| [Fruits-262](https://www.kaggle.com/datasets/aelchimminut/fruits262) | recogniser | CC0 |
| [Indonesian traditional snacks](https://www.kaggle.com/datasets/karin06/indonesian-traditional-snacks-image-dataset) | recogniser | CC BY-NC-SA 4.0 |
| [Dataset Food Classification](https://www.kaggle.com/datasets/rizkyyk/dataset-food-classification) | recogniser | MIT |
| [Indonesian Food](https://www.kaggle.com/datasets/theresalusiana/indonesian-food) | recogniser | not stated |
| [Soto dataset v2](https://www.kaggle.com/datasets/rakadtw/soto-dataset-v2) | recogniser | CC BY-NC-SA 4.0 |
| [Padang Food](https://www.kaggle.com/datasets/faldoae/padangfood) | recogniser | ODbL |
| [Jajanan Tradisional Jawa Tengah](https://www.kaggle.com/datasets/nizamkurniawan/jajanan-tradisional-jawa-tengah) | recogniser | CC0 |
| [Folder Makanan Indonesia](https://www.kaggle.com/datasets/zulfikriedryann/folder-makanan-indonesia) | recogniser | DbCL |
| [Indonesian Food Image](https://www.kaggle.com/datasets/robertusbagaskara/indonesian-food-image) | test only | not stated |
| [Malaysian food images](https://huggingface.co/datasets/lowyisan/malaysian_food_images) | recogniser | not stated |
| [Indian Food Images](https://www.kaggle.com/datasets/iamsouravbanerjee/indian-food-images-dataset) | recogniser | own terms, see the page |
| [Food Image Classification](https://www.kaggle.com/datasets/harishkumardatalab/food-image-classification-dataset) | recogniser | CC0 |
| [30VNFoods](https://www.kaggle.com/datasets/quandang/vietnamese-foods) | recogniser | CC BY-NC-SA 4.0 |
| [Wikimedia Commons, 2,159 photos](training/commons_photos.csv) | recogniser | CC BY, CC BY-SA, CC0, public domain, GFDL; author and licence of every photo in the list |
| [Food-5K, photos without food](https://www.kaggle.com/datasets/trolukovich/food5k-image-dataset) | recogniser, detector | CC0 |
| [WorldCuisines](https://huggingface.co/datasets/worldcuisines/food-kb-v1.1) | test only | CC BY-SA 4.0 |
| [Nutrition5k](https://github.com/google-research-datasets/Nutrition5k) | weight model | CC BY 4.0 |
| [Nutrition5k, side-angle images](https://www.kaggle.com/datasets/zygmuntyt/nutrition5k-dataset-side-angle-images) | weight model | not stated |
| [SNAPMe](https://doi.org/10.15482/USDA.ADC/1528346) | weight, app test | CC BY-SA 4.0 |
| [NutritionVerse-Real](https://www.kaggle.com/datasets/nutritionverse/nutritionverse-real) | test of the weight, settings of the app | CC BY-NC-SA 4.0 |
| [USDA FNDDS 2021-2023](https://fdc.nal.usda.gov/download-datasets) | nutrition table | public domain |
| [TKPI, Indonesian food composition table](https://huggingface.co/datasets/ichsanulamal/panganku-indonesian-food-nutrition) | nutrition table | CC BY 4.0 |

`training/class_map.csv` and `training/worldcuisines_map.csv` say which class of a source is which food of our list.

## Team

| Name | Student ID |
|---|---|
| Sean Jeremy Henry Sihombing | 2802548530 |
| Josea Immanuel Dihardja | 2802543984 |
| Rheinald Hubert Zhang | 2802445936 |

Task split and status: [PLAN.md](PLAN.md) (in Indonesian).

## Licence and credits

The code is published under the AGPL-3.0, because the detector uses Ultralytics YOLO, which has this licence. Some photo collections may only be used for research and teaching, so the trained models should not be used in a commercial product.

Sample photos on the start page: "Nasi Goreng with Prawn" and "Iced lychee tea and Es teh manis" by Andy Li (Wikimedia Commons, CC0), and two photos from Food Recognition 2022 (CC0). Font: Archivo (SIL Open Font License).
