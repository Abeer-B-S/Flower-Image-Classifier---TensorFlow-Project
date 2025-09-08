
# Flower Image Classifier - TensorFlow Project

This project is part of **Udacity's Intro to Machine Learning with TensorFlow Nanodegree**. The goal is to develop an **image classifier** capable of recognizing 102 types of flowers using deep learning and transfer learning, and then convert it into a **command-line application** for predicting flower types from images.

## Project Overview

The project consists of **two main parts**:

### Part 1: Building and Training the Model

* Use **TensorFlow 2.x** and a pre-trained **MobileNet** network for transfer learning.
* Load and preprocess the **Oxford Flowers 102 dataset**:

  * Resize images to the required input size.
  * Normalize pixel values.
  * Batch and shuffle datasets.
* Split the dataset into **training**, **validation**, and **testing** sets.
* Build a **feedforward classifier** on top of MobileNet:

  * Freeze the pre-trained base layers.
  * Add new output layers corresponding to 102 flower categories.
* Compile and train the model using GPU acceleration in **Udacity Workspaces**.
* Track **training and validation accuracy/loss**, and adjust hyperparameters to reduce overfitting.
* Evaluate the model on the **test set** to measure final accuracy.
* Save the trained model as a **Keras `.h5` file** for later use in predictions.

---

### Part 2: Command-Line Application

The CLI script (`predict.py`) allows users to predict flower classes from images.

**Key Features:**

* Predict the most likely flower class from an input image.
* Return the **top K predictions** with corresponding probabilities.
* Map class indices to **human-readable flower names** using a JSON file.

**Basic Usage:**

```bash
python predict.py /path/to/image saved_model.h5
```

**Optional Arguments:**

* `--top_k`: Return the top K most likely classes.
* `--category_names`: Path to a JSON file mapping class indices to flower names.

**Examples:**

```bash
# Predict top 1 class
python predict.py ./test_images/orchid.jpg saved_model.h5

# Predict top 3 classes
python predict.py ./test_images/orchid.jpg saved_model.h5 --top_k 3

# Map class indices to flower names
python predict.py ./test_images/orchid.jpg saved_model.h5 --category_names label_map.json
```

---

## Dataset

* **Dataset Name:** Oxford Flowers 102
* **Number of Classes:** 102 flower categories
* **Images per Class:** \~20 images for training per category
* **Notes:**

  * Data is too large to include in the repository.
  * Must be downloaded from Udacity Workspaces.
  * GPU is highly recommended for training; CPU-only training may not complete in reasonable time.

---

## Project Structure

```
.
├── flower_classifier.ipynb  # Jupyter notebook for model training
├── predict.py               # CLI script for flower prediction
├── workspace_utils.py       # Utilities for maintaining active sessions
├── saved_model.h5           # Example trained Keras model (not included)
├── label_map.json           # JSON mapping class indices to flower names
├── test_images/             # Sample images for testing predictions
│   ├── cautleya_spicata.jpg
│   ├── hard-leaved_pocket_orchid.jpg
│   ├── orange_dahlia.jpg
│   └── wild_pansy.jpg
└── README.md
```

---

## Usage Notes

### GPU in Udacity Workspaces

* **Enable GPU** only when training models to save allocated GPU hours.
* **Disable GPU** when not in use.
* Workspaces sessions automatically disconnect after 30 minutes of inactivity.
* Use `workspace_utils.py` to keep sessions active during long-running tasks such as model training.

### Data Persistence

* Workspace **home folder** is limited to 3 GB.
* Always save your work before toggling GPU support or resetting workspace data to prevent loss.

### Long-running Tasks

* When running long training sessions, checkpoint models frequently.
* Workspace sessions terminate after inactivity, and unsaved data may be lost.

---

## Requirements

* Python 3.7+
* TensorFlow 2.x
* Jupyter Notebook
* Python packages: `numpy`, `matplotlib`, `tensorflow_hub`, `Pillow`, `argparse`

Install dependencies via:

```bash
pip install -r requirements.txt
```

---

## Training Workflow (Part 1)

1. Open `flower_classifier.ipynb` in Jupyter Notebook.
2. Load the Oxford Flowers 102 dataset.
3. Preprocess images (resize, normalize, batch).
4. Split data into training, validation, and test sets.
5. Load pre-trained **MobileNet** and freeze its parameters.
6. Add feedforward classifier layers corresponding to 102 classes.
7. Compile and train the model using appropriate optimizer and loss functions.
8. Track training and validation metrics.
9. Evaluate the trained model on the test set.
10. Save the trained model as `saved_model.h5`.

---

## Prediction Workflow (Part 2)

1. Run the CLI script `predict.py` with an image and saved model.
2. Optional arguments allow returning top K predictions and mapping indices to names.
3. Outputs the predicted flower class and probabilities.
4. Can be tested with provided images in `test_images/`.

---
## Tips for Success

* Use **regularization techniques** to reduce overfitting.
* Optimize hyperparameters to minimize the gap between training and validation accuracy.
* Avoid overly wide dense layers to reduce model size and memory usage.
* Save checkpoints during training to avoid data loss.

---