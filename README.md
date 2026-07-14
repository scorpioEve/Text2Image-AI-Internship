# 🎨 Text2Image AI Internship Project

A complete implementation of a **GAN-based Text-to-Image Generation Pipeline** developed as part of an AI Internship. This repository demonstrates the progression from dataset analysis and text preprocessing to conditional image generation using Generative Adversarial Networks (GANs) with self-attention.

---

# 📌 Project Objectives

This project covers the following internship tasks:

- Analyze a public image-caption dataset.
- Preprocess textual descriptions into embeddings.
- Build a Conditional GAN (CGAN).
- Improve the GAN using Self-Attention.
- Generate images from textual prompts.
- Integrate everything into a complete Text-to-Image pipeline.

---

# 🏗️ Project Structure

```text
Text2Image-AI-Internship/
│
├── data/
│   ├── Flickr8k/
│   └── ShapeDataset/
│
├── outputs/
│
├── shared/
│   ├── datasets/
│   ├── embeddings/
│   ├── preprocessing/
│   ├── utils/
│   └── visualization/
│
├── task1_dataset_analysis/
│
├── task2_text_preprocessing/
│
├── task3_cgan/
│
├── task4_attention_gan/
│
├── task5_text_conditioned_gan/
│
├── task6_complete_pipeline/
│
├── requirements.txt
│
├── README.md
│
└── .gitignore
```

---

# 🚀 Internship Tasks

## ✅ Task 1 — Dataset Analysis

**Objective**

Analyze a public image-caption dataset and understand its structure.

### Features

- Dataset loading
- Caption analysis
- Dataset statistics
- Image resolution analysis
- Sample visualization

**Dataset**

- Flickr8k Dataset

---

## ✅ Task 2 — Text Preprocessing & Embedding Generation

**Objective**

Convert textual descriptions into machine-readable embeddings.

### Features

- Text Cleaning
- Tokenization
- Sentence Transformer Embeddings
- Embedding Generation
- Save embeddings for future tasks

**Model**

- all-MiniLM-L6-v2

---

## ✅ Task 3 — Conditional GAN (CGAN)

**Objective**

Generate images conditioned on class labels.

### Features

- Generator
- Discriminator
- Conditional Labels
- Training Pipeline
- Image Generation

**Dataset**

Synthetic Shape Dataset

Classes

- Circle
- Square
- Triangle

---

## ✅ Task 4 — Self-Attention GAN

**Objective**

Improve image generation quality using Self-Attention.

### Features

- Self-Attention Layer
- Improved Generator
- Improved Discriminator
- Better Feature Learning
- Training Pipeline

---

## ✅ Task 5 — Text Conditioned Image Generation

**Objective**

Generate images using textual prompts.

### Pipeline

```
User Prompt

↓

Sentence Transformer

↓

Text Embedding

↓

Prompt Mapper

↓

Attention GAN

↓

Generated Image
```

Example prompts

```
Draw a circle

Generate a square

Create a triangle
```

---

## ✅ Task 6 — Complete Text-to-Image Pipeline

**Objective**

Integrate every component into one complete pipeline.

### Complete Workflow

```
User Prompt

↓

Text Cleaning

↓

Text Encoding

↓

Embedding Generation

↓

Prompt Mapping

↓

Attention GAN

↓

Generated Image
```

---

# 🛠️ Technologies Used

- Python
- PyTorch
- Torchvision
- Hugging Face Transformers
- Sentence Transformers
- Matplotlib
- NumPy
- Pillow
- OpenCV
- tqdm

---

# 📂 Datasets Used

### Flickr8k

Used for

- Caption Analysis
- Text Embeddings
- Dataset Statistics

---

### Synthetic Shape Dataset

Used for

- Conditional GAN
- Attention GAN

Classes

- Circle
- Square
- Triangle

---
# 📦 Dataset Availability

The project uses the **Flickr8k Dataset** and a **Synthetic Shape Dataset** for experimentation and model development.

Due to GitHub repository size and storage limitations, **only a partial version of the datasets is included in this repository**. The uploaded data is intended to demonstrate the project structure and allow users to understand the preprocessing and training pipeline.

The complete datasets are available through the Google Drive link below:

**Dataset Download:**  
**Google Drive:** <PASTE_YOUR_GOOGLE_DRIVE_LINK_HERE>

Contents of the Drive folder:
- Flickr8k Dataset (Complete)
- Synthetic Shape Dataset
- Additional resources (if applicable)

> **Note:** The repository contains only a representative subset of the datasets to comply with GitHub storage constraints. All code has been developed and tested using the complete datasets available in the provided Google Drive link.

# ⚙️ Installation

Clone the repository

```bash
git clone https://github.com/scorpioEve/Text2Image-AI-Internship.git
```

Move into the project

```bash
cd Text2Image-AI-Internship
```

Install dependencies

```bash
pip install -r requirements.txt
```

---

# ▶️ Running the Project

## Task 1

```bash
python -m task1_dataset_analysis.analyze_dataset
```

---

## Task 2

```bash
python -m task2_text_preprocessing.preprocess
```

---

## Task 3

Train

```bash
python -m task3_cgan.trainer
```

Inference

```bash
python -m task3_cgan.inference
```

---

## Task 4

Train

```bash
python -m task4_attention_gan.trainer
```

Inference

```bash
python -m task4_attention_gan.inference
```

---

## Task 5

Text Encoder

```bash
python -m task5_text_conditioned_gan.text_encoder
```

Mapper

```bash
python -m task5_text_conditioned_gan.mapper
```

Inference

```bash
python -m task5_text_conditioned_gan.inference
```

---

## Task 6

```bash
python -m task6_complete_pipeline.app
```

---

# 📊 Results

The project demonstrates:

- Dataset understanding
- Text preprocessing
- Text embedding generation
- Conditional image generation
- Self-Attention enhanced GAN
- Text-conditioned image generation
- End-to-end text-to-image pipeline

---

# 📌 Future Improvements

- Train on larger datasets such as COCO or Oxford-102 Flowers.
- Replace the synthetic shape dataset with real-world image datasets.
- Add Cross-Attention for stronger text-image alignment.
- Support additional object categories and attributes.
- Improve image resolution using advanced GAN architectures.

---

# ⚠️ Current Limitations

- The GAN is trained only on **three synthetic classes**:
  - Circle
  - Square
  - Triangle
- Prompts are mapped to these known classes using text embeddings.
- Attributes such as color, size, and texture are **not learned** because they are not present in the training dataset.

---

# 👨‍💻 Author

**Kartik Singh Rautela**

B.Tech Computer Science Engineering (AI & ML)

AI Internship Project

---

# 📄 License

This project is developed for educational and internship purposes.
