# Fruit Freshness Checker

Deep learning-based application jo Python aur TensorFlow se fruit images ko **Fresh** ya **Rotten** classify karta hai. Ek trained CNN model image analyze karke freshness predict karta hai.

## Features

- CNN-based binary image classification (Fresh / Rotten)
- Dataset download, cleaning, fixing aur train/val split ke scripts
- Alag-alag training scripts (baseline aur stronger model)
- GUI se single image upload karke prediction
- Auto prediction script folder/images ke liye
- Pre-trained model included (`.keras` aur `.h5`)

## Tech Stack

- Python 3.x
- TensorFlow / Keras
- NumPy, Pillow
- <GUI library, e.g. Tkinter>

## Project Structure

```
Fruit-Freshness-Checker/
├── dataset/                 # Train / validation images
├── download_dataset.py      # Dataset download
├── download_images.py       # Extra images download
├── clean_dataset.py         # Corrupt/invalid images remove
├── fix_dataset.py           # Dataset structure fix
├── split_dataset.py         # Train/validation split
├── check_classes.py         # Class labels verify
├── train_model.py           # Baseline CNN training
├── train_strong_model.py    # Stronger model training
├── strong_train.py          # Improved training pipeline
├── train_final_model.py     # Final model training
├── auto_predict.py          # Automatic prediction
├── fruit_gui.py             # GUI application
├── fruit_model.keras        # Trained model (Keras format)
└── fruit_model.h5           # Trained model (H5 format)
```

## Installation

```bash
git clone https://github.com/ajinesh703/Fruit-Freshness-Checker.git
cd Fruit-Freshness-Checker
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install tensorflow numpy pillow
```

## Usage

**1. Dataset prepare karo (optional, agar retrain karna hai)**

```bash
python download_dataset.py
python clean_dataset.py
python fix_dataset.py
python split_dataset.py
python check_classes.py
```

**2. Model train karo (optional)**

```bash
python train_final_model.py
```

**3. GUI chalao**

```bash
python fruit_gui.py
```

**4. Auto prediction**

```bash
python auto_predict.py
```

## Model

- Architecture: CNN (TensorFlow/Keras)
- Task: Binary classification: Fresh vs Rotten
- Input: Fruit image
- Output: Predicted class with confidence
- Accuracy: <add your validation accuracy>

## Dataset

<Dataset source aur link yahan add karo>

## Future Improvements

- Multi-class support (fruit type + freshness)
- Web app deployment (Streamlit / Flask)
- Transfer learning (MobileNet / EfficientNet)
- Real-time webcam detection

## Author

**Ajinesh Pratap Singh**
GitHub: [@ajinesh703](https://github.com/ajinesh703)
