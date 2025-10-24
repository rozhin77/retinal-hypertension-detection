# Retinal Hypertension Detection using Deep Learning

A hybrid deep learning model for detecting hypertension from retinal fundus images using both eyes and patient demographic data.

## Overview

This project implements a multi-modal deep learning approach to predict hypertension from retinal images. The model combines:
- Left and right eye fundus images
- Patient demographic information (age and sex)
- MobileNetV2 backbone for efficient feature extraction

## Dataset

This project uses the **ODIR-5K (Ocular Disease Intelligent Recognition)** dataset:
- **Training Images**: Fundus photographs from both eyes
- **Labels**: Binary classification (Normal vs Hypertension)
- **Patient Data**: Age and sex information

### Dataset Structure
```
ODIR-5K/
├── data.xlsx (or full_df.csv)
├── Training Images/
│   ├── {ID}_left.jpg
│   ├── {ID}_right.jpg
│   └── ...
└── Testing Images/
    ├── {ID}_left.jpg
    ├── {ID}_right.jpg
    └── ...
```

## Model Architecture

The **HybridModel** consists of:
1. **Image Processing Branch**: 
   - MobileNetV2 (pretrained on ImageNet)
   - Processes both left and right eye images separately
   - Extracts 1280-dimensional features from each eye

2. **Patient Data Branch**:
   - Fully connected layers (2 → 64 → 32)
   - Processes age and sex information

3. **Fusion Layer**:
   - Concatenates features: 1280 (left) + 1280 (right) + 32 (patient)
   - Final classification: 2592 → 128 → 1

## Requirements

```bash
pip install torch torchvision opencv-python pandas numpy scikit-learn matplotlib openpyxl
```

### Dependencies
- Python 3.7+
- PyTorch 1.8+
- OpenCV
- pandas
- scikit-learn
- matplotlib

## Usage

### 1. Prepare the Dataset
Ensure your dataset follows the ODIR-5K structure with:
- `data.xlsx` or `full_df.csv` containing labels
- Image files named as `{ID}_left.jpg` and `{ID}_right.jpg`

### 2. Update Paths
Edit the paths in the script to match your dataset location:
```python
root_dir = '/path/to/ODIR-5K'
```

### 3. Train the Model
```bash
python main.py
```

### 4. Model Output
The script will:
- Train for 10 epochs
- Save the model as `retinal_hypertension_model.pth`
- Generate evaluation metrics and plots

## Training Details

- **Optimizer**: Adam (lr=0.001)
- **Loss Function**: BCEWithLogitsLoss with class weighting
- **Scheduler**: StepLR (step_size=5, gamma=0.1)
- **Batch Size**: 16
- **Epochs**: 10
- **Train/Test Split**: 80/20

## Evaluation Metrics

The model is evaluated using:
- **Accuracy**: Overall classification accuracy
- **AUC-ROC**: Area under the ROC curve
- **Confusion Matrix**: Visual representation of predictions

### Output Files
- `retinal_hypertension_model.pth`: Trained model weights
- `confusion_matrix.png`: Confusion matrix visualization
- `metrics_bar.png`: Bar chart of accuracy and AUC

## Results

The model provides predictions with:
- Binary classification (Normal vs Hypertension)
- Performance metrics visualization
- Both eyes considered for more robust predictions

## Features

- ✅ Dual-eye processing for comprehensive analysis
- ✅ Integration of patient demographic data
- ✅ Class imbalance handling with weighted loss
- ✅ Efficient MobileNetV2 backbone
- ✅ Comprehensive evaluation metrics
- ✅ Visualization of results

## Future Improvements

- [ ] Add data augmentation techniques
- [ ] Implement k-fold cross-validation
- [ ] Experiment with other architectures (ResNet, EfficientNet)
- [ ] Add attention mechanisms
- [ ] Support for multi-class classification
- [ ] Deploy as a web application

## License

This project is open-source and available under the MIT License.

## Acknowledgments

- ODIR-5K dataset providers
- PyTorch team for the deep learning framework
- MobileNetV2 authors for the efficient architecture

## Contact

For questions or contributions, please open an issue or submit a pull request.

---

**Note**: This model is for research purposes only and should not be used for clinical diagnosis without proper validation and regulatory approval.