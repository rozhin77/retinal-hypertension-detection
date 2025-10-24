import pandas as pd
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import models
from torch.utils.data import DataLoader, Dataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score, confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt
import os

# 1. Set paths
root_dir = '/content/extracted_folder/ODIR-5K/ODIR-5K'
data_file = os.path.join(root_dir, 'data.xlsx')  # or 'full_df.csv'
train_img_dir = os.path.join(root_dir, 'Training Images')
test_img_dir = os.path.join(root_dir, 'Testing Images')

# Check file existence
print("Checking files:")
print(f"Does data.xlsx exist? {os.path.exists(data_file)}")
print(f"Training Images: {len([f for f in os.listdir(train_img_dir) if f.endswith('.jpg')])} files")
print(f"Testing Images: {len([f for f in os.listdir(test_img_dir) if f.endswith('.jpg')])} files")

# 2. Read labels
if os.path.exists(os.path.join(root_dir, 'full_df.csv')):
    data_file = os.path.join(root_dir, 'full_df.csv')
    df = pd.read_csv(data_file)
else:
    df = pd.read_excel(data_file)

# Check columns
print("\nData file columns:", df.columns.tolist())

# Filter only Normal (N=1) and Hypertension (H=1)
df_filtered = df[df['N'].isin([1]) | df['H'].isin([1])].copy()

# Filter rows where both left and right images exist
def check_images_exist(row, img_dir):
    left_img = f"{row['ID']}_left.jpg"
    right_img = f"{row['ID']}_right.jpg"
    return os.path.exists(os.path.join(img_dir, left_img)) and os.path.exists(os.path.join(img_dir, right_img))

df_filtered = df_filtered[df_filtered.apply(lambda row: check_images_exist(row, train_img_dir), axis=1)]

# Convert gender
df_filtered['Patient Sex'] = df_filtered['Patient Sex'].map({'Male': 0, 'Female': 1, 'male': 0, 'female': 1, np.nan: 0})

# Check count and class balance
print(f"\nFiltered data count (with both eyes): {len(df_filtered)}")
print("Class distribution:")
print(df_filtered[['N', 'H']].sum())
print("Sample 5 rows:", df_filtered[['ID', 'Patient Age', 'Patient Sex', 'N', 'H']].head().to_string())

# 3. Dataset class (now with both eyes)
class ODIRDataset(Dataset):
    def __init__(self, df, img_dir):
        self.df = df
        self.img_dir = img_dir

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        # Load left eye
        left_name = f"{row['ID']}_left.jpg"
        left_path = os.path.join(self.img_dir, left_name)
        left_img = cv2.imread(left_path)
        left_img = cv2.resize(left_img, (224, 224)) / 255.0
        left_img = left_img.transpose(2, 0, 1)

        # Load right eye
        right_name = f"{row['ID']}_right.jpg"
        right_path = os.path.join(self.img_dir, right_name)
        right_img = cv2.imread(right_path)
        right_img = cv2.resize(right_img, (224, 224)) / 255.0
        right_img = right_img.transpose(2, 0, 1)

        label = 1 if row['H'] == 1 else 0  # 0=Normal, 1=Hypertension
        patient_data = [row['Patient Age'], row['Patient Sex']]

        return (torch.tensor(left_img, dtype=torch.float32),
                torch.tensor(right_img, dtype=torch.float32),
                torch.tensor(patient_data, dtype=torch.float32),
                torch.tensor(label, dtype=torch.float32))

# 4. Data preparation
dataset = ODIRDataset(df_filtered, train_img_dir)
train_idx, test_idx = train_test_split(range(len(dataset)), test_size=0.2, random_state=42)
train_dataset = torch.utils.data.Subset(dataset, train_idx)
test_dataset = torch.utils.data.Subset(dataset, test_idx)
train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)

# 5. Hybrid model (now with two images)
class HybridModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.image_model = models.mobilenet_v2(pretrained=True)
        self.image_model.classifier = nn.Identity()  # 1280-dimensional output
        self.patient_fc = nn.Sequential(nn.Linear(2, 64), nn.ReLU(), nn.Linear(64, 32))
        # fusion: 1280 (left) + 1280 (right) + 32 (patient)
        self.fusion = nn.Sequential(nn.Linear(1280 * 2 + 32, 128), nn.ReLU(), nn.Linear(128, 1))

    def forward(self, images_left, images_right, patient_data):
        left_features = self.image_model(images_left)
        right_features = self.image_model(images_right)
        pat_features = self.patient_fc(patient_data)
        combined = torch.cat([left_features, right_features, pat_features], dim=1)
        return self.fusion(combined)

# 6. Training
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = HybridModel().to(device)

# Class weighting for balance
class_counts = df_filtered[['N', 'H']].sum().values
class_weights = torch.tensor([1.0 / class_counts[0], 1.0 / class_counts[1]], dtype=torch.float32).to(device)
criterion = nn.BCEWithLogitsLoss(pos_weight=class_weights[1] / class_weights[0])

optimizer = optim.Adam(model.parameters(), lr=0.001)
scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.1)

for epoch in range(10):
    model.train()
    running_loss = 0.0
    for images_left, images_right, patient_data, labels in train_loader:
        images_left, images_right, patient_data, labels = images_left.to(device), images_right.to(device), patient_data.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images_left, images_right, patient_data).squeeze()
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
    scheduler.step()
    print(f'Epoch {epoch+1}, Loss: {running_loss / len(train_loader):.4f}')

torch.save(model.state_dict(), 'retinal_hypertension_model.pth')

# 7. Evaluation
model.eval()
all_preds = []
all_labels = []

with torch.no_grad():
    for images_left, images_right, patient_data, labels in test_loader:
        images_left, images_right, patient_data = images_left.to(device), images_right.to(device), patient_data.to(device)
        outputs = model(images_left, images_right, patient_data).squeeze()
        preds = torch.sigmoid(outputs).cpu().numpy() > 0.5
        all_preds.extend(preds)
        all_labels.extend(labels.cpu().numpy())

acc = accuracy_score(all_labels, all_preds)
auc = roc_auc_score(all_labels, all_preds)
print(f'Accuracy: {acc:.2f}, AUC: {auc:.2f}')

# 8. Visualizations
# Confusion Matrix
cm = confusion_matrix(all_labels, all_preds)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Normal', 'Hypertension'])
disp.plot(cmap='Blues')
plt.title('Confusion Matrix for Hypertension Prediction')
plt.savefig('confusion_matrix.png')
plt.close()

# Bar Chart
metrics = {'Accuracy': acc, 'AUC': auc}
plt.figure(figsize=(6, 4))
plt.bar(metrics.keys(), metrics.values(), color=['#36A2EB', '#FF6384'])
plt.title('Model Performance for Hypertension Prediction')
plt.ylim(0, 1)
plt.savefig('metrics_bar.png')
plt.close()

print("Plots saved: confusion_matrix.png and metrics_bar.png")