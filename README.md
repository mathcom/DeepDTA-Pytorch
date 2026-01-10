# DeepDTA-PyTorch: Modernized Drug-Target Affinity Prediction

This repository provides a modernized **PyTorch** implementation of **DeepDTA**, a deep learning-based model for predicting drug-target binding affinity. This project migrates the original implementation from TensorFlow 1.15/Keras to a containerized, MLOps-ready PyTorch environment suitable for modern GPU architectures.

---

## 🔬 Citation & Reference

The core algorithm and model architecture are based on the following publication:

> **Öztürk, Hakime, Arzucan Özgür, and Elif Ozkirimli. "DeepDTA: deep drug–target binding affinity prediction." Bioinformatics 34.17 (2018): i821-i829.**

The original source code (Keras) can be found at [hakyuz/DeepDTA](https://github.com/hakyuz/DeepDTA).

---

## 🚀 Key Features

* **PyTorch Migration**: Fully converted from legacy Keras to PyTorch 2.x, optimized for Ampere and newer GPU architectures.
* **Dockerized MLOps**: Integrated Docker Compose setup for one-click environment deployment, including GPU-accelerated JupyterLab and TensorBoard.
* **Real-time Monitoring**: Built-in TensorBoard support to monitor Training Loss, Validation Loss, and Concordance Index ($CI$) in real-time.
* **Persistent Storage**: Configured Volume Mounts to ensure that model checkpoints and logs are saved directly to the host machine.
* **Data Reproducibility**: Strict schema enforcement for datasets to ensure consistent training results across different folds.

---

## 🏗 Model Architecture

DeepDTA utilizes two parallel 1D-CNN branches to extract features from drug SMILES strings and protein sequences.

![DeepDTA Architecture](./figs/overview.png)

* **Drug Branch**: Processes SMILES strings through three 1D-CNN layers to capture chemical motifs.
* **Protein Branch**: Processes protein sequences through three 1D-CNN layers to identify functional domains.
* **Prediction Head**: Features from both branches are fused via concatenation and passed through Fully Connected layers to predict the final affinity score.

---

## 📂 Project Structure

```text
├── data/               # Raw and processed datasets (DAVIS, KIBA, etc.)
├── ckpt/               # Saved model checkpoints (.pt)
├── logs/               # TensorBoard event files
├── figs/               # Documentation assets (overview.png)
├── models/
│   ├── network.py      # PyTorch model definition
│   └── dataset.py      # Dataset and DataLoader implementation
├── trainer.py          # High-level training and evaluation logic
├── Dockerfile          # Container environment specification
└── docker-compose.yml  # Multi-container orchestration
```

---

## 📊 Data Preparation
The model expects a fold-based directory structure within the data/ folder.

### Directory Structure (Example: DAVIS)
```text
data/
└── DAVIS/
    ├── fold1/
    │   ├── train.csv
    │   ├── test.csv
    │   └── valid.csv
    ├── fold2/
    │   └── ...
    └── fold5/
        └── ...
```

### CSV Column Schema
Each .csv file must contain the following columns:
| Column Name | Description | Data Type |
|---|---|---|
| Compound | Drug identifier or common name. | String |
| target_sequence | Full amino acid sequence of the protein. | String |
| compound_iso_smiles | Isomeric SMILES of the drug compound. | String |
| affinity | Binding affinity value (e.g., $pK_d$). | Float |

---

##🛠 Setup & Training

### 1. Launch Environment
Ensure you have the NVIDIA Container Toolkit installed. Build and start the services:
```Bash
# Create necessary local directories
mkdir -p data ckpt logs

# Launch JupyterLab and TensorBoard
docker compose up -d
```

### 2. Access Services
- JupyterLab: `http://localhost:8888` (No token required by default)
- TensorBoard: `http://localhost:6006`

### 3. Training Example
Initialize the `Trainer` and start the process within a Jupyter notebook:
```Python
from models.network import DeepDTANet
from trainer import Trainer

# Initialize components
model = DeepDTANet(params, num_filters=32, ...)
trainer = Trainer(model, optimizer, criterion, device, log_dir='./logs')

# Start Training with Early Stopping
trainer.train(train_loader, valid_loader, n_epochs=100, patience=15)
```

---

## 📝 Performance Metric: Concordance Index ($CI$)
The model's ranking performance is measured using the Concordance Index ($CI$):

$$CI = \frac{1}{Z} \sum_{y_i > y_j} h(f_i - f_j)$$

where $f_i$ is the prediction for the larger actual affinity $y_i$, and $h(x)$ is the step function.
