# VAD for Uncertainty-Aware Brain Tumor Segmentation & Boundary Refinement

A human-in-the-loop **Visual Analytics Dashboard (VAD)** for 3D brain tumor segmentation, boundary uncertainty inspection, and interactive geodesic refinement on multi-modal MRI (**BraTS 2020**).

The system integrates **BrainSegFounder** (`SwinUNETR`) for automated 3D tumor segmentation, **SiNGR** (Signed Normalized Geodesic Transform) for boundary uncertainty estimation and interactive refinement, and **Harvard-Oxford** cortical/subcortical atlases for anatomical context.

---

## Key Features

- **Multi-Modal PACS MRI Viewer**:
  - Synchronized **FLAIR**, **T1ce**, **T1**, and **T2** sequences across **Axial**, **Coronal**, and **Sagittal** planes.
  - **2×2** multi-sequence grid and **1×1** focus mode, **20%-step viewport zoom** (`100%–300%`), **1×/2×/3× cursor hover magnifier loupe**, synchronized crosshairs, mouse-wheel slice scrolling, and Window/Level controls.
- **3D Tumor Segmentation & Uncertainty**:
  - Runs **BrainSegFounder** (`SwinUNETR`) 3D inference for **Whole Tumor (WT)**, **Tumor Core (TC)**, and **Enhancing Tumor (ET)** with disk caching in `backend/.cache/`.
  - Computes **SiNG boundary uncertainty** heatmaps and identifies the **Peak Uncertainty Slice** for targeted expert review.
- **Human-in-the-Loop Geodesic Refinement**:
  - Interactive **Probability Threshold**, **Gradient Weight ($\lambda$)**, and **SiNG Margin ($\delta$)** steppers.
  - Direct on-MRI **FG Seed (`+` Tumor)** and **BG Seed (`-` Healthy)** placement to steer the geodesic solver along MRI intensity edges.
  - Live **Spatial Delta** (`+Added / -Removed` voxels) and **Baseline vs. VA-Refined** metrics (**Area $\text{cm}^2$**, **Dice %**, **IoU %**, **HD95 mm** when ground truth is available).
- **Anatomical Region Mapping & Visual Analytics**:
  - **Harvard-Oxford Cortical Lateralized + Subcortical** atlas overlay (`All`, `Cortical`, `Subcortical`) with live cursor region readout.
  - Collapsible **Brain Maps & Overlap Analytics** dock featuring a **2D Brain & Uncertainty Map**, clickable **Affected Brain Regions** risk list, rotatable **3D Glass-Brain & Uncertainty** view, and **Harvard-Oxford Overlap** bar chart.

---

## Project Structure

```text
├── backend/
│   ├── main.py                  # FastAPI server & REST endpoints
│   ├── brats_loader.py          # BraTS 2020 discovery, normalization & slicing
│   ├── brainseg_inference.py    # BrainSegFounder (SwinUNETR) 3D inference & cache
│   ├── sing_geodesic.py         # SiNG uncertainty & geodesic seed refinement
│   ├── atlas_mapper.py          # Harvard-Oxford atlas alignment & overlap summary
│   └── metrics.py               # Dice, IoU, HD95 & area delta evaluation
├── frontend/
│   ├── src/
│   │   ├── App.jsx              # Main workstation layout & state
│   │   ├── index.css            # Clinical dark workstation styling
│   │   └── components/
│   │       ├── MriViewport.jsx  # Interactive canvas, overlays, magnifier & seeds
│   │       ├── BrainViews.jsx   # 2D Brain Map, Region Risk List & 3D Glass-Brain
│   │       └── VaCharts.jsx     # Plotly anatomical overlap chart
│   ├── package.json
│   └── vite.config.js           # Vite dev server with /api proxy to :8000
├── data/                        # BraTS 2020 dataset (gitignored)
├── model/                       # BrainSegFounder weights (gitignored)
├── nilearn_data/                # Harvard-Oxford atlases (gitignored)
└── requirements.txt             # Python dependencies
```

---

## Setup Instructions

### 1. Download Dataset & Model Weights
- **BraTS 2020 Dataset**: Download from [Kaggle BraTS2020](https://www.kaggle.com/datasets/awsaf49/brats20-dataset-training-validation) and place `BraTS2020_TrainingData` and `BraTS2020_ValidationData` inside `data/`.
- **BrainSegFounder Weights**: Download `model_weights_BRATS-finetune.pt` from [smilelab/BrainSegFounder on Hugging Face](https://huggingface.co/smilelab/BrainSegFounder/tree/main) and place it inside `model/`.
- **Harvard-Oxford Atlas**: Downloaded via `nilearn` into `nilearn_data/` (FSL Harvard-Oxford 1mm cortical-lateralized and subcortical atlases).

### 2. Backend Setup (Python 3.12+)
```powershell
python -m venv .venv
.venv\Scripts\pip.exe install -r requirements.txt
```

### 3. Frontend Setup (Node.js 20+)
```powershell
cd frontend
npm install
cd ..
```

---

## Running the Application

Double-click **`start.bat`** in the project root (or run `.\start.bat` in a terminal) to launch both the FastAPI backend and Vite frontend and open the dashboard in your browser.

Or run them manually in two separate terminals:

**Terminal 1 — FastAPI Backend:**
```powershell
.venv\Scripts\uvicorn.exe backend.main:app --reload --port 8000
```

**Terminal 2 — Vite + React Frontend:**
```powershell
cd frontend
npm run dev
```

Open the URL printed by Vite (typically `http://localhost:5173`).

---

## References
- **SiNGR**: Dang et al., *SiNGR: Brain Tumor Segmentation via Signed Normalized Geodesic Transform Regression* (MICCAI).
- **BrainSegFounder**: Cox et al., *BrainSegFounder: Towards 3D Foundation Models for Neuroimage Segmentation* (`smilelab/BrainSegFounder`).
- **BraTS 2020**: Menze et al., *The Multimodal Brain Tumor Image Segmentation Benchmark (BraTS)*.
