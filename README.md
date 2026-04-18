# YOLO Terminal Deployment Scaffold

This repository contains a clean, modular, and production-grade project structure for a YOLO model, designed for easy local testing and straightforward deployment on Streamlit Cloud.

## 📂 Folder Structure

```
yolo-terminal-deployment/
│
├── app.py                 # Local terminal testing script
├── streamlit_app.py       # Streamlit user interface
├── requirements.txt       # Python dependencies
├── packages.txt           # OS-level dependencies (e.g., libgl1) for Streamlit Cloud
├── README.md              # Documentation
│
├── model/                 # Contains YOLO weights and class definitions
│   ├── best.pt
│   └── labels.txt
│
├── utils/                 # Modular helper scripts
│   ├── detector.py        # YOLOModel class for loading model and predicting
│   └── visualization.py   # Code for drawing bounding boxes
│
└── assets/                # Static assets
    └── demo.png           # Demo image
```

## 🚀 How to Run Locally

### 1. Install Dependencies
Make sure you are in the `yolo-terminal-deployment` directory:
```bash
pip install -r requirements.txt
```

### 2. Run Terminal Script
Test inference quickly using the CLI:
```bash
python app.py
```
This loads `assets/demo.png`, runs the detection, prints the results in the terminal, and saves the annotated image to `output.jpg`.

### 3. Run Streamlit UI
Start the interactive local web app:
```bash
streamlit run streamlit_app.py
```

## ☁️ Streamlit Cloud Deployment Steps

1. **Push to GitHub**: Commit this entire folder structure to a public or private GitHub repository.
2. **Login to Streamlit Cloud**: Go to [share.streamlit.io](https://share.streamlit.io/) and connect your GitHub account.
3. **Deploy App**:
   - Click "New App".
   - Select your repository and branch.
   - Set the Main file path to `streamlit_app.py`.
   - Click **Deploy!**
4. **Environment setup**:
   - Streamlit will automatically install Python libraries from `requirements.txt`.
   - `packages.txt` will automatically tell Streamlit Cloud's Linux environment to install `libgl1` (necessary for OpenCV headless).
