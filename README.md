# real-time-plant-health-classifier

real-time-plant-health-classifier

🧠 Repository Description (README Intro)

A real-time computer vision system for plant classification and health detection using deep learning.

The project leverages a transfer learning approach with ResNet18 to classify plant species and health conditions, and integrates live webcam inference for real-time predictions. Designed for agricultural monitoring and edge-based deployment scenarios.

🚀 Key Features
🌱 Image Classification Model
Built using transfer learning (ResNet18)
Multi-class classification of plant species/health
Trained on curated subset of PlantVillage dataset
→ see:
🧠 Deep Learning Pipeline
PyTorch-based training pipeline
Data augmentation:
Random rotation
Horizontal flipping
GPU acceleration support (CUDA fallback)
📂 Dataset Engineering
Automated dataset splitting (train/validation)
Class-based directory structuring
→ see:
🎥 Real-Time Inference System
Live webcam integration (OpenCV)
Continuous frame prediction
Displays top-3 class probabilities in real time
→ see:
⚡ Lightweight Deployment Design
Uses ResNet18 (efficient vs heavy models)
Suitable for:
Edge devices
Embedded systems (Raspberry Pi / Jetson)
⚙️ Tech Stack
Python
PyTorch
Torchvision
OpenCV
PIL
NumPy
