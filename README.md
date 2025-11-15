🐱 Cat vs. Dog 🐶 Image Classifier
A simple web application built with Streamlit that uses a Convolutional Neural Network (CNN) to classify uploaded images as either a cat or a dog.

(Pro-tip: Record a short GIF of you using the app and save it as demo.gif in your repository. This is much more impressive than a static screenshot!)

📖 About This Project
This project is an end-to-end deep learning application that demonstrates the full lifecycle of a computer vision model:

- **Model Training:** A Convolutional Neural Network (CNN) was built and trained using TensorFlow 2/Keras. It was trained on the Kaggle "Dogs vs. Cats" dataset to learn the features that differentiate the two animals.

- **Web Application:** An interactive frontend was built using Streamlit. This UI allows a user to easily upload their own image.

- **Inference:** The Streamlit app loads the pre-trained model (.h5 file), preprocesses the uploaded image to match the model's input requirements, and serves a real-time prediction.

🛠️ Tech Stack
- Python 3.8 or newer
- Streamlit: For the interactive web UI
- TensorFlow / Keras: For building and training the CNN
- Pillow (PIL): For image processing
- NumPy: For numerical operations

🚀 Getting Started
You can run this application on your local machine by following these steps.

1. Prerequisites
- Python 3.8 or newer
- pip (Python package installer)
- git (for cloning the repository)

2. Installation
Clone the repository:

```bash
git clone https://github.com/[your-username]/[your-repo-name].git
cd [your-repo-name]
```

**Create and activate a virtual environment (Recommended):**

```bash
# For Mac/Linux
python3 -m venv venv
source venv/bin/activate

# For Windows
python -m venv venv
.\venv\Scripts\activate
```
Install the required dependencies:

```bash
pip install -r requirements.txt
```

**Get the trained model:** The trained model (`cats_vs_dogs_classifier.h5`) is required to run the app. The model file should be located at `ml-classifier/cats_vs_dogs_classifier.h5`.

**Option 1 (Run training):** Run the training script yourself to generate the model file:

```bash
# Navigate to the ml-classifier directory
cd ml-classifier

# This will take time! The script will train the model and save it as cats_vs_dogs_classifier.h5
python train.py
```

**Option 2 (Download):** Download the pre-trained `cats_vs_dogs_classifier.h5` file from [ADD A LINK TO YOUR MODEL FILE HERE] and place it in the `ml-classifier/` directory. (You can upload the .h5 file to GitHub Releases or Google Drive).

3. Running the App
Once all dependencies and the model file are in place, run the Streamlit app from the root directory:

```bash
streamlit run app.py
```

This will automatically open the application in your default web browser at `http://localhost:8501`.

**Note:** Make sure the model file exists at `ml-classifier/cats_vs_dogs_classifier.h5` before running the app. The app will load the model from this location.