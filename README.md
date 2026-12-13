# Project 05 — Streamlit Interactive ML Web App

## What this project does
A small interactive web app that loads a trained Scikit-Learn Decision Tree model and predicts an Iris flower species from four slider inputs.

## Project files
- `app.py` — Streamlit user interface with sliders and prediction display.
- `iris_decision_tree.joblib` — saved trained model and feature metadata.
- `train_model.py` — script to train and save the model again.
- `requirements.txt` — Python dependencies.
- `submission_notes.txt` — text for the internship portal.

## Run on your laptop
1. Extract the ZIP folder.
2. Install Python (if it is not already installed).
3. Open Terminal / Command Prompt inside this project folder.
4. Install the dependencies:

   ```bash
   python -m pip install -r requirements.txt
   ```

5. If the model file is missing or you want to retrain it, run:

   ```bash
   python train_model.py
   ```

6. Start the web app:

   ```bash
   python -m streamlit run app.py
   ```

7. Streamlit will show a local URL, usually `http://localhost:8501`. Open it in your browser.
8. Move the sliders and click **Predict Iris Species** to see the prediction and model probabilities.

## Deployment
This folder is ready to deploy to a Streamlit hosting service such as Streamlit Community Cloud, subject to account and platform requirements. Push the project files to a GitHub repository, then create a new app on Streamlit Community Cloud and select `app.py` as the entry point. Do not upload private credentials or personal data.

## Important
The saved model is a demonstration model trained on the built-in Iris dataset. The displayed probabilities are model estimates, not guarantees. Run the app locally and verify it before submitting. A local run is not the same as a public deployment; only provide a live app URL if you have actually deployed it.
