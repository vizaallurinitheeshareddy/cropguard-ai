\# CropGuard AI

**Live demo:** https://vizaallurinitheeshareddy.github.io/cropguard-ai/ (runs entirely in your browser; the first analysis takes up to 30 seconds while the model loads)



Upload a leaf photo and get the crop, the disease, how severe it is, and the yield risk, using live weather for your location.



\## What it does

\- \*\*Disease detection:\*\* MobileNetV2 transfer learning on the PlantVillage dataset (38 classes). The crop is read from the predicted label, so no crop selection is needed.

\- \*\*Severity estimation:\*\* OpenCV HSV segmentation measures the damaged leaf area.

\- \*\*Yield risk:\*\* a transparent rule-based estimate from severity, live weather (Open-Meteo) and optional soil pH.

\- \*\*Web app:\*\* multi-page HTML/CSS/JS frontend served by a Flask API.



\## Results

\- Validation accuracy: \*\*95.76%\*\* on a random 80/20 split of PlantVillage (10,861 images, 38 classes).

\- This is likely optimistic for real field photos, because PlantVillage images are taken on plain backgrounds.



\## Run it locally

&#x20;   python -m venv venv

&#x20;   venv\\Scripts\\Activate.ps1

&#x20;   pip install -r requirements.txt

&#x20;   python backend\\app.py



Then open http://127.0.0.1:5000



\## Project structure

&#x20;   backend/    Flask app, severity estimator, yield risk model

&#x20;   frontend/   index.html (the web app)

&#x20;   models/     disease.keras and class\_names.json

&#x20;   data/       sample leaf images



\## Limitations

\- Accuracy on real field photos is lower than on lab-style PlantVillage images.

\- Severity is colour-based and can be affected by lighting and by pale-yellow symptoms.

\- Yield risk is a rule-based decision-support estimate, not a trained yield forecast.

\- Some crops have limited disease coverage in the dataset.



\## Tech stack

Python, TensorFlow/Keras, OpenCV, Flask, HTML, CSS, JavaScript, Open-Meteo API


## Screenshots

### Home
![Home page](docs/home.png)

### Diseased leaf: Tomato Late blight
![Late blight result](docs/blight.png)

### Healthy leaf
![Healthy leaf result](docs/healthy.png)
