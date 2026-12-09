\# CropGuard AI



Upload a leaf photo and get the crop, the disease, how severe it is, and the yield risk, using live weather for your location.



\## What it does

\- \*\*Disease detection:\*\* MobileNetV2 transfer learning on the PlantVillage dataset (38 classes). The crop is read from the predicted label, so no crop selection is needed.

\- \*\*Severity estimation:\*\* OpenCV HSV segmentation measures the damaged leaf area.

\- \*\*Yield risk:\*\* a transparent rule-based estimate from severity, live weather (Open-Meteo) and optional soil pH.

\- \*\*Web app:\*\* multi-page HTML/CSS/JS frontend served by a Flask API.



\## Results

\- Validation accuracy on PlantVillage: \*\*XX%\*\* (replace with your number from Colab)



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



\## Limitations (honest notes)

\- PlantVillage photos are taken on plain backgrounds, so accuracy on real field photos is lower.

\- Severity is colour-based and can be affected by lighting and pale-yellow disease symptoms.

\- Yield risk is a rule-based decision-support estimate, not a trained yield forecast.

\- Rice and some crops have limited disease coverage in the dataset.



\## Tech stack

Python, TensorFlow/Keras, OpenCV, Flask, HTML, CSS, JavaScript, Open-Meteo API

