# RetinaCare AI Web App

## Run locally (Windows PowerShell)

From the `RetinaCare-Web` project root:

```powershell
cd Web_App
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

If the virtual environment is not created yet:

```powershell
cd Web_App
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

The app expects the existing project folders (`Image_Processing`, `Model`,
`Evaluation`, `Dataset`, and `Documentation`) to be siblings of `Web_App`.

The Model Prediction page remains safely disabled until the final model artifact,
input preprocessing, and class-index mapping are confirmed.
