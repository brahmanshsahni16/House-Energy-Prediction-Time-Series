# Household Appliance Energy Analysis

This project explores household appliance electricity use and demonstrates two machine learning tasks: regression to estimate short-term energy use, and clustering to check whether environmental conditions form distinct groups.

## Project files

The project is expected to contain:

```text
project/
├── energy_project.ipynb                 # Original analysis notebook
├── energy_project_explained.ipynb       # Copy with explanations before each code cell
├── KAG_Appliance_energydata.json        # Dataset used by the notebook and app
└── energy_app/                           # Extracted from energy_app.zip
    ├── app.py
    ├── train.py
    └── requirements.txt
```

Keep the dataset beside the notebook. The training script looks for the dataset in the app folder or its parent folder.

## Dataset

The supplied dataset contains 19,735 readings at ten-minute intervals, from January 11 to May 27, 2016. The prediction target is `Appliances`, measured in watt-hours (Wh). Other columns record lighting, nine indoor temperature sensors, nine indoor humidity sensors, and outdoor weather conditions. The notebook removes the randomized `rv1` and `rv2` columns.

## Run the notebook

From the folder containing the notebook and dataset, create an environment and install the analysis packages:

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install pandas numpy matplotlib seaborn scikit-learn scipy xgboost joblib jupyter
jupyter lab
```

Open `energy_project.ipynb` or `energy_project_explained.ipynb` in JupyterLab. The explained copy preserves the original code and outputs and adds Markdown explanations for each code cell and graph.

## Run the Streamlit app

Extract `energy_app.zip`, open a terminal in the extracted `energy_app` folder, and run:

```powershell
python -m pip install -r requirements.txt
python train.py
streamlit run app.py
```

The app has a **Predict** view for entering sensor readings and recent appliance history, and an **Explore** view for reviewing the test series and energy patterns. Run `python train.py` to regenerate the model and metrics from the dataset before using or reporting results.

## Analysis workflow

1. **Inspect and clean:** check dimensions, data types, missing values, and duplicate rows; remove randomized columns and sort timestamps.
2. **Explore:** study appliance-use distributions, sensor ranges, correlations, and hourly, monthly, and weekday patterns.
3. **Engineer features:** summarize indoor sensors with means, medians, standard deviations, and available-sensor counts; encode calendar cycles; add recent appliance history for regression.
4. **Regression:** compare linear and tree-based models, evaluate errors, and average tree-model predictions.
5. **Clustering:** standardize environmental and time features, then compare K-Means, DBSCAN, and Ward agglomerative clustering. Appliance use is held out during clustering and used only afterward to describe the groups.
6. **App:** use the shared feature pipeline to turn user-entered conditions and recent readings into a prediction.

## Main exploratory findings

- Appliance readings are right-skewed: the median is 60 Wh, the mean is about 97.7 Wh, and the maximum is 1,080 Wh.
- The hourly average is lowest around 03:00 (about 48 Wh) and highest around 18:00 (about 190 Wh).
- Pairwise correlations with appliance use are modest. Lighting has the largest positive correlation (about 0.197); outdoor humidity has the largest negative correlation (about -0.152).
- The tested clustering settings show weak separation by appliance-use level. K-Means and Ward silhouette scores are low; DBSCAN finds one main cluster and marks about 3.5% of the sample as noise.

## Important evaluation note

The notebook’s experimental regression section smooths the target with a centered rolling average and uses a random train/test split. The centered average includes readings after its timestamp, and a random split mixes neighboring times across the two sets. Therefore, those notebook scores are exploratory and should not be presented as true future-forecast accuracy. Use the default `train.py` workflow, which predicts the next raw ten-minute reading with chronological evaluation, when reporting forecast performance.

## Scope and limitations

The readings represent one home over roughly four and a half months, so the observed patterns may not generalize to other homes or seasons. The sensor-availability exercise simulates missing room sensors; it does not establish how real sensor failures behave. Correlation describes association and does not establish cause and effect.
