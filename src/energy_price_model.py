# Day-Ahead Energy Price Forecasting & Scenario Analysis
# Dataset: https://www.kaggle.com/datasets/nicholasjhana/energy-consumption-generation-prices-and-weather
# Download energy_dataset.csv and place it in the data/ folder before running.
#Energy Transition 

# Import basic packages
import pandas as pd
import numpy as np

# Import plotting tools
import seaborn as sns
import matplotlib.pyplot as plt
from textwrap import wrap

# Model Creation, Import all necessary models you would like to fit your assessments to
from sklearn.linear_model import (
LinearRegression, Ridge, Lasso
)
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.inspection import PartialDependenceDisplay

# Import error assessment tools
from sklearn.metrics import r2_score, mean_absolute_percentage_error
from sklearn.model_selection import GridSearchCV#, RandomizedSearchCV, RandomizedSearchCV

# Load data into script
energy = pd.read_csv("data/energy_dataset.csv", parse_dates=['time'], index_col='time')

# Take a look at the summary statistics through methods
summary_energy = energy.describe()
info_energy = energy.info()

# Rename columns by replacing all - or blank space with _
energy.columns = energy.columns.str.replace(' ','_').str.replace('-','_')

# Listing all the names of the features for plotting
feature_names_initial = energy.columns.tolist()

# Violin plots to visualize distributions of different features
plt.figure(figsize=(60, 30))
for i, feature in enumerate(feature_names_initial):
    plt.subplot(4,8,i+1)
    sns.violinplot(x=feature,data=energy)
    wrapped_title = '\n'.join(wrap(feature, width=10))  # Adjust width as needed
    plt.title(wrapped_title, fontsize=20)
    plt.tight_layout()
plt.show()

# Set datetime as the index for filter.
energy.index = pd.to_datetime(energy.index, utc=True)

# Remove columns with a zero value or that give off too much/too little information
columns_to_drop = ['price_day_ahead',
     'forecast_wind_offshore_eday_ahead',
     'forecast_wind_onshore_day_ahead',
     'forecast_solar_day_ahead',
     'total_load_forecast',
     'generation_marine',
     'generation_geothermal',
     'generation_fossil_peat',
     'generation_wind_offshore',
     'generation_fossil_oil_shale',
     'generation_fossil_coal_derived_gas',
     'generation_hydro_pumped_storage_aggregated']
energy_cleaned = energy.drop(columns_to_drop, axis = 1)

# Create a new list of feature names, not including the columns we have dropped
feature_names = energy_cleaned.columns.tolist()

# Averaging graphic to understand the trend line of the target variable.
price_avg = energy['price_actual'].rolling(window=120).mean().fillna(method='bfill')

plt.figure(figsize=(12, 6))
plt.plot(energy.index, price_avg, label='120-Point Rolling Avg', color='orange', linewidth=2)
plt.scatter(energy.index, energy['price_actual'], label='Actual Price', alpha=0.4, color='blue', s=10)
# Adding a legend and labels
plt.legend()
plt.xlabel('Time')
plt.ylabel('Price')
plt.title('Price and 120-Point Rolling Average')
plt.grid(True)
plt.xticks(rotation=45)
plt.show()

# Call for a histogram and visualize with red hues (because I like red)
plt.figure(figsize=(20,20))
sns.histplot(energy, x = 'price_actual', kde=False, color="skyblue", edgecolor="black")

# Apply a red hues colormap for a "red rainbow" effect
for i, patch in enumerate(plt.gca().patches):
    patch.set_facecolor(plt.cm.Reds(i / len(plt.gca().patches)))
plt.show()

# Visualization of data correlation
# Call for a Pearson correlation, print the values; and then visualize
correlations = energy_cleaned.corr(method='pearson')
print(correlations['price_actual'].sort_values(ascending=False).to_string())
plt.figure(figsize=(15,15))
sns.heatmap(round(energy_cleaned.corr(),1),annot=True,cmap='coolwarm',linewidth=0.9)

# Remove columns that shown signs of multicolinearity or causing overfitting, again update your list of feature names,
# This time overwritting the previous one
columns_to_drop = ['generation_fossil_brown_coal/lignite']
                   # 'generation_hydro_pumped_storage_consumption',
                   # 'generation_solar',
                   # 'generation_wind_onshore',
                   # 'generation_biomass',
                   # 'generation_other'
energy_cleaned = energy_cleaned.drop(columns_to_drop, axis = 1)
feature_names = energy_cleaned.columns.tolist()

# Plot violins of cleaned data
plt.figure(figsize=(20,20))
for i, feature in enumerate(feature_names):
    plt.subplot(7,3,i+1)
    sns.violinplot(x=feature,data=energy_cleaned)
    plt.title(f'Violin plot for {feature}')
    plt.tight_layout()
plt.show()

info_energy_cleaned = energy_cleaned.info()

# Impute missing values
energy_mean = energy_cleaned.copy(deep=True)
mean_imputer = SimpleImputer(strategy='mean')
energy_mean.iloc[:,:] = mean_imputer.fit_transform(energy_mean)

info_energy_mean = energy_mean.info()

# Target variable
target = 'price_actual'

# Create your feature set(X) as well as target set(y)
X, y = energy_mean.drop(columns=target), energy_mean[target]

X_train_full, X_test, y_train_full, y_test = train_test_split(X, y, test_size=0.15, random_state=1)
X_train, X_val, y_train, y_val = train_test_split(X_train_full, y_train_full, test_size=0.1765, random_state=1)

# Assure that the distributions are all similar
descriptors_target = pd.DataFrame({
    'Train': y_train.describe(),
    'Validation': y_val.describe(),
    'Test': y_test.describe()
})

# Define models to test
models = {
    'Linear Regression': LinearRegression(),
    'Ridge Regression': Ridge(),
    'Lasso Regression': Lasso(),
    'Random Forest': RandomForestRegressor(n_estimators=100, max_depth= 20, random_state=42),
    'DecisionTree': DecisionTreeRegressor(random_state=1)
#    'XGBoost': XGBRegressor(random_state=1)
}

param_grids = {
    #'Random Forest': {'n_estimators': [100, 200], 'max_depth': [10, 20]},
    #'DecisionTree': {'max_depth': [5, 10, 15]}
}

# Model Evaluation Code
results = {}
predictions = {}
feature_importances = {}

# Iterate over the models dictionary
for model_name, model in models.items():
    try:

        if model_name in param_grids and param_grids[model_name] is not None:
            print(f"Performing Grid Search for {model_name}...")

            grid_search = GridSearchCV(estimator=model, param_grid = param_grids[model_name], cv = 6, scoring='neg_mean_squared_error', verbose=1, n_jobs=-1)
            grid_search.fit(X_train, y_train)

            model = grid_search.best_estimator_
            print(f"Best parameters for {model_name}: {grid_search.best_params_}")


        # Train the model
        model.fit(X_train, y_train)

        # Predict on the training, validation and test sets
        y_train_pred = model.predict(X_train)
        y_val_pred = model.predict(X_val)
        y_test_pred = model.predict(X_test)

        # Save predictions
        predictions[model_name] = {'Training': y_train_pred, 'Validation': y_val_pred, 'Test': y_test_pred}

        # Calculation evaluation metrics for training set
        train_mape = mean_absolute_percentage_error(y_train, y_train_pred)

        # Calculate evaluation metrics for validation set
        val_mape = mean_absolute_percentage_error(y_val, y_val_pred)
        val_r2 = r2_score(y_val, y_val_pred)

        # Calculate evaluation metrics for test set
        test_mape = mean_absolute_percentage_error(y_test, y_test_pred)
        test_r2 = r2_score(y_test, y_test_pred)


        # Store results
        results[model_name] = {
            'Train': {'Mean Absolute Percentage Error': train_mape},
            'Validation': {'Mean Absolute Percentage Error': val_mape, 'R-squared': val_r2},
            'Test': {'Mean Absolute Percentage Error': test_mape, 'R-squared': test_r2}
        }

        # If the model has feature_importances_ attribute (like DecisionTree, RandomForest)
        if hasattr(model, 'feature_importances_'):
            feature_importances[model_name] = model.feature_importances_
            # print(f"Feature Importances for {model_name}: {model.feature_importances_}")

        #k = 5  # Number of folds
        #kf = KFold(n_splits=k, shuffle=True, random_state=42)
        #cv_scores = -(cross_val_score(model, X, y, cv=kf, scoring='neg_mean_absolute_error'))

        # Report results
        # Print current model's results
        print(f"{model_name} - Train  MAPE: {train_mape:.2f}")
        print(f"{model_name} - Validation MAPE: {val_mape:.2f}, Validation R-squared: {val_r2:.2f}")
        print(f"{model_name} - Test MAPE: {test_mape:.2f}, Test R-squared: {test_r2:.2f}")
        #print(f"{model_name} - Cross-Validation MAPE Scores: {cv_scores}")
        #print(f"{model_name} - Cross-Validation Mean MAPE: {np.mean(cv_scores):.4f}")
        print("  ")

    except Exception as e:
        print(f"Error evaluating {model_name}: {e}")

# Comparing predictions to actual value - useful for understanding uncertainty behind the assessment.
appended_test_data = X_test.copy()
appended_test_data['Price Actual'] = y_test

for model in predictions:
    appended_test_data[f'{model} Prediction'] = pd.Series(predictions[f'{model}'].get('Test'), index=X_test.index)

appended_test_data = appended_test_data.sort_values(by = 'Price Actual')
appended_test_data = appended_test_data.reset_index()

# Calibration plots to show prediction against actual, what are the issues of overfit and underfit that you see in this case ?
plt.figure(figsize=(12,8))
for i, model in enumerate(predictions):
    plt.subplot(2,3,i+1)
    plt.scatter(appended_test_data['Price Actual'],appended_test_data[f'{model} Prediction'], label=model, alpha=0.7)
    plt.plot([0,120],[0,120],color='black',alpha=0.5)
    plt.legend()
plt.show()

# Plot feature importances
feature_names = energy_mean.columns.tolist()
plt.figure(figsize=(40, 30))
for i, model in enumerate(models):
    # Check if the model has feature importances
    if hasattr(models[f'{model}'], 'feature_importances_'):
        importances = models[f'{model}'].feature_importances_
    elif hasattr(models[f'{model}'], 'coef_'):  # For linear models
        importances = np.abs(models[f'{model}'].coef_)
    else:
        print(f"Model {model} does not provide feature importances.")
        continue
    plt.subplot(3, 2, i + 1)
    plt.barh(models[f'{model}'].feature_names_in_, importances, color='skyblue')
    plt.title(f'{model} Feature Importance',fontsize=19)
    plt.xlabel('Importance')
    plt.tick_params(axis='both', labelsize=19)
    plt.tight_layout()
plt.show()

# Partial Dependence Plot
fig, ax = plt.subplots(figsize=(34, 44))
display = PartialDependenceDisplay.from_estimator(models['Random Forest'], X, models['Random Forest'].feature_names_in_, grid_resolution=50, ax =ax)
plt.suptitle('Partial Dependence Plot', fontsize=40, family='Arial')
plt.tight_layout(rect=[0, 0, 1, 0.96])
for subplot_ax in display.axes_.ravel():  # Loop through each subplot axis
    subplot_ax.set_xlabel(subplot_ax.get_xlabel(), fontsize=30)  # Set x-axis label size
    subplot_ax.set_ylabel(subplot_ax.get_ylabel(), fontsize=30)  # Set y-axis label size
    subplot_ax.tick_params(axis='x', labelsize=25)  # Increase font size of x-axis ticks
    subplot_ax.tick_params(axis='y', labelsize=25)
plt.show()
