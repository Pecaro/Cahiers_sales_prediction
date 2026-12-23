# Retail Sales Forecasting

Daily retail sales forecasting per product, based solely on simulated point-of-sale (POS) transactions.

This project evaluates whether daily sales can be predicted from cash register data alone, with no external information about the stores, their location or their customers. It compares several regression models, from linear to tree-based, in Python.

The method was developed for the final project of the DSSP 5 data science program. This public version runs on simulated data created for this repository, so its results differ from those of the original project.

## Key findings on the simulated data

- **XGBoost** and **Random Forest** gave the best results, with a cross-validated R² of about 0.62.
- Tree-based models did better than the linear model, except when the learning rate was too low.
- The average selling price was the most important predictor in the Random Forest model.
- Part of the variation is random by design, so no model can explain all of it.

## Why forecast sales at this level?

- **Financial forecasting** based on actual sales patterns rather than empirical or accounting estimates
- **Market decisions**, such as expanding or retiring a store or a product
- **Procurement and demand planning** for a given product or set of products
- **Product lifecycle management**, by spotting rising or declining products

## Data

**All the data is simulated.** `generate_data.py` creates the transactions from an invented product catalog. Daily demand per product combines:

- **Popularity and price**, drawn at random for each product
- **Weekly seasonality**, with quieter weekends
- **Yearly seasonality**, with a different peak and strength for each product
- **An upward trend** over the whole period
- **Random noise**

A fixed random seed makes the data reproducible. Products, prices and volumes do not describe any real business.

## Method

### 1. Preprocessing

- Keep sales transactions only
- Aggregate ticket lines per product and per day: quantity, sales amount and number of distinct tickets
- Save the prepared dataset as CSV and NumPy files, so that preprocessing does not have to be rerun

### 2. Feature engineering

The target is the daily **sales amount** per product. The input variables fall into two groups.

**Product features**, averaged over time:

| Feature | Meaning |
| --- | --- |
| Product frequency | Share of the product in total quantity sold |
| Ticket contribution | Average share of daily tickets that include the product, with its standard deviation |
| Tickets per product | Average daily number of tickets that include the product, with its standard deviation |
| Average selling price | Total sales divided by total quantity |

**Calendar features:** year, month, day of the month and day of the week, as numbers and as dummy variables, plus the week number and a running day count. Week-of-year dummy variables were tested, then dropped because they added little.

### 3. Data exploration

The exploration recovers the patterns built into the data:

- Daily sales follow a weekly cycle, with autocorrelation peaks at 7 and 14 days.
- Sales show an upward trend, so the series is not stationary.
- Product frequency and ticket contribution are highly correlated.

### 4. Modeling and evaluation

- The data is split 50/50 into training and test sets, at random.
- Hyperparameters are set by hand and models are compared with 5-fold cross-validation.
- Models are scored with mean squared error and R².
- Learning curves are used to check for overfitting.
- Predictions are compared with observed sales through cumulative error plots.

## Models

R² is the mean score with 5-fold cross-validation on the training set.

| Model | R² | Comment |
| --- | --- | --- |
| XGBoost | 0.623 | Best score |
| Random Forest | 0.616 | Also used to rank feature importance |
| AdaBoost | 0.562 | Based on decision trees of depth 20 |
| Stochastic Gradient Descent | 0.527 | Linear model |
| Gradient Boosting | 0.453 | With a learning rate of 0.01. At 0.1, its error was lower than AdaBoost's. |

Scores can vary slightly from one run to the next.

## Limitations

- **Simulated data:** the models learn patterns that were put into the data on purpose. The scores say nothing about performance on real sales.
- **Random split:** training and test sets cover the same period, so the models see days close to those they predict. The scores measure how well sales are estimated within a known period, not how well future sales are forecast. A split by date would be a stricter test.
- **Possible data leakage:** product features are averaged over the entire dataset, including the test set. This may also make the scores optimistic.
- **Cumulative error:** over- and under-predictions can cancel each other out, so a small cumulative gap does not guarantee accurate predictions for each product and day.

## Possible next steps

- Split the data by date, compute product features on the training period only, then compare the scores
- Compare with time series models such as ARIMA
- Tune AdaBoost, Gradient Boosting and XGBoost further
- Analyze results by week, month, quarter and product
- Test the method on a public dataset of real sales
- Reduce the number of features
- Automate preprocessing and grid search in a complete pipeline

## Getting started

Tested with Python 3.8 and the versions listed in `requirements.txt`. More recent versions may need small changes to the code.

```bash
git clone https://github.com/pecaro/retail-sales-forecasting.git
cd retail-sales-forecasting
pip install -r requirements.txt
mkdir data prep_data
python generate_data.py
jupyter notebook retail_sales_forecasting.ipynb
```

## Author

Philippe Caroff ([@pecaro](https://github.com/pecaro))

## Use of AI

The study and the models are my own work. I used Claude to write the data generator, adapt the notebook to the simulated data and document the project.
