# Mass Shooting Severity Analysis

This project looks at U.S. mass shootings from 1966 to 2021 and tries to pin down what's actually driving how often they happen and how bad they get. It pulls together four pieces of data — the firearms involved, the victims, the communities where the shootings happened, and long-term trends — and runs them through regression, time series, and clustering models to test six ideas about what's going on.

## What's in this repo

- `Hypothesis_Testing_1-6.ipynb` — the main modeling notebook. Cleans and merges the four datasets, then works through all six hypotheses below one at a time.
- `EDA for all dataset.ipynb` — exploratory analysis on each of the four datasets on its own, before any merging happens (missing data, distributions, correlations).
- `community.twb` — a Tableau workbook with dashboards comparing homicide rates against gun store density and location type, plus a separate sheet on firearm purchase legality by caliber. You'll need Tableau (Desktop or the free Public app) to open it — GitHub only shows it as raw XML.

## The six hypotheses

**1. Do community characteristics predict how often mass shootings happen?**
Tested rental unit percentage, employment rate, mental health provider counts, and gun store density against shooting frequency by zip code. Linear regression didn't work at all (R² of -11.04, worse than just guessing the average). Logistic regression did better, hitting 78.2% accuracy classifying areas as high or low frequency, with mental health providers and rental units coming out as the strongest predictors. Still, these features alone don't explain enough — there's clearly more going on underneath.

**2. Do firearm modifications make shootings deadlier?**
Looked at whether extended magazines, modified weapons, and caliber affected casualty counts and years of life lost. On their own they barely moved anything — logistic regression landed at 55.6% accuracy. Once average victim age got added as a feature, accuracy on the test set jumped to 100%, with victim age turning out to be the dominant factor by a wide margin. Worth noting the test set here was small, so that number is more suggestive than something to lean on hard.

**3. Are mass shootings becoming more frequent and more severe over time?**
Ran an ARIMA(1,1,1) model on incident counts by year, plus Holt-Winters smoothing to pull the trend out of the noise. Both agree incidents have climbed pretty steadily, peaking around 2015 with a leveling off predicted past 2020. The model itself held up well too — its MA(1) term was strongly significant (p < 0.001), the residual checks came back clean, and it balanced fit against complexity reasonably (AIC 107.91, BIC 111.68).

**4. Do certain years cluster together as unusually severe?**
Compared plain K-Means against a deep embedded clustering setup (an autoencoder compressing the features before clustering). DEC won clearly — silhouette score of 0.62 against 0.49 for K-Means — and both flagged 2017 as a standout high-impact year, with a smaller moderate-impact group and the rest sitting in a low-impact bucket.

**5. Does gun store density affect whether firearms are bought legally or illegally?**
Correlated the number of gun stores in a zip code against legal purchase status. Found a weak but real positive relationship (Pearson r = 0.176, p = 0.0049) — more gun stores nearby lines up with slightly more legal purchases, though it's not a strong effect by itself.

**6. Do years of life lost differ by race?**
Ran three separate checks: an ANOVA across race groups (F = 8.24, p < 0.001), an OLS regression controlling for age and gender (R² = 0.88), and a chi-square test on race against high/low years-lost categories (χ² = 31.59, p < 0.001). All three land in the same place — there are real, statistically significant differences in years lost across racial groups, even once age and gender are accounted for.

## Methods

Regression-wise: linear and logistic regression, plus OLS with interaction terms. For trends over time: ARIMA and Holt-Winters. For grouping: K-Means and deep embedded clustering (an autoencoder feeding into K-Means). For the final model comparison: ANOVA, chi-square tests, and a gradient boosted model that ended up winning out (89% accuracy, 0.91 AUC, ahead of random forest at 0.87 and logistic regression at 0.78). SMOTE handled class imbalance where it came up.

## Data

All of the underlying data comes from **The Violence Project Mass Shooter Database (Version 5, May 2022)**, built by Jillian Peterson (Hamline University) and James Densley (Metro State University), funded by the National Institute of Justice (Award No. 2018-75-CX-0023).

The raw data isn't included in this repo. The Violence Project's terms don't allow the database to be re-posted or redistributed, so if you want the actual numbers, request access directly from them:

https://www.theviolenceproject.org/mass-shooter-database/

If you use this data anywhere, cite it as:

> Peterson, J., & Densley, J. (2022). The Violence Project database of mass shootings in the United States (Version 5). https://www.theviolenceproject.org

They define a mass shooting the same way the Congressional Research Service does: four or more people killed with a firearm in one event, not counting the shooter, with at least some of it happening in a public place, and not tied to gang activity, robbery, or a domestic dispute.

## Running this yourself

Request access to the database at the link above, then pull the Firearms, Victims, Community, and Trend tables out as their own CSVs and drop them in a `Datasets/` folder next to the notebooks, named `Firearms Data-Table 1.csv`, `Victims Data-Table 1.csv`, `Community Data-Table 1.csv`, and `Trend Data-Table 1.csv` — that's what the first cell of the main notebook expects. Standard stack: pandas, seaborn, matplotlib, scikit-learn, statsmodels, scipy, and tensorflow for the clustering autoencoder.

If you also want to reopen the Tableau dashboards, run the notebook all the way through first. `community.twb` connects to cleaned files at `Datasets/Cleaned_Data/` (community_cleaned.csv, firearms_cleaned.csv, trend_cleaned.csv, victims_cleaned.csv) — that's where the notebook writes them, not the raw `Table 1` CSVs.

## Limitations

Missing data showed up in a few places — years lost, homicide rate, some geographic fields — and got handled through a mix of dropping and imputing depending on the case. Some of the historical data probably carries older stereotypes baked into how it was originally coded. A few of the models, especially the revised version of hypothesis 2, were tested on very small samples, so treat those numbers as directional rather than solid. More data — mental health system access being the obvious one — would likely sharpen a lot of this.
