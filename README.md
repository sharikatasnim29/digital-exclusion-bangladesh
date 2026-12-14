# Digital Exclusion Among Women in Bangladesh

Who gets online in Bangladesh, and who gets left out?

This is my first independent research project. I used the UNICEF MICS 2019 survey to look at which women aged 15-49 used the internet in the last 3 months, and how well machine learning can pick out the women who didn't.

## The question

Which socioeconomic and demographic characteristics are associated with women's internet use in Bangladesh? And how well can models identify women at risk of digital exclusion?

These are associations, not causes. The data is one survey at one point in time.

## Data

Bangladesh MICS 2019 (UNICEF), women's questionnaire plus household file.
The microdata is **not** in this repo. You can request it from the [MICS data catalogue](https://mics.unicef.org/surveys).

## What I did

- Built the outcome from two survey questions (MT9 and MT10). Women who said they had never used the internet skipped MT10, so a blank there meant "no", not "missing".
- Kept completed interviews only, then checked duplicates and the household merge.
- Used survey weights for the descriptive numbers.
- Split train and test by sampling cluster, so no cluster ended up on both sides.
- Trained logistic regression, a decision tree and a random forest on two sets of predictors:
  - **Model A:** age group, education, wealth, urban/rural, division
  - **Model B:** Model A plus phone ownership and household internet

## What I found

- About 12.9% of women used the internet recently (survey-weighted). The unweighted sample figure is 10.7%.
- Internet use rises steeply with education (2.0% for no or pre-primary schooling, 36.0% for higher secondary or above) and with wealth (1.4% in the poorest quintile, 33.7% in the richest).
- Urban women were at 23.1% and rural women at 9.8%. After adjusting for the other variables, the urban/rural gap was not clearly different from zero.
- Accuracy was misleading. About 89% of women are non-users, so "predict no for everyone" already scores 0.891. I compared models on ROC-AUC instead.
- ROC-AUC ranged from 0.82 to 0.84 for Model A and 0.86 to 0.88 for Model B. Adding phone and household internet raised it by roughly 0.04.

## Limits

- One survey, one year (2019), women 15-49 only. It says nothing about the digital world of today.
- Weighted estimates have no design-based confidence intervals, and the odds-ratio standard errors do not fully account for stratification.
- One train/test split, and the test metrics are not survey-weighted.
- Everything here is association, not cause.

## How to run it

1. Get the MICS 2019 files and put `wm.sav` and `hh.sav` in `data/raw/` (make the folders if needed).
2. `pip install -r requirements.txt`
3. From inside `src/`, run `python preprocessing.py` to build the cleaned dataset.
4. Open the notebooks in `notebooks/` in order.

## Folders

- `notebooks/`: the analysis, step by step (`02_data_cleaning_exploration` is my messy first pass, kept on purpose)
- `src/preprocessing.py`: the final cleaning code
- `outputs/`: figures and summary tables

Report coming soon.
