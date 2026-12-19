# Predict Future Sales: monthly forecasting with LightGBM

Forecast how many units of each product every shop of 1C Company will sell next month (November 2015), from 34 months of daily sales (January 2013 to October 2015). The score is the RMSE, with true monthly sales clipped to 0–20. Lower is better.

**Late submission: 0.89636 RMSE on the public leaderboard, 0.90341 on the private one.** The competition has ended, so the score is not ranked.

## Results

| Model | RMSE on October 2015 (validation) |
|---|---|
| Predict 0 everywhere | 1.1652 |
| Same as last month | 1.1358 |
| **LightGBM** | **0.8802** |

| Submission for November 2015 | RMSE |
|---|---|
| Public leaderboard | 0.89636 |
| Private leaderboard | 0.90341 |

The validation month (0.880) gives a fair preview of the real score (0.896 and 0.903), because it is built the same way: train on the past, predict the next month.

Errors on October 2015, by kind of shop-item pair:

| Pair | Rows | RMSE |
|---|---|---|
| Item sold before in this shop | 117,076 | 0.860 |
| Item sold before, but not in this shop | 100,196 | 0.621 |
| New item, never sold anywhere | 20,900 | 1.684 |

![Units and different items sold per month](sales-per-month.png)

## What I learned

- **Most pairs sell nothing.** 85.3% of the past shop-item-months sold zero units, and the test asks for every pair of 42 shops × 5,100 items. Building a monthly grid with the same shape as the test, zeros included, is the key step: the model predicts about 0 for 40% of the test pairs.
- **Last month matters most, but isn't enough on its own.** Last month's sales bring 46% of the model's total gain, yet simply repeating last month (1.136) barely beats predicting 0 everywhere (1.165). Adding recent averages by item, city, category and shop brings the error down to 0.880.
- **Local popularity counts.** The item's average sales in the same city last month is the second most useful feature, ahead of its national average.
- **New products are the hard part.** Items never sold before have an RMSE of 1.684, twice that of known pairs: with no history, the model only has their category, the shop and the city to go on. They are 7.1% of the test pairs.
- **The market moves fast.** Monthly sales almost halved between early 2013 and late 2015, apart from the December peaks (183,342 units in December 2013, 168,755 in December 2014). The validation error was lowest after only 29 trees and higher by 100 (0.895): patterns learned on older months only partly carry over to the next one.

![Feature importance](feature-importance.png)

## Approach

1. **Cleaning:** removed 3 extreme rows (prices above 100,000 roubles, 1,000 or more units in a day), fixed 1 negative price, and merged 3 shops that appear twice under slightly different names (0 → 57, 1 → 58, 10 → 11).
2. **Text features:** each shop's city from its name (31 cities); each category's type and subtype from names like "Games - PS4" (20 types, 67 subtypes).
3. **Monthly grid:** every shop active in a month × every item sold that month, with 0 for pairs that sold nothing: 11.1 million rows. Target: the month's sales, clipped to 0–20. November 2015 is added with the test pairs.
4. **31 features, all from past months:** sales 1, 2, 3, 6 and 12 months earlier; last month's average sales by item (also 2 and 3 months back), shop, category, shop × category, shop × type, city, item × city, type, subtype and overall; the item's price and its price relative to its category; shop revenue; months since the pair's and the item's last and first sale; month of the year and days in the month.
5. **Validation:** LightGBM trained on January 2014 to September 2015, with early stopping on October 2015. The months of 2013 only serve as history for the 12-month lag.
6. **Final model:** retrained on all months up to October 2015 (50 trees), predictions clipped to 0–20. The whole notebook runs in 4 minutes on a Kaggle CPU.

## Next steps

- A lower learning rate and stronger regularisation, so the best number of trees is larger and more stable
- Better forecasts for new items: features from item names (the same game on another platform, a new edition) and from their first sales elsewhere
- An ensemble with a second model, such as CatBoost

## Repository

- `predict-future-sales.ipynb`: the full notebook with its outputs, committed from Kaggle

## Data

Kaggle's *Predict Future Sales* competition (daily sales from 1C Company), the final project of the Coursera course "How to Win a Data Science Competition".

## Tools

Python · pandas · NumPy · LightGBM · Matplotlib · Kaggle Notebooks (CPU)
