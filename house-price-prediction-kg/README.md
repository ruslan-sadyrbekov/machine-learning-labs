# Apartment prices in Kyrgyzstan

I wanted to know how closely I could estimate the asking price of a flat from its size, floor and number of rooms. I trained a random forest to estimate the asking price in USD from those three features and compared it with always using the training median.

## How I tested it

I used a historical sample of 500 listings from [house.kg](https://www.house.kg/). After removing one invalid row and 24 duplicates, 475 listings remained. I normalised whitespace and case in the addresses and used them only to form groups. The model never sees an address or the price in another currency.

An apartment building can appear in several listings. I kept all listings with the same normalised address together, including during five-fold cross-validation. Training used 352 listings from 190 addresses. The final test used 123 listings from 64 other addresses.

| Prediction | Mean absolute error | Root mean squared error |
| --- | ---: | ---: |
| Training median | $27,801 | $48,309 |
| Random forest | $15,960 | $29,307 |

The forest reduced mean absolute error by **42.6%** against the overall median on this split. A stronger baseline changes the conclusion.

![Mean absolute error on 123 held-out listings](errors.svg)

### Is floor area enough?

Multiplying floor area by the training median price per square metre gives **$13,130 MAE**. The forest had **$15,960 MAE**. The area rule won on 26 of 30 additional address-group splits. These splits overlap, so they are exploratory checks. They do not provide 30 independent estimates of future performance.

[Aggregated errors](comparison.csv) include the original split (seed 0), five grouped folds inside its training portion and seeds 1 through 30. The [comparison script](compare_area.py) requires the original 500-row file with its index column. The raw addresses are excluded. The public demo uses a separate synthetic dataset.

~~~sh
python compare_area.py --houses path/to/Houses.csv --out results
~~~
 A model without location cannot distinguish similar flats in different neighbourhoods. These are historical asking prices. I have no completed sale prices or reliable dates to test how well it works today.

## Try it with fictional listings

I keep the original listings private. The demo creates a small synthetic dataset so you can test the pipeline, Flask form and input checks locally. The numbers from that run will differ from the historical results above.

Use Python 3.13 in a fresh virtual environment. Run the generator once.

~~~sh
python -m pip install -r requirements.txt
python make_demo.py
python run.py
python -m unittest -v
python app.py
~~~

Open http://127.0.0.1:5000 and try two rooms, 60 square metres and floor three. The form warns when a value falls outside the training range.

## Evaluate a separate snapshot

~~~sh
python run.py --evaluate-only path/to/listings.csv
~~~

Use these column names in the CSV.

~~~text
Address,Number of rooms,Area (in m2),Floor,Price in USD
~~~

This command prints aggregate metrics, including address overlap and the percentage change in error. It leaves the demo model, predictions and chart intact.
