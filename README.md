# Temporal Robustness of Sentiment Models on Amazon Video Game Reviews

Final project for the Big Data and AI course, Telkom University  
Fathan Fardian Sanum (103012330106), class BS1IF-47-GAB01

A sentiment model is usually trained once and then used for years, while the products and the way people write reviews keep changing. This project answers four questions:

1. How much does model performance change as the reviews get further from the training years?
2. If it changes, is the cause new products or time itself?
3. Does DistilBERT hold up better than TF-IDF with Logistic Regression?
4. How does customer behavior change from year to year?

The data is 4.6 million Amazon video game reviews, processed with Apache Spark. The notebooks and code comments are written in Indonesian.

## Structure

```
notebooks/01_spark.ipynb         preprocessing, EDA, customer behavior, and Logistic Regression with Spark
notebooks/02_distilbert.ipynb    DistilBERT fine-tuning on a GPU
notebooks/03_hasil.ipynb         model comparison and conclusions
configs/base.toml                all settings
src/temporal_sentiment/
  config.py                      reads the settings
  session.py                     starts Spark, finds Java and winutils
  data.py                        cleans the reviews, joins the product data, writes Parquet
  sampling.py                    training data, validation data, and test groups
  baseline.py                    TF-IDF and Logistic Regression in Spark MLlib
  distilbert.py                  DistilBERT training and prediction
  evaluation.py                  macro F1, recall, and confidence intervals
  plotting.py                    chart style
scripts/                         download the raw data and run all notebooks
tests/                           tests for cleaning, data splits, models, and evaluation
data/raw/                        the two original JSON files from the dataset, unchanged
data/processed/                  output of notebook 01 in Parquet format
outputs/                         charts, tables, predictions, and trained models
```

The `data` folder is not in this repo because it is too large. `scripts/download_data.py` downloads the files in `data/raw`. Notebook 01 creates `data/processed`, and notebooks 02 and 03 read from it:

| Folder in `data/processed` | Contents | Rows |
|---|---|---|
| `reviews` | cleaned reviews, split by year | 4,567,722 |
| `products` | platform, price, and year of the first review for each product | 137,249 |
| `samples` | training and validation reviews for the three periods | 312,000 |
| `cells` | which reviews belong to each test group | 587,274 |
| `tests` | text of the test reviews with their product data | 297,734 |

## Installation

Tested on Windows 11 with Python 3.13, JDK 21, 24 GB of RAM, and an NVIDIA RTX 3050 with 4 GB of GPU memory. The raw data, processed data, and saved models need about 5 GB of disk space.

1. Install [JDK 21](https://www.oracle.com/java/technologies/downloads/#java21). Spark 4 only supports Java 17 and 21.
2. Install the Python packages:

   ```powershell
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

   PyTorch is downloaded from the official PyTorch index, because the Windows version on PyPI cannot use the GPU.

3. On Windows, Spark needs `winutils.exe` and `hadoop.dll` to write Parquet files. Apache does not publish official builds of these files. This project uses the hadoop-3.3.6 version from [cdarlint/winutils](https://github.com/cdarlint/winutils), with these SHA-256 hashes:
   - `winutils.exe` 496a591eb1e67df2a620f710d529ba6ddfe1c19149e6647cc4e320bb0efd8553
   - `hadoop.dll` d7ab36a68518748cef142be2da5069b4c763c2cd764c1d2e6ac48c7200405be3
4. Copy `configs/local.example.toml` to `configs/local.toml` and fill in the Java and Hadoop folders. Skip this step if `JAVA_HOME` and `HADOOP_HOME` are already set.

Spark uses up to 6 GB of RAM. If that is too much for your machine, set `driver_memory` to `"2g"` in `configs/local.toml`.

## How to run

1. Download the raw data (3.1 GB) from Hugging Face. If the download is interrupted, run the script again and it will resume.

   ```powershell
   python scripts/download_data.py
   ```

2. Run the three notebooks. The results are saved in the notebook files.

   ```powershell
   python scripts/run_notebooks.py
   ```

   You can also open the notebooks one by one in VS Code or Jupyter, as long as you run them in the order 01, 02, 03.

Notebook 02 takes the longest because DistilBERT is trained 9 times. The pretrained DistilBERT weights (256 MB) are downloaded automatically on first use. If the process stops during this notebook, continue with `python scripts/run_notebooks.py 02 03`. Finished runs are skipped.

The trained models are saved in `outputs/models`, so they can be used again without retraining. That folder and `outputs/predictions` are not in this repo because they are too large.

Run the tests with `python -m unittest` from the root of the repo.

## Test design

| Model | Training years | Test years |
|---|---|---|
| `p2013` | 2011 to 2013 | 2014 to 2023 |
| `p2017` | 2015 to 2017 | 2018 to 2023 |
| `p2021` | 2019 to 2021 | 2022 and 2023 |

Each model is trained on 100,000 reviews, half negative and half positive. Logistic Regression and DistilBERT use exactly the same training data.

| Test group | Time | Products |
|---|---|---|
| `base_known` | same years as training | known to the model |
| `base_unseen` | same years as training | 10% of products deliberately kept out of training |
| `year` | one later year | all products |
| `known` | one later year | known to the model |
| `new` | one later year | first reviewed after the training period |

A product counts as known when it has at least one review in the training pool, from which the 100,000 training reviews are drawn. Each group has up to 5,000 reviews per label and is always balanced. The main metric is macro F1. The 95% confidence intervals come from a bootstrap over products, because reviews of the same product tend to be similar.

## Data leakage

- Review titles are not used. From 2014 to 2018, 21% to 42% of the titles contain only the star rating, such as "Five Stars", and the labels are made from the star rating.
- Star ratings mentioned in the review text, such as "5 stars" and "4/5", are removed.
- Exact duplicates are removed. If the same user posts the same text more than once, the models only use the first one.
- The regularization of Logistic Regression is chosen on validation data from the training period. The test data is only used for the final evaluation.

## Reproducibility

The training and test data are selected with a hash of the review ID, so the selection is the same on every run. The version of the pretrained DistilBERT weights is pinned in `configs/base.toml`. DistilBERT is trained with 3 seeds and the results are reported as averages, because GPU operations are not fully deterministic.

## Dataset

[Amazon Reviews 2023](https://amazon-reviews-2023.github.io/) from McAuley Lab, Video Games category. The raw data is not included in this repo. It ends in September 2023, because that is the latest official release.

> Yupeng Hou, Jiacheng Li, Zhankui He, An Yan, Xiusi Chen, and Julian McAuley. 2024. Bridging Language and Items for Retrieval and Recommendation. arXiv:2403.03952.
