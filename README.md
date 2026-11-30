# Time Series Forecasting with LSTM, GRU, and 1D CNN (Jena Climate Dataset)

A deep learning time series forecasting project built in Python using TensorFlow/Keras on the **Jena Climate dataset** (`2009–2016`). The notebook explores univariate forecasting, architecture trade-offs across **LSTM**, **1D CNN**, and **GRU** models, cyclical time feature engineering, and multivariate multi-output forecasting for temperature and atmospheric pressure.

---

## Dataset Overview

* **Source:** Jena Climate Dataset (`jena_climate_2009_2016.csv`, originally recorded at 10-minute intervals from 2009 to 2016).
* **Resampling:** Downsampled from 10-minute to **hourly** intervals (`df[5::6]`), resulting in **70,091** hourly observations across **15** meteorological features (temperature, pressure, humidity, vapor pressure, wind speed/direction, etc.).
* **Chronological Split:** Split sequentially (without shuffling) to preserve temporal order and prevent future data leakage:
  * **Training set:** First 60,000 samples
  * **Validation set:** Next 5,000 samples (`60,000:65,000`)
  * **Test set:** Remaining samples (`65,000:`)

---

## Project Structure & Experiments

### 1. Univariate Forecasting (Hourly Temperature)
* Uses a sliding window (`window_size = 5`) of historical `T (degC)` values to predict the next hourly temperature (`t + 1`).
* Compares neural architectures on the same forecasting task:
  * **LSTM (`model1`):** Recurrent sequence model (`LSTM(64) -> Dense(8, relu) -> Dense(1, linear)`).
  * **1D CNN (`model2`):** Temporal convolution (`Conv1D(64, kernel_size=2) -> Flatten() -> Dense(8, relu) -> Dense(1, linear)`) with fewer parameters and faster execution.
  * **GRU (`model3`):** Gated recurrent unit (`GRU(64) -> Dense(8, relu) -> Dense(1, linear)`) offering a lighter alternative to LSTM.

### 2. Feature Engineering & Multivariate Forecasting (`model4`)
* Converts timestamps to Unix seconds and encodes cyclical daily and annual seasonality using sine and cosine transforms (`Day sine`, `Day cosine`, `Year sine`, `Year cosine`) before dropping raw `Seconds`.
* Builds sliding windows (`window_size = 6`, 5 input features) to forecast the next hourly temperature.
* Standardizes temperature using only the training set mean and standard deviation (`temp_training_mean`, `temp_training_std_dev`) to avoid data leakage.

### 3. Multivariate Multi-Output Forecasting (`model5`)
* Incorporates barometric pressure (`p (mbar)`) alongside temperature and cyclical time features (`window_size = 7`, 6 input features).
* Predicts **two targets simultaneously** (`Temperature` and `p (mbar)`) via a two-unit linear output layer (`Dense(2, 'linear')`), standardizing each target using training-set statistics.

---

## Key Takeaways

* **Temporal splits matter:** Weather data exhibits strong daily and seasonal cycles; evaluating on future chronological blocks reflects real-world forecasting rather than random train/test splits.
* **Cyclical encoding:** Sine/cosine features capture periodic daily and yearly cycles without introducing artificial jumps at midnight or year-end boundaries.
* **Model complexity vs. performance:** Lighter architectures like **1D CNN** and **GRU** can achieve competitive accuracy with fewer parameters and faster training times compared to standard LSTMs, depending on the window length and task.

---

## Getting Started

1. **Clone the repository:**
   ```bash
   git clone <your-repo-url>
   cd <your-repo-folder>
