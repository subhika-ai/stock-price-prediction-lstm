# Stock Price Prediction with LSTM

A time-series forecasting project that trains a stacked LSTM network on historical closing prices to predict the next day's close, then plots predicted vs. actual prices on a held-out test period.

## Approach

1. **Data** — loads `stock_dataset.csv` (OHLCV columns) and keeps the numeric `Close` series, dropping invalid rows.
2. **Scaling** — closing prices are normalised to the 0–1 range with `MinMaxScaler`.
3. **Sequences** — sliding windows of the past 60 days are used as inputs to predict the next day's close.
4. **Split** — chronological 80/20 train/test split, so the test period is strictly in the future relative to training.
5. **Model** — two stacked LSTM layers (50 units each, the first returning sequences) followed by a single-unit dense output; trained with Adam and mean-squared-error loss for 20 epochs.
6. **Evaluation** — predictions are inverse-transformed back to price scale and plotted against the real test-period prices (`result.png` shows a sample run).

## Tech stack

- Python
- TensorFlow / Keras (LSTM)
- scikit-learn (`MinMaxScaler`), pandas, NumPy, Matplotlib

## Setup and run

```bash
pip install tensorflow scikit-learn pandas numpy matplotlib
python download_data.py
```

The script reads `stock_dataset.csv` from the repository root and displays the real-vs-predicted plot at the end.

## Project structure

```
download_data.py     # End-to-end pipeline: load, scale, sequence, train, predict, plot
stock_dataset.csv    # Historical OHLCV data used for training
result.png           # Sample prediction plot
```

## Notes

This is a learning project in sequence modelling, not a trading system: it uses closing price alone, with no exogenous features, walk-forward validation, or transaction-cost modelling. Natural extensions are adding volume/technical indicators, comparing against a naive persistence baseline, and reporting RMSE/MAE on the test period.

---

**Author:** Subhika S — [GitHub](https://github.com/subhika-ai) · [Portfolio](https://subhika-ai.github.io/)
