# در Colab:  ابتدا  %run -i main.py  و بعد  %run -i demo.py
import ipywidgets as widgets, numpy as np, matplotlib.pyplot as plt
def show_forecast(i, hours):
    plt.figure(figsize=(13, 4))
    plt.plot(true[i, :hours], label="actual"); plt.plot(pred[i, :hours], label="forecast")
    plt.title(f"Forecast starting {start[i]}"); plt.legend(); plt.show()
    print("MAE:", round(float(np.abs(pred[i, :hours]-true[i, :hours]).mean()), 2))
widgets.interact(show_forecast,
    i=widgets.SelectionSlider(options=[(str(t), k) for k, t in enumerate(start)], description="start", continuous_update=False),
    hours=widgets.Dropdown(options=[24, 48, 72], value=72, description="horizon"))
