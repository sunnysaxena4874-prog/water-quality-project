import pandas as pd # type: ignore
import random


def _uniform(low, high, size):
    return [random.uniform(low, high) for _ in range(size)]


def _normal(mean, standard_deviation, size):
    return [random.gauss(mean, standard_deviation) for _ in range(size)]


def _clip(values, low, high):
    return [max(low, min(value, high)) for value in values]
import os

def generate_synthetic_data(num_samples=1000):
    random.seed(42)
    
    # Simulating 6 statistical features extracted from an image (proxy for spectral bands)
    # Mean and Std Dev of 3 channels (simulating compressed hyperspectral data)
    band1_mean = _uniform(50, 200, num_samples)
    band2_mean = _uniform(40, 180, num_samples)
    band3_mean = _uniform(30, 150, num_samples)
    band1_std = _uniform(10, 50, num_samples)
    band2_std = _uniform(10, 45, num_samples)
    band3_std = _uniform(5, 40, num_samples)
    
    # Simulating Water Quality Parameters based on linear combinations with noise
    turbidity = [mean * 0.05 + std * 0.1 + noise for mean, std, noise in
                 zip(band1_mean, band1_std, _normal(0, 1, num_samples))]
    turbidity = _clip(turbidity, 0, 50)
    
    tds = [mean * 2.5 + noise for mean, noise in
           zip(band2_mean, _normal(0, 20, num_samples))]
    tds = _clip(tds, 50, 1000)
    
    ph = [7.0 + (mean - 90) * 0.02 + noise for mean, noise in
          zip(band3_mean, _normal(0, 0.2, num_samples))]
    ph = _clip(ph, 1, 14)
    
    do = [10.0 - turb * 0.1 - dissolved * 0.005 + noise for turb, dissolved, noise in
          zip(turbidity, tds, _normal(0, 0.5, num_samples))]
    do = _clip(do, 0, 14)
    
    cond = [dissolved * 1.5 + noise for dissolved, noise in
            zip(tds, _normal(0, 10, num_samples))]
    temp = _uniform(15, 30, num_samples)
    
    # Classification Logic
    categories = []
    for i in range(num_samples):
        if 6.5 <= ph[i] <= 8.5 and turbidity[i] < 5 and do[i] > 6 and tds[i] < 300:
            categories.append('Good')
        elif (5.5 <= ph[i] <= 9.0) and turbidity[i] < 15 and do[i] > 4 and tds[i] < 600:
            categories.append('Moderate')
        else:
            categories.append('Poor')
            
    df = pd.DataFrame({
        'band1_mean': band1_mean, 'band2_mean': band2_mean, 'band3_mean': band3_mean,
        'band1_std': band1_std, 'band2_std': band2_std, 'band3_std': band3_std,
        'ph': ph, 'turbidity': turbidity, 'do': do,
        'tds': tds, 'cond': cond, 'temp': temp,
        'category': categories
    })
    
    os.makedirs('dataset', exist_ok=True)
    df.to_csv('dataset/synthetic_water_data.csv', index=False)
    print("Synthetic dataset generated successfully at dataset/synthetic_water_data.csv")

if __name__ == "__main__":
    generate_synthetic_data()