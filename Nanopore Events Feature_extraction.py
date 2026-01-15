import os
import numpy as np
import pandas as pd
from scipy.integrate import simps
from scipy.stats import kurtosis, skew

# Directory containing nanopore event files
directory = ('D:\pythonProject\CNN\dataset\trainingdataset\SA')

# DataFrame to store statistical features for each nanopore event
results = pd.DataFrame(columns=[
    'max', 'len', 'AUC', 'kurt', 'skew', 'std',
    'num_critical_points', 'FWHM', 'FWHM_mean',
    'critical_value_ratio', 'num_inflection_points'
])

def find_critical_points(data):
    """Detect local extrema (critical points) in the signal."""
    first_diff = np.diff(data)
    critical_points = np.where(np.diff(np.sign(first_diff)))[0] + 1
    return critical_points

def find_inflection_points(data):
    """Detect inflection points based on the second derivative."""
    first_diff = np.diff(data)
    second_diff = np.diff(first_diff)
    inflection_points = np.where(np.diff(np.sign(second_diff)))[0] + 1
    return inflection_points

def calculate_fwhm(data):
    """Calculate the Full Width at Half Maximum (FWHM) of the signal."""
    abs_data = np.abs(data)  # Use absolute current values
    max_value = np.max(abs_data)
    half_max_value = max_value / 2

    # Indices where signal exceeds half-maximum
    indices = np.where(abs_data >= half_max_value)[0]
    if len(indices) < 2:
        return 0, 0, 0  # Handle insufficient points

    left_idx = indices[0]   # Left boundary
    right_idx = indices[-1] # Right boundary
    fwhm = right_idx - left_idx
    return fwhm, left_idx, right_idx

def calculate_fwhm_mean(data, left_idx, right_idx):
    """Calculate the mean amplitude within the FWHM region."""
    abs_data = np.abs(data)
    fwhm_data = abs_data[left_idx:right_idx + 1]
    fwhm_mean = np.mean(fwhm_data)
    return fwhm_mean

def calculate_critical_value_ratio(data, critical_points):
    """Calculate the ratio of maximum to minimum critical amplitudes."""
    if len(critical_points) < 2:
        return 1

    critical_values = data[critical_points]
    max_critical_value = np.max(np.abs(critical_values))
    min_critical_value = np.min(np.abs(critical_values))

    ratio = max_critical_value / min_critical_value if min_critical_value != 0 else np.inf
    return ratio

def sort_files_numerically(file_list):
    """Sort filenames numerically based on embedded digits."""
    return sorted(file_list, key=lambda x: int(''.join(filter(str.isdigit, x))))

# Load and sort event files
file_list = [f for f in os.listdir(directory) if f.endswith('.txt')]
sorted_file_list = sort_files_numerically(file_list)

# Process each nanopore event file
for filename in sorted_file_list:
    file_path = os.path.join(directory, filename)

    try:
        data = np.loadtxt(file_path)

        # Ensure data is a one-dimensional array
        if data.ndim != 1:
            print(f"Error: Data in file {filename} is not a 1D array.")
            continue

        # Feature calculations
        abs_data = np.abs(data)
        max_value = np.max(abs_data)  # Maximum blockade amplitude
        count = len(data)             # Event duration (number of samples)
        x = np.arange(len(data))
        area_under_curve = simps(abs_data, x)  # Integrated blockade charge
        kurt = kurtosis(data)
        skewness = skew(data)
        std_dev = np.std(data)        # Signal fluctuation intensity

        # Critical point features
        critical_points = find_critical_points(data)
        num_critical_points = len(critical_points)

        # Inflection point features
        inflection_points = find_inflection_points(data)
        num_inflection_points = len(inflection_points)

        # Ratio of extreme critical amplitudes
        critical_value_ratio = calculate_critical_value_ratio(data, critical_points)

        # FWHM-related features
        fwhm, left_idx, right_idx = calculate_fwhm(data)
        fwhm_mean = calculate_fwhm_mean(data, left_idx, right_idx)

        # Store extracted features
        results.loc[filename] = [
            max_value, count, area_under_curve, kurt, skewness, std_dev,
            num_critical_points, fwhm, fwhm_mean, critical_value_ratio, num_inflection_points
        ]

    except Exception as e:
        print(f'Error processing file {filename}: {e}')

# Display extracted features
print(results)

# Save features to feature.txt
output_file_path = os.path.join(directory, 'feature.txt')
results.to_csv(output_file_path, sep='\t', encoding='utf-8', index_label='Filename')

print(f"Feature extraction results saved to {output_file_path}")
