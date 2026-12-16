# 1. THE DATASET (10 rows, 2 columns)
# Structured flat to avoid any markdown rendering glitches
raw_data = [
    [150.0, 50.0],
    [155.0, 53.0],
    [160.0, 58.0],
    [165.0, 62.0],
    [170.0, 65.0],
    [175.0, 70.0],
    [180.0, 76.0],
    [185.0, 82.0],
    [165.0, 95.0],  # Outlier: 165cm but 95kg
    [190.0, 88.0]
]

num_rows = len(raw_data)
num_cols = len(raw_data[0])

# =====================================================================
# 2. STEP-BY-STEP MATRIX OPERATIONS IN PURE PYTHON
# =====================================================================

# A. Calculate the Mean Center (average of each column)
mean_vector = [0.0] * num_cols
for j in range(num_cols):
    col_sum = sum(raw_data[i][j] for i in range(num_rows))
    mean_vector[j] = col_sum / num_rows

# B. Calculate the Covariance Matrix
# Formula: cov(X, Y) = sum((xi - mean_x) * (yi - mean_y)) / (N - 1)
covariance_matrix = [[0.0 for _ in range(num_cols)] for _ in range(num_cols)]
for j1 in range(num_cols):
    for j2 in range(num_cols):
        total = 0.0
        for i in range(num_rows):
            diff1 = raw_data[i][j1] - mean_vector[j1]
            diff2 = raw_data[i][j2] - mean_vector[j2]
            total += diff1 * diff2
        covariance_matrix[j1][j2] = total / (num_rows - 1)

# C. Manually Invert a 2x2 Matrix (Determinant method)
# For a matrix [[a, b], [c, d]], the inverse is 1/det * [[d, -b], [-c, a]]
a = covariance_matrix[0][0]
b = covariance_matrix[0][1]
c = covariance_matrix[1][0]
d = covariance_matrix[1][1]

determinant = (a * d) - (b * c)

if determinant == 0:
    raise ValueError("The covariance matrix is singular and cannot be inverted.")

inv_covariance = [
    [ d / determinant, -b / determinant],
    [-c / determinant,  a / determinant]
]

# =====================================================================
# 3. COMPUTE MAHALANOBIS DISTANCES WITH EXPLICIT TRANSPOSE ALIGNMENT
# =====================================================================
print("=== PURE PYTHON MAHALANOBIS DISTANCES ===")

for i in range(num_rows):
    point = raw_data[i]
    
    # 1. Delta calculation: (x - \mu)
    delta = [point[0] - mean_vector[0], point[1] - mean_vector[1]]
    
    # 2. Matrix Multiplication: Row Vector (1x2) * Inverse Covariance (2x2)
    # This explicitly mirrors the logic where delta acts as a row vector
    temp0 = delta[0] * inv_covariance[0][0] + delta[1] * inv_covariance[1][0]
    temp1 = delta[0] * inv_covariance[0][1] + delta[1] * inv_covariance[1][1]
    
    # 3. Final Multiplication: (1x2 result) * Column Vector (2x1)
    # Multiplying by delta again gives us the single scalar D^2 value
    squared_dist = (temp0 * delta[0]) + (temp1 * delta[1])
    
    # 4. Square root calculation using basic fractional exponent (** 0.5)
    mahalanobis_dist = squared_dist ** 0.5
    
    outlier_tag = " <-- STRUCTURAL OUTLIER" if i == 8 else ""
    print(f"Row {i} -> Height: {point[0]}, Weight: {point[1]} | Distance: {mahalanobis_dist:.4f}{outlier_tag}")
