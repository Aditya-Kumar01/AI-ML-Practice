import numpy as np
from sklearn.linear_model import LinearRegression

# 1. THE DATA: House Size in sq ft (Features) and Price in Lakh ₹ (Targets)
X_size = np.array([[1000], [1500], [2000], [2500]]) 
y_price = np.array([20, 30, 40, 50]) 

# 2. BUILD AND TRAIN THE MODEL
# Instead of writing thousands of IF-ELSE rules, we let the machine discover the relationship from data.
model = LinearRegression()
model.fit(X_size, y_price)

# 3. UNDERSTAND THE RELATIONSHIP
# The line equation is: price = m * size + c
m = model.coef_[0]      # Slope (m): how fast the price rises
c = model.intercept_    # Intercept (c): the starting price

print(f"The machine learned this rule: Price = {m} * Size + {c}")

# 4. MAKE A PREDICTION
# A customer wants to buy a house of 3000 sq ft - a size that isn't in our table.
unknown_house = np.array([[3000]])
predicted_price = model.predict(unknown_house)

print(f"Predicted price for 3000 sq ft: {predicted_price[0]} Lakh ₹")