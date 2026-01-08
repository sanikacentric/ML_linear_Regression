# YOUR ORIGINAL CODE (UNCHANGED) + VERY SIMPLE ADD-ONS
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.preprocessing import PolynomialFeatures

X = np.array([[800],[1000]])
y = np.array([2000, 24000])

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.33, random_state=42)

model = LinearRegression()
model.fit(X_train, y_train)

# ---- evaluate (base)
pred = model.predict(X_test)

print("=== BASE LINEAR REGRESSION ===")
print("Intercept:", model.intercept_)
print("Coefficient:", model.coef_[0])
print("MAE:", mean_absolute_error(y_test, pred))
print("R2 :", r2_score(y_test, pred))


# ============================================================
# IMPROVEMENT 1: LOG TRANSFORM (simple)
# Train on log(y), predict, then exp back
# ============================================================
log_model = LinearRegression()
log_model.fit(X_train, np.log(y_train))

pred_log = np.exp(log_model.predict(X_test))  # back to original scale
print("\n=== LOG TRANSFORM ===")
print("MAE:", mean_absolute_error(y_test, pred_log))
print("R2 :", r2_score(y_test, pred_log))


# ============================================================
# IMPROVEMENT 2: POLYNOMIAL (degree=2) (simple)
# Create features [x, x^2] and run LinearRegression
# ============================================================
poly = PolynomialFeatures(degree=2, include_bias=False)
X_train_poly = poly.fit_transform(X_train)
X_test_poly = poly.transform(X_test)

poly_model = LinearRegression()
poly_model.fit(X_train_poly, y_train)
pred_poly = poly_model.predict(X_test_poly)

print("\n=== POLYNOMIAL (degree=2) ===")
print("MAE:", mean_absolute_error(y_test, pred_poly))
print("R2 :", r2_score(y_test, pred_poly))


# ============================================================
# IMPROVEMENT 3: RIDGE / LASSO (simple)
# ============================================================
ridge = Ridge(alpha=1.0)
ridge.fit(X_train, y_train)
pred_ridge = ridge.predict(X_test)

lasso = Lasso(alpha=1.0, max_iter=10000)
lasso.fit(X_train, y_train)
pred_lasso = lasso.predict(X_test)

print("\n=== RIDGE ===")
print("MAE:", mean_absolute_error(y_test, pred_ridge))
print("R2 :", r2_score(y_test, pred_ridge))

print("\n=== LASSO ===")
print("MAE:", mean_absolute_error(y_test, pred_lasso))
print("R2 :", r2_score(y_test, pred_lasso))


# ============================================================
# MONITORING (VERY SIMPLE)
# Drift: compare mean of new X vs training mean
# Error: compute MAE on new batch
# ============================================================
X_new = np.array([[900], [1100]])     # new incoming data
y_new = np.array([8000, 26000])       # actuals (example)

pred_new = model.predict(X_new)

print("\n=== MONITORING ===")
print("Train mean X:", float(X_train.mean()))
print("New mean X  :", float(X_new.mean()))
print("Drift (mean shift):", float(X_new.mean() - X_train.mean()))
print("New batch MAE:", mean_absolute_error(y_new, pred_new))
