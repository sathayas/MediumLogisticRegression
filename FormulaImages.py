import matplotlib.pyplot as plt

# LaTeX formula (use a raw string 'r' to handle backslashes)
formula = r"$Y = \beta_0 + \beta_1 X_1 + \beta_2 X_2 + \cdots + \beta_m X_m + \epsilon$"

# create a figure
fig, ax = plt.subplots(figsize=(3, 0.25))
ax.text(0.5, 0.5, formula, fontsize=16, ha="center", va="center")
ax.axis("off")
plt.savefig("LinearRegression.png", dpi=300, bbox_inches="tight", pad_inches=0.1)
plt.show()


# LaTeX formula (use a raw string 'r' to handle backslashes)
formula = r"$log\left( \frac{p}{1-p} \right) = \beta_0 + \beta_1 X_1 + \beta_2 X_2 + \cdots + \beta_m X_m + \epsilon$"

# create a figure
fig, ax = plt.subplots(figsize=(3, 0.25))
ax.text(0.5, 0.5, formula, fontsize=16, ha="center", va="center")
ax.axis("off")
plt.savefig("LogisticRegression.png", dpi=300, bbox_inches="tight", pad_inches=0.1)
plt.show()


# LaTeX formula (use a raw string 'r' to handle backslashes)
formula = r"$p = \frac{1}{1 + \exp( - (\beta_0 + \beta_1 X_1 + \beta_2 X_2 + \cdots + \beta_m X_m)) }$"

# create a figure
fig, ax = plt.subplots(figsize=(3, 0.25))
ax.text(0.5, 0.5, formula, fontsize=16, ha="center", va="center")
ax.axis("off")
plt.savefig("LogisticCurve.png", dpi=300, bbox_inches="tight", pad_inches=0.1)
plt.show()




# LaTeX formula (use a raw string 'r' to handle backslashes)
formula = r"$p = \frac{1}{1 + \exp( - (\beta_0 + \beta_1 X)) }$"

# create a figure
fig, ax = plt.subplots(figsize=(3, 0.25))
ax.text(0.5, 0.5, formula, fontsize=16, ha="center", va="center")
ax.axis("off")
plt.savefig("LogisticCurveSimple.png", dpi=300, bbox_inches="tight", pad_inches=0.1)
plt.show()
