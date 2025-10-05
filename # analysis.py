# analysis.py
"""
Analyzing Data with Pandas and Visualizing Results with Matplotlib
Author: Muwanguzi Derrick
Project: Power Learn Project - Python Week 7 Assignment
"""

# -------------------------
# Importing Required Libraries
# -------------------------
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# -------------------------
# Task 1: Load and Explore Dataset
# -------------------------
try:
    # Load the Iris dataset directly from seaborn
    df = sns.load_dataset("iris")

    print("✅ Dataset Loaded Successfully!\n")
    print("First 5 rows of the dataset:")
    print(df.head(), "\n")

    # Explore structure
    print("Dataset Info:")
    print(df.info(), "\n")

    # Check missing values
    print("Missing Values:")
    print(df.isnull().sum(), "\n")

    # Clean missing data if any (fill or drop)
    df = df.fillna(df.mean(numeric_only=True))

except FileNotFoundError:
    print("❌ Error: CSV file not found. Please verify the file path.")
    exit()
except Exception as e:
    print(f"❌ An error occurred: {e}")
    exit()

# -------------------------
# Task 2: Basic Data Analysis
# -------------------------
print("📊 Basic Statistical Summary:\n")
print(df.describe(), "\n")

# Group by categorical column — species
grouped = df.groupby("species")["petal_length"].mean()
print("Average Petal Length per Species:\n")
print(grouped, "\n")

# Insights
print("🧠 Observation: Setosa has smaller petals compared to Versicolor and Virginica.\n")

# -------------------------
# Task 3: Data Visualization
# -------------------------

# Apply seaborn style
sns.set(style="whitegrid")

# 1️⃣ Line Chart (simulated trend)
df["sepal_length_cumsum"] = df["sepal_length"].cumsum()
plt.figure(figsize=(8, 5))
plt.plot(df.index, df["sepal_length_cumsum"], color="teal", label="Cumulative Sepal Length")
plt.title("Line Chart: Cumulative Sepal Length Trend")
plt.xlabel("Index")
plt.ylabel("Cumulative Sum")
plt.legend()
plt.savefig("line_chart.png")
plt.close()

# 2️⃣ Bar Chart (average petal length per species)
plt.figure(figsize=(8, 5))
grouped.plot(kind="bar", color=["orange", "green", "blue"])
plt.title("Average Petal Length per Species")
plt.xlabel("Species")
plt.ylabel("Average Petal Length")
plt.tight_layout()
plt.savefig("bar_chart.png")
plt.close()

# 3️⃣ Histogram (distribution of sepal length)
plt.figure(figsize=(8, 5))
plt.hist(df["sepal_length"], bins=20, color="purple", edgecolor="black", alpha=0.7)
plt.title("Histogram: Distribution of Sepal Length")
plt.xlabel("Sepal Length")
plt.ylabel("Frequency")
plt.tight_layout()
plt.savefig("histogram.png")
plt.close()

# 4️⃣ Scatter Plot (sepal length vs petal length)
plt.figure(figsize=(8, 5))
plt.scatter(df["sepal_length"], df["petal_length"], c="red", alpha=0.6)
plt.title("Scatter Plot: Sepal Length vs Petal Length")
plt.xlabel("Sepal Length")
plt.ylabel("Petal Length")
plt.tight_layout()
plt.savefig("scatter_plot.png")
plt.close()

print("✅ All visualizations successfully created:")
print(" - line_chart.png")
print(" - bar_chart.png")
print(" - histogram.png")
print(" - scatter_plot.png")
