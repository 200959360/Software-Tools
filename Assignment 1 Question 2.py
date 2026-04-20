"""
200959360, Aina M. Niilenge
Question 1, Assignment 2
Software Tools for Data Science
Master Of Data Science

""" 
import pandas as pd
import time
import tracemalloc
import matplotlib.pyplot as plt
from mlxtend.frequent_patterns import apriori, fpgrowth, association_rules


Data_set = "C:/Users/Admin/Desktop/Software Tools/Assessment/ecommerce_dataset.csv"  
data = pd.read_csv(Data_set)
data = data[(data["Quantity"] > 0) & (data["UnitPrice"]>0)]
basket = (data.groupby(["InvoiceNo", "Description"])["Quantity"]
    .sum().unstack().reset_index().fillna(0).set_index("InvoiceNo"))
basket = basket.applymap(lambda x: 1 if x > 0 else 0)
print("Data prepared:", basket.shape[0], "Transactions ×", basket.shape[1], "items")

def measure_performance(func, *args, **kwargs):
    tracemalloc.start()
    start = time.time()
    result = func(*args, **kwargs)
    elapsed = time.time() - start
    current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return result, elapsed, peak / 10**6  


print("\nRunning Apriori Algorithim...")
apriori_itemsets, apriori_time, apriori_mem = measure_performance(
    apriori, basket, min_support=0.02, use_colnames=True)
apriori_rules = association_rules(apriori_itemsets, metric="Lift", min_threshold=1.0)
print(f"Apriori → Time: {apriori_time:.2f} Seconds | Memory: {apriori_mem:.2f} MB | Itemsets: {len(apriori_itemsets)} | Rules: {len(apriori_rules)}")

print("\nRunning FP-Growth...")
fpgrowth_itemsets, fpgrowth_time, fpgrowth_mem = measure_performance(
    fpgrowth, basket, min_support=0.02, use_colnames=True)
fpgrowth_rules = association_rules(fpgrowth_itemsets, metric="lift", min_threshold=1.0)
print(f"FP-Growth → Time: {fpgrowth_time:.2f} sec | Memory: {fpgrowth_mem:.2f} MB | Itemsets: {len(fpgrowth_itemsets)} | Rules: {len(fpgrowth_rules)}")

summary = pd.DataFrame({
    "Algorithm": ["Apriori", "FP-Growth"],
    "Execution Time (s)": [apriori_time, fpgrowth_time],
    "Memory Usage (MB)": [apriori_mem, fpgrowth_mem],
    "Frequent Itemsets": [len(apriori_itemsets), len(fpgrowth_itemsets)],
    "Association Rules": [len(apriori_rules), len(fpgrowth_rules)],})
print("\n=== Comparative Analysis ===")
print(summary)

summary.to_csv("Summary.csv", index=False)

fig, axes = plt.subplots(1, 2, figsize=(10, 6))
axes[0].bar(summary["Algorithm"], summary["Execution Time (s)"])
axes[0].set_title("Execution Time")
axes[0].set_ylabel("Seconds")
axes[1].bar(summary["Algorithm"], summary["Memory Usage (MB)"])
axes[1].set_title("Memory Usage")
axes[1].set_ylabel("MB")
plt.suptitle("Apriori vs FP-Growth Comparative Analysis")
plt.tight_layout()
plt.show()
