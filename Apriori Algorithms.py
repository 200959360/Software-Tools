# -*- coding: utf-8 -*-
"""
Spyder Editor

This is a temporary script file.
"""

""" Write a Python program to generate the associated Rules for the transaction table below using 
Apriori Algorithm with a minimum support threshold of 60% and minimum confidence of 70% interpret the results """


import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules
from mlxtend.preprocessing import TransactionEncoder
data=[['Milk','Bread', 'Butter'],
      ['Milk', 'Diapers', 'Beers'],
      ['Bread', 'Diapers', 'Milk', 'Egg'],
      ['Bread', 'Butter'],
      ['Milk', 'Bread', 'Butter', 'Diapers']]
Te=TransactionEncoder()
Te_array=Te.fit(data).transform(data)
df=pd.DataFrame(Te_array,columns=Te.columns_)
frequent_itemsets=apriori(df,min_support=0.6, use_colnames=True)
rules=association_rules(frequent_itemsets,metric="confidence",min_threshold=0.7,)
print("Frequent Itemsets")
print(frequent_itemsets)
print("\nAssociation rules")
print(rules[['antecedents','consequents','support','confidence','lift']])
print(rules)
print(Te_array)
