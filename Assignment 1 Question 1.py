"""
200959360, Aina M. Niilenge
Question 1, Assignment 1
Software Tools for Data Scinece
Master Of Data Science
"""


from fpgrowth_py import fpgrowth
import matplotlib.pyplot as plt
import networkx as nx
from collections import defaultdict

itemlist=[["I1", "I3", "I4"],
["I2", "I3", "I5", "I6"],
["I1", "I2", "I3", "I5"],
["I2", "I5"],
["I1", "I3", "I5"]]

freqitemset,rules=fpgrowth(itemlist,minSupRatio=0.5,minConf=0.5)
print("frequent itemsets:",freqitemset)
print("Association rules:",rules)

class FPTreeNode:
    def __init__(self, item, count=1):
        self.item = item
        self.count = count
        self.children = {}

    def add_child(self, item):
        if item not in self.children:
            self.children[item] = FPTreeNode(item)
        else:
            self.children[item].count += 1
        return self.children[item]

def build_fptree(transactions):
    freq = defaultdict(int)
    for trans in transactions:
        for item in trans:
            freq[item] += 1
    sorted_trans = []
    for trans in transactions:
        trans = [i for i in trans if freq[i] > 0]
        trans.sort(key=lambda i: (-freq[i], i))
        sorted_trans.append(trans)

   
    root = FPTreeNode("NULL")
    for trans in sorted_trans:
        current = root
        for item in trans:
            current = current.add_child(item)
    return root

def add_edges(graph, node, parent_name=None):
    node_name = f"{node.item} ({node.count})"
    if parent_name:
        graph.add_edge(parent_name, node_name)
    for child in node.children.values():
        add_edges(graph, child, node_name)

def draw_fptree(root):
    G = nx.DiGraph()
    add_edges(G, root)
    pos = nx.spring_layout(G)
    plt.figure(figsize=(8, 6))
    nx.draw_networkx_nodes(G, pos, node_size=2500, node_color="green")
    nx.draw_networkx_edges(G, pos, arrows=True)
    nx.draw_networkx_labels(G, pos)
    plt.title("FP-Tree for Algorithm Numeric ")
    plt.show()


root = build_fptree(itemlist)
draw_fptree(root)