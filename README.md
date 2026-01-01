# Node Classification on Email-EU-Core Dataset

A node classification project using graph neural networks (GCN & GAT) and traditional ML methods on the Email-EU-Core network dataset.

## Summary
This project classifies nodes in an email communication network into their respective departments. Comparing different approaches:
- Logistic Regression (baseline)
- Balanced Logistic Regression
- Graph Convolutional Network (GCN)
- Graph Attention Network (GAT)

All models use Node2Vec embeddings as input features.

## Dataset

https://snap.stanford.edu/data/email-Eu-core.html


The Email-EU-Core dataset contains:
- Email communication network from a European research institution
- 1,005 nodes (people)
- 42 departments
- 25,571 edges (email communications)

## Results

| Model | Test Accuracy | Test F1-Score |
|-------|--------------|---------------|
| Logistic Regression | ~ 0.84 | ~0.66 |
| Balanced LR | ~0.80 | ~0.70 |
| GCN | ~0.80 | ~0.70 |
| GAT | ~0.80 | ~0.65 |

## Setup

```bash
pip install node2vec torch networkx scikit-learn pandas matplotlib seaborn
```

Just run the notebook cells in order!

## Highlights

- Hyperparameter tuning for Node2Vec (tested 10 combinations)
- Stratified train/val/test split
- Custom GAT implementation optimized for dense adjacency
- Comprehensive evaluation on validation, test, and complete datasets
