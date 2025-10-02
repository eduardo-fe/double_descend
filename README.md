# Neural Networks on Motorcycle Data (R + torch)

This project demonstrates how to fit simple feedforward neural networks to the classic **motorcycle accident data** (`mcycle` from the `MASS` package in R).  
We investigate how the number of hidden units (network capacity) affects prediction performance when trained on small random subsamples of the data.

---

##  Requirements

You’ll need the following R packages installed:

- MASS  
- ggplot2  
- torch  

---

##  How it works

1. The dataset `mcycle` is loaded from the **MASS** package.  
2. On each replication, 12 data points are randomly sampled for training.  
3. Inputs are **scaled** for stable neural network training.  
4. A **two-layer feedforward network** is trained:  
   - Input layer → Hidden layer (size = `parameters`) → ReLU → Output layer  
5. Model is trained using **Adam optimizer** and MSE loss.  
6. Predictions are evaluated on the **full dataset**.  
7. The experiment is repeated `R` times, and average MSE is reported.  
8. We loop across a set of hidden layer sizes to compare performance.  

---

##  Outputs

- A table of average MSE values across different hidden layer sizes.  
- A plot showing how prediction error changes as network size increases (x-axis on log scale).  

---

##  Notes

- Large hidden sizes (e.g. 100,000) can result in **very large models** (hundreds of millions of parameters) that may not fit into memory. Adjust sizes depending on your machine.  
- Random sampling means results will vary slightly across runs.  
- You can adjust `R`, `epochs`, or learning rate `lr` for more stable estimates.

---

##  License

MIT License.
