library(torch)
library(MASS)
library(ggplot2)

nn_mcycle_mse <- function(parameters, R = 10, sample_points = 12, epochs = 1000, lr = 0.01) {
  
  # Load data
  data(mcycle)
  df <- mcycle
  
  mse_vals <- numeric(R)
  
  for (r in 1:R) { 
    
    # Sample points
    sample_idx <- sample(1:nrow(df), sample_points)
    x_train <- df$times[sample_idx]
    y_train <- df$accel[sample_idx]
    
    # Scale inputs (important for NN training)
    x_train_scaled <- scale(x_train)
    center <- attr(x_train_scaled, "scaled:center")
    scale_ <- attr(x_train_scaled, "scaled:scale")
    
    x_train_t <- torch_tensor(matrix(x_train_scaled, ncol=1), dtype=torch_float())
    y_train_t <- torch_tensor(matrix(y_train, ncol=1), dtype=torch_float())
    
    # Scale full data for prediction
    x_full_scaled <- (df$times - center) / scale_
    x_full_t <- torch_tensor(matrix(x_full_scaled, ncol=1), dtype=torch_float())
    
    # Define network
    net <- nn_module(
      initialize = function() {
        self$fc1 <- nn_linear(1, parameters)
        self$fc2 <- nn_linear(parameters, 1)
      },
      forward = function(x) {
        x %>% self$fc1() %>% nnf_relu() %>% self$fc2()
      }
    )
    
    model <- net()
    optimizer <- optim_adam(model$parameters, lr = lr)
    
    # Train
    for (epoch in 1:epochs) {
      optimizer$zero_grad()
      output <- model(x_train_t)
      loss <- nnf_mse_loss(output, y_train_t)
      loss$backward()
      optimizer$step()
    }
    
    # Predictions on full dataset
    pred_full <- as.numeric(model(x_full_t))
    mse_vals[r] <- mean((df$accel - pred_full)^2)
  }
  
  return(mean(mse_vals))
}

# Example usage:
nn_mcycle_mse(parameters = 1000, R = 10)


# Vector of parameter sizes
param_sizes <- c(10, 100, 1000, 10000, 20000, 30000,40000, 50000, 60000,70000,80000,90000, 100000)

# Run experiment for each size
results <- data.frame(
  parameters = param_sizes,
  mse = sapply(param_sizes, function(p) nn_mcycle_mse(p, R = 10))
)

print(results)

# Plot MSE vs parameters
ggplot(results, aes(x = parameters, y = mse)) +
  geom_line() + geom_point(size=2) +
  scale_x_log10() +   # log scale for clarity
  labs(title = "MSE vs Hidden Layer Size",
       x = "Hidden units (log scale)", y = "Average MSE") +
  theme_minimal()
