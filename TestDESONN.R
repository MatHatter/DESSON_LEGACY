source("DESONN.R")

################################################################################
#########
#test1
# Define input_size, output_size, and num_networks
# Generate synthetic Rdata for training
total_num_samples <- 1500
num_training_samples <- 1000
num_samples <- num_training_samples
input_size <- 10
output_size <- 1
num_networks <- 5
N <- 1
threshold <- 0.98
# lr <- 0.0001
# lambda <- 0.1

# Define the number of samples for each set
num_validation_samples <- 200
num_test_samples <- 300
num_training_samples <- total_num_samples - num_validation_samples - num_test_samples

# Create a random permutation of row indices
indices <- sample(1:total_num_samples)

# Split the indices into training, validation, and test sets
train_indices <- indices[1:num_training_samples]
validation_indices <- indices[(num_training_samples + 1):(num_training_samples + num_validation_samples)]
test_indices <- indices[(num_training_samples + num_validation_samples + 1):total_num_samples]

set.seed(123456)
X <- matrix(runif(num_samples * input_size), ncol = input_size) #1000x10
y <- as.matrix(apply(X, 1, function(x) sum(sin(x)) + rnorm(1, sd = 0.1))) #1000x1
set.seed(437)
X_v <- matrix(runif(num_validation_samples * input_size), ncol = input_size) #1000x10
y_v <- as.matrix(apply(X_v, 1, function(x) sum(sin(x)) + rnorm(1, sd = 0.1)))



# Create training, validation, and test sets
# X_train <- X[train_indices, ]
# y_train <- y[train_indices, ]
#
# X_validation <- X[validation_indices, ]
# y_validation <- y[validation_indices, ]
#
# X_test <- X[test_indices, ]
# y_test <- y[test_indices, ]
#Must clear environment first #TRAINING DATA UPDATE WEIGHTS SET TO FALSE
#Have to run never_ran_flag FALSE twice to get it to get the lists init
#$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$
#    ██████  ██████  ███    ██ ████████ ██████   ██████  ██          ██████   █████  ███    ██ ███████ ██  $$$$$$$$$$$$$$
#  ██      ██    ██ ████   ██    ██    ██   ██ ██    ██ ██          ██   ██ ██   ██ ████   ██ ██      ██   $$$$$$$$$$$$$$
# ██      ██    ██ ██ ██  ██    ██    ██████  ██    ██ ██          ██████  ███████ ██ ██  ██ █████   ██    $$$$$$$$$$$$$$
#██      ██    ██ ██  ██ ██    ██    ██   ██ ██    ██ ██          ██      ██   ██ ██  ██ ██ ██      ██     $$$$$$$$$$$$$$
#██████  ██████  ██   ████    ██    ██   ██  ██████  ███████     ██      ██   ██ ██   ████ ███████ ███████ $$$$$$$$$$$$$$
#$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$
showMeanBoxPlots <- TRUE
Losses_At_Optimal_Epoch_filenumber <- 3
writeTofiles <- FALSE
#########################################################################################################################
# learnOnlyTrainingRun <- TRUE
# learnOnlyTrainingRun <- FALSE
# update_weights <- TRUE
# update_biases <- TRUE
# never_ran_flag <<- TRUE

# never_ran_flag <<- FALSE
# update_weights <- FALSE
# update_biases <- FALSE
#########################################################################################################################
target_metric_name_best <<- 'MSE'
target_metric_name_worst <<- 'MSE'
metric_name <- 'MSE'
#########################################################################################################################

#########################################################################################################################
lr <- 0.001
# lr <- as.numeric(lr)
lambda <- 0.1
# lambda <- as.numeric(lambda)
# lr <- c(0.0001, 0.001, 0.01, 0.1)
# lambda <- c(0.1, 0.01, 0.001, 0.0001)

hyperparameter_grid <- expand.grid(lr = lr, lambda = lambda) %>%
    mutate_all(~ format(., scientific = FALSE))
#
# # Define the rows where "significant" should be TRUE
# significant_rows <- c(2, 5, 6, 9, 10, 13, 14)
#
# # Add a new column "significant" to hyperparameter_grid
# hyperparameter_grid$significant <- FALSE
#
# # Set the value of "significant" to TRUE for the specified rows
# hyperparameter_grid$significant[significant_rows] <- TRUE
#
# # Convert "significant" column to numeric (TRUE -> 1, FALSE -> 0)
# hyperparameter_grid$significant_numeric <- as.numeric(hyperparameter_grid$significant)
# # Convert "lr" and "lambda" columns to numeric
# hyperparameter_grid$lr <- as.numeric(hyperparameter_grid$lr)
# hyperparameter_grid$lambda <- as.numeric(hyperparameter_grid$lambda)
#
# # Calculate correlation between lr, lambda, and "significant" column
# correlation_matrix <- cor(hyperparameter_grid[, c("lr", "lambda", "significant_numeric")])
#
# # Display the correlation matrix
# correlation_matrix
#
#
# #$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$
#
# # Perform OLR
# olr_model <- olr(hyperparameter_grid[, c("lr", "lambda", "significant_numeric")], responseName = "significant_numeric", predictorNames = c("lr", "lambda"))
#
# # Summary of the model
# summary(olr_model)

# # Predictions
# predictions <- predict(olr_model, newdata = hyperparameter_grid)
#
# # Display predictions
# print(predictions)
#$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$

options(scipen=999)
# Subset the data frame
# subset = hyperparameter_grid[, c("lr", "lambda", "significant_numeric")] %>% filter(significant_numeric == 1)
#
# # Get unique values of 'lr' and 'lambda'
# unique_lr_subset <-  as.list(unique(subset$lr))
# unique_lambda_subset <-  as.list(unique(subset$lambda))
#
# unique_lr_subset <- as.list(unique(subset$lr))
# unique_lambda_subset <- as.list(unique(subset$lambda))
#
# new_grid <- expand.grid(lr = unique_lr_subset, lambda = unique_lambda_subset)
#
# subset2 <- subset %>%
#     filter(significant_numeric == 1) %>%
#     mutate(significant_numeric2 = ifelse(row_number() %in% c(1, 4, 5), 1, 0)) %>%
#     # select(-significant_numeric) %>%
#     filter(significant_numeric2 == 1)
#
# unique_lr_subset2 <- as.list(unique(subset2$lr))
# unique_lambda_subset2 <- as.list(unique(subset2$lambda))
#
# new_grid2 <- expand.grid(lr = unique_lr_subset2, lambda = unique_lambda_subset2)
# the idea of the loaded_run_results <- lapply(seq_along(loaded_run_results), function(i) {
# loaded_run_results[[1]]$run_id <- "Ensemble: 1 Model: 1"
# loaded_run_results[[2]]$run_id <- "Ensemble: 1 Model: 2"
# loaded_run_results[[3]]$run_id <- "Ensemble: 1 Model: 3"
# loaded_run_results[[4]]$run_id <- "Ensemble: 1 Model: 4"
# loaded_run_results[[5]]$run_id <- "Ensemble: 1 Model: 5"

loading_ensemble_1_run_ids <- TRUE

if(loading_ensemble_1_run_ids){

# Load the data from the RDS file
loaded_run_results <- readRDS("run_results_saved_21.rds")

# Assign each element of the loaded list to individual variables $performance_metric$MSE
loaded_run_results[[2]]$performance_metric$MSE

# Update the run_id for each sublist
loaded_run_results <- lapply(seq_along(loaded_run_results), function(i) {
    sublist <- loaded_run_results[[i]]
    sublist$run_id <- paste("Ensemble: 1 Model:", i)
    return(sublist)
})

# Assign each updated sublist to individual variables
run_results_1_1 <- loaded_run_results[[1]]
run_results_1_2 <- loaded_run_results[[2]]
run_results_1_3 <- loaded_run_results[[3]]
run_results_1_4 <- loaded_run_results[[4]]
run_results_1_5 <- loaded_run_results[[5]]
}


hyperparameter_grid_setup <- FALSE #FALSE means ready for temp

if(hyperparameter_grid_setup){
    # Initialize ensembles list
    ensembles_hyperparameter_grid <- list()  # Initialize temporary ensemble as an empty list
}else{
    # Initialize the ensembles list with main_ensemble containing the five lists
    ensembles <<- list(
        main_ensemble = list(
            run_results_1_1,
            run_results_1_2,
            run_results_1_3,
            run_results_1_4,
            run_results_1_5
        ),
        temp_ensemble = list() # Initialize temporary ensemble as an empty list
    )
}

# Iterate over each row of the hyperparameter grid
for (j in 1:2) {
# for (j in 1:nrow(hyperparameter_grid)) {
# for (j in 1:nrow(new_grid)) {
# for (j in 1:nrow(new_grid2)) {
    # Get lr and lambda values for the current row
    # lr <- as.numeric(hyperparameter_grid[j, "lr"])
    # lambda <- as.numeric(hyperparameter_grid[j, "lambda"])

Run1 <- TRUE
Run2 <- FALSE
Run3 <- FALSE
Run2.1 <- FALSE

if (Run1 == TRUE && Run2 == FALSE && Run3 == FALSE && Run2.1 == FALSE){
    learnOnlyTrainingRun <- FALSE
    update_weights <- TRUE
    update_biases <- TRUE
    never_ran_flag <- TRUE
}else if (Run1 == FALSE && Run2 == TRUE && Run3 == FALSE && Run2.1 == FALSE){
    learnOnlyTrainingRun <- FALSE
    update_weights <- FALSE
    update_biases <- FALSE
    never_ran_flag <- FALSE
}else if (Run1 == FALSE && Run2 == FALSE && Run3 == TRUE && Run2.1 == FALSE){
    learnOnlyTrainingRun <- TRUE
    update_weights <- FALSE
    update_biases <- FALSE
    never_ran_flag <- TRUE
}else if (Run1 == FALSE && Run2 == FALSE && Run3 == FALSE && Run2.1 == TRUE){ #Error in match(x, table, nomatch = 0L) : 'match' requires vector arguments
    learnOnlyTrainingRun <- FALSE
    update_weights <- TRUE
    update_biases <- TRUE
    never_ran_flag <- FALSE
}

if(never_ran_flag == FALSE) { #length(my_optimal_epoch_out_vector) > 1

    if (!exists("my_optimal_epoch_out_vector") || is.null(my_optimal_epoch_out_vector[[1]]) || is.na(my_optimal_epoch_out_vector[[1]])) {
        my_optimal_epoch_out_vector <- vector("list", length(1:num_networks))  # Initialize your list
        my_optimal_epoch_out_vector <- num_epochs_check
    }
    #num_epochs <- max(unlist(my_optimal_epoch_out_vector)) + 7
    num_epochs <<- my_optimal_epoch_out_vector
    #num_epochs_max <<- max(unlist(my_optimal_epoch_out_vector))

    DESONN_model_2 <- DESONN$new(num_networks = num_networks, input_size = input_size, output_size = output_size, N = N,  lambda = lambda, ensemble_number = ensemble_number)
    DESONN_model <<- DESONN_model_2
    SecondRunDESONN <- DESONN_model_2$train(X_v, y_v, lr, ensemble_number = j, num_epochs, threshold)

    if(hyperparameter_grid_setup){
        ensembles_hyperparameter_grid[[j]] <- results_list
    }else{

        prune_result <<- prune_network_from_ensemble(ensembles[[1]], MSE)
        main_ensemble_copy_return <- add_network_to_ensemble(ensembles, metric_name, removed_network, ensemble_number = j)
        # After finishing the inner loop, update the temporary ensemble (second list) in ensembles
        ensembles[[2]] <- ensembles$temp_ensemble
    }

    print("old vector used")
    #print(findout)
    # print(head(X))
}else{

    if (!exists("my_optimal_epoch_out_vector")) {
        my_optimal_epoch_out_vector <- vector("list", length(1:num_networks))  # Initialize your list
    }

    # print(head(X))
    num_epochs <<- 101
    never_ran_flag <- TRUE
    # Train your DESONN model

    DESONN_model_1 <- DESONN$new(num_networks = num_networks, input_size = input_size, output_size = output_size, N = N,  lambda = lambda, ensemble_number = ensemble_number)
    DESONN_model <<- DESONN_model_1
    FirstRunDESONN <- DESONN_model_1$train(X_v, y_v, lr, ensemble_number = j, num_epochs, threshold)

    if(hyperparameter_grid_setup){
        ensembles_hyperparameter_grid[[j]] <- results_list
    }else{
        print("before prune and add")
        # Prune the worst-performing model
        pruned_result <- prune_network_from_ensemble(ensembles, metric_name)

        # Check if a model was removed and if so, add a new model
        if (!is.null(pruned_result$removed_network)) {
            # Call add_network_to_ensemble to add a new model
            main_ensemble_copy_return <- add_network_to_ensemble(pruned_result$updated_ensemble, metric_name, pruned_result$removed_network, ensemble_number = j)
        } else {
            cat("No model removed. No need to add a new model.\n")
        }

        print("after prune and add")

        # After finishing the inner loop, update the temporary ensemble (second list) in ensembles
        #ensembles[[2]] <- ensembles$temp_ensemble
    }

    print("num_epochs <- 100 initialized")
    #print(findout)
    # print(head(X))
}

# Initialize an empty data frame to store the results
losses_df <- data.frame(Excel_File = character(), Losses_At_Optimal_Epoch = numeric())

output_directory <- "C:/Users/wfky1/OneDrive/Documents/R/DESONN/runs/subruns/subruns2/subruns3/tuning/"
# When running the learnOnlyTrainingRun <- TRUE this is really a temp list of list's data frame, because it needs to use the old coding's workflow.
# For each list in 'results', convert it to a dataframe and write it to a separate Excel workbook

if (learnOnlyTrainingRun == FALSE && update_weights == TRUE && update_biases == TRUE && never_ran_flag == TRUE){

    results <- list(run_results_1_1, run_results_1_2, run_results_1_3, run_results_1_4, run_results_1_5)  # replace list1, list2, list3 with your lists


    for (i in seq_along(results)) {

        model <- DESONN_model$ensemble[[i]]
        ensemble_name <- attr(model, "ensemble_name")
        model_name <- attr(model, "model_name")

        # Convert each item in the list to a dataframe
        df_list <- lapply(results[[i]], function(x) {
            if (!is.null(x) && !is.list(x) && !is.function(x)) {
                tryCatch(as.data.frame(unlist(x)), error = function(e) NULL)
            } else {
                NULL  # Skip elements that cannot be converted to a dataframe
            }
        })

        # Remove any NULL elements from the list
        df_list <- df_list[!sapply(df_list, is.null)]

        if (writeTofiles){
        # Write each dataframe to a separate sheet in a new Excel workbook
        write_xlsx(df_list, path = paste0(output_directory, "LearnOnlyFWEIGHTSBIASESTTNRTval", i, "grid", j,"2.xlsx"))
        }
        ##@New request@$##
        # Extract the losses at optimal epoch
        losses <- results[[i]]$lossesatoptimalepoch
        num_epochs_result <- results[[i]]$num_epochs

        # Create a data frame with the Excel file name and losses
        df <- data.frame(Excel_File = paste0("LearnOnlyFWEIGHTSBIASESTTNRTval", i, "grid", j,"2.xlsx"),
                         Ensemble_Model = paste("Ensemble:", ensemble_name, "Model:", model_name),
                         Losses_At_Optimal_Epoch = ifelse(length(losses) > 0, losses, NA),
                         lr = lr,
                         lambda = lambda,
                         num_epochs = ifelse(length(num_epochs_result) > 0, num_epochs_result, NA))

        # Append the data frame to the losses_df
        losses_df <- rbind(losses_df, df)
    }


    }else if (learnOnlyTrainingRun == FALSE && update_weights == FALSE && update_biases == FALSE && never_ran_flag == FALSE){

        results <- list(run_results_2_1, run_results_2_2, run_results_2_3, run_results_2_4, run_results_2_5)  # replace list1, list2, list3 with your lists

for (i in seq_along(results)) {

    model <- DESONN_model$ensemble[[i]]
    ensemble_name <- attr(model, "ensemble_name")
    model_name <- attr(model, "model_name")

    # Convert each item in the list to a dataframe
    df_list <- lapply(results[[i]], function(x) {
        if (!is.null(x) && !is.list(x) && !is.function(x)) {
            tryCatch(as.data.frame(unlist(x)), error = function(e) NULL)
        } else {
            NULL  # Skip elements that cannot be converted to a dataframe
        }
    })

    # Remove any NULL elements from the list
    df_list <- df_list[!sapply(df_list, is.null)]
    if (writeTofiles){
    # Write each dataframe to a separate sheet in a new Excel workbook
    write_xlsx(df_list, path = paste0(output_directory, "LearnOnlyFWEIGHTSBIASESFFNRF_checkval", i, ".xlsx"))
    }
}

        ##@New request@$##
        # Extract the losses at optimal epoch
        losses <- results[[i]]$lossesatoptimalepoch
        num_epochs_result <- results[[i]]$num_epochs

        # Create a data frame with the Excel file name and losses
        df <- data.frame(Excel_File = paste0("LearnOnlyFWEIGHTSBIASESFFNRF_checkval", i, "grid", j,"2.xlsx"),
                         Ensemble_Model = paste("Ensemble:", ensemble_name, "Model:", model_name),
                         Losses_At_Optimal_Epoch = ifelse(length(losses) > 0, losses, NA),
                         lr = lr,
                         lambda = lambda,
                         num_epochs = ifelse(length(num_epochs_result) > 0, num_epochs_result, NA))

        # Append the data frame to the losses_df
        losses_df <- rbind(losses_df, df)
        }


# Define the path for the final Excel file
final_file_path <- paste0("C:/Users/wfky1/OneDrive/Documents/R/DESONN/runs/subruns/subruns2/subruns3/tuning/tuningwithNewTable/Losses_At_Optimal_Epoch", Losses_At_Optimal_Epoch_filenumber, ".xlsx")
if (writeTofiles){
# Check if the final Excel file already exists
if (file.exists(final_file_path)) {
    # If the file exists, read the existing data and append the new data
    existing_data <- read_xlsx(final_file_path)
    final_df <- rbind(existing_data, losses_df)
} else {
    # If the file does not exist, use the new data
    final_df <- losses_df
}

# Write final_df to the final Excel file
write_xlsx(final_df, path = final_file_path)
}
if(learnOnlyTrainingRun == TRUE && update_weights == FALSE && update_biases == FALSE && never_ran_flag == TRUE){

resultsnewrun <- list(results_list_learnOnly_1_1, results_list_learnOnly_1_2, results_list_learnOnly_1_3, results_list_learnOnly_1_4, results_list_learnOnly_1_5)

# For each list in 'results', convert it to a dataframe and write it to a separate Excel workbook
for (i in seq_along(resultsnewrun)) {
    # Convert each item in the list to a dataframe
    df_list <- lapply(resultsnewrun[[i]], function(x) {
        if (!is.null(x) && !is.list(x) && !is.function(x)) {
            tryCatch(as.data.frame(unlist(x)), error = function(e) NULL)
        } else {
            NULL  # Skip elements that cannot be converted to a dataframe
        }
    })

    # Remove any NULL elements from the list
    df_list <- df_list[!sapply(df_list, is.null)]
    if (writeTofiles){
    # Write each dataframe to a separate sheet in a new Excel workbook
    write_xlsx(df_list, path = paste0(output_directory, "LearnOnlyTWEIGHTSBIASESFFNRT", i, ".xlsx"))
    }
}}}



# }else if(learnOnlyTrainingRun == TRUE && update_weights == FALSE && update_biases == FALSE && never_ran_flag == FALSE){
#
#     resultsnewrun <- list(new_list_run_results_1_1, new_list_run_results_1_2, new_list_run_results_1_3, new_list_run_results_1_4, new_list_run_results_1_5)
#
#     # For each list in 'resultsnewrun', convert it to a dataframe and write it to a separate Excel workbook
#     for (i in seq_along(resultsnewrun)) {
#         # Convert each item in the list to a dataframe
#         df_list <- lapply(resultsnewrun[[i]], function(x) {
#             if (!is.null(x) && !is.list(x) && !is.function(x)) {
#                 tryCatch(as.data.frame(unlist(x)), error = function(e) NULL)
#             } else {
#                 NULL  # Skip elements that cannot be converted to a dataframe
#             }
#         })
#
#         # Remove any NULL elements from the list
#         df_list <- df_list[!sapply(df_list, is.null)]
#
#         # Write each dataframe to a separate sheet in a new Excel workbook
#         write_xlsx(df_list, path = paste0(output_directory, "LearnOnlyTWEIGHTSBIASESFFNRF", i, ".xlsx"))
# }
#
# }
# Create training, validation, and test sets


# Optionally, print the dimensions to check
# cat("Training set size: ", dim(X_train), "\n")
# cat("Validation set size: ", dim(X_validation), "\n")
# cat("Test set size: ", dim(X_test), "\n")
#
# # Calculate evaluation metrics
# mse <- mean((y_test - predictions)^2)
# rmse <- sqrt(mse)
# mae <- mean(abs(y_test - predictions))
#
# # Print the evaluation metrics
# cat("Mean Squared Error (MSE):", mse, "\n")
# cat("Root Mean Squared Error (RMSE):", rmse, "\n")
# cat("Mean Absolute Error (MAE):", mae, "\n")
#
# # Plot actual vs. predicted values for test data
# plot(y_test, predictions, main = "Actual vs. Predicted (Test Data)", xlab = "Actual", ylab = "Predicted")
# abline(a = 0, b = 1, col = "red")

#########
#test1 end

# After running your code, jump to the other script
# tryCatch({
#     # Your code that may encounter an error
#     source("C:/Users/wfky1/OneDrive/Documents/R/DESONN/DESONN.R")
# }, error = function(e) {
#     # Handle the error
#     print(paste("Error:", e$message))
#     # Add code to break out of the stuck state or recover from the error
# })




run_results_saved <- list(run_results_1_1, run_results_1_2, run_results_1_3, run_results_1_4, run_results_1_5)

# Define the base file name
base_file_name <- "run_results_saved"

# Define a function to generate a new file name
generate_new_file_name <- function(base_name) {
    i <- 1
    new_file_name <- paste0(base_name, "_", i, ".rds")
    while (file.exists(new_file_name)) {
        i <- i + 1
        new_file_name <- paste0(base_name, "_", i, ".rds")
    }
    return(new_file_name)
}

# Check if the file already exists
if (file.exists(paste0(base_file_name, ".rds"))) {
    # Generate a new file name
    file_name <- generate_new_file_name(base_file_name)
} else {
    # Use the base file name
    file_name <- paste0(base_file_name, ".rds")
}

# Save the data to an RDS file
saveRDS(run_results_saved, file_name)

cat("Data saved to file:", file_name, "\n")
