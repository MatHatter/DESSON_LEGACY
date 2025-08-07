function(showlibraries){
# install.packages("R6")
# install.packages("tensorflow")
# install.packages("cluster")
# install.packages("fpc", type = "source")
# install.packages("rlist")
library(R6)
library(cluster)
library(fpc)
library(tibble)
library(dplyr)
library(tidyverse)
library(ggplot2)
library(plotly)
library(gridExtra)
library(olr)
library(rlist)
library(writexl)
library(readxl)
library(tidyr)
library(purrr)
}
#$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$
#_____/\\\\\\\\\\\__________/\\\\\________/\\\\\_____/\\\___/\\\\\_____/\\\_$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$
#___/\\\/////////\\\______/\\\///\\\_____\/\\\\\\___\/\\\__\/\\\\\\___\/\\\_$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$
#__\//\\\______\///_____/\\\/__\///\\\___\/\\\/\\\__\/\\\__\/\\\/\\\__\/\\\_$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$
#___\////\\\___________/\\\______\//\\\__\/\\\//\\\_\/\\\__\/\\\//\\\_\/\\\_$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$
#______\////\\\_______\/\\\_______\/\\\__\/\\\\//\\\\/\\\__\/\\\\//\\\\/\\\_$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$
#_________\////\\\____\//\\\______/\\\___\/\\\_\//\\\/\\\__\/\\\_\//\\\/\\\_$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$
#__/\\\______\//\\\____\///\\\__/\\\_____\/\\\__\//\\\\\\__\/\\\__\//\\\\\\_$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$
#_\///\\\\\\\\\\\/_______\///\\\\\/______\/\\\___\//\\\\\__\/\\\___\//\\\\\_$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$
#___\///////////___________\/////________\///_____\/////___\///_____\/////_$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$
#$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$
# Step 1: Define the Self-Organizing Neural Network (SONN) class
SONN <- R6Class(
    "SONN",
    public = list(
        input_size = NULL,  # Define input_size as a public property
        output_size = NULL,
        lambda = NULL,
        weights = NULL,
        biases = NULL,
        N = NULL,
        map = NULL,
        threshold = NULL,
        model_iter_num = NULL,
        optimal_epoch = NULL,
        # Constructor
        initialize = function(input_size, output_size, Rdata = NULL, N,  lambda) {
            # Initialize SONN parameters and architecture
            # Define functions for self-organization, learning, and prediction
            self$input_size <- input_size
            self$output_size <- output_size
            self$lambda <- lambda  # Regularization parameter
            # Initialize weights and biases

            self$weights <- matrix(runif(input_size *  output_size), ncol = output_size, nrow = input_size) #should highly consider removing column if not relevant

            self$biases <- rnorm(output_size, mean = 0, sd = 0.01)
            weights_stored <<- as.matrix(self$weights)
            biases_stored <<- as.matrix(self$biases)
            # Function to find factors of N that are as close as possible to each other
            find_grid_dimensions <- function(N) {
                factors <- unlist(sapply(1:floor(sqrt(N)), function(x) {
                    if (N %% x == 0) return(c(x, N / x))
                }))
                factors <- sort(unique(factors))  # Sort and remove duplicates

                # Find the index of the factor that is closest to the square root of N
                sqrt_N <- sqrt(N)
                idx <- which.min(abs(factors - sqrt_N))

                # Return the pair of factors closest to each other
                c(factors[idx], N / factors[idx])
            }

            # Use the function to dynamically calculate grid_rows and grid_cols
            grid_dimensions <- find_grid_dimensions(N)
            grid_rows <- grid_dimensions[1]
            grid_cols <- grid_dimensions[2]

            self$map <- matrix(1:N, nrow = grid_rows, ncol = grid_cols)

        },
        # Method to load weights
        load_weights = function(new_weights) {
            self$weights <- new_weights
        },
        # Method to load weights
        load_biases = function(new_biases) {
            self$biases <- new_biases
        },
        # Method to perform self-organization
        self_organize = function(Rdata, lr) {
            # # Normalize the input data
            # normalized_Rdata <- self$normalize_data(Rdata)

            # Calculate the outputs for all inputs in normalized_Rdata
            outputs <- (Rdata %*% self$weights) + self$biases

            error_1000x10 <- Rdata - do.call(cbind, replicate(ncol(Rdata), outputs, simplify = FALSE))

            # Update weights and biases based on the self-organization algorithm
            self$weights <- self$weights - (lr * apply(t(error_1000x10) %*% Rdata, 2, mean)) # Update weights
            self$biases <- self$biases - (lr * colSums(error_1000x10))
        },
        # Method to perform learning
        learn = function(Rdata, labels, lr) {
            start_time <- Sys.time()
            # # Combine y and X into a single dataframe with y as the first column
            # dataset <- cbind(labels, data.frame(Rdata))
            #
            # # Optionally, you can set column names for X and y
            # colnames(dataset) <- c("y", paste0("X", 1:input_size))
            #
            # responseName <- 'y'
            #
            # predictorNames <- c("X1", "X2", "X3", "X4", "X5", "X6", "X7", "X8", "X9", "X10")
            #
            # olr1 <- suppressMessages(olr(dataset, responseName, predictorNames, adjr2 = FALSE))
            #
            #
            # coefficients_olr <- olr1$coefficients
            #
            # # Extract the estimates from coefficients_olr
            # estimates <- coefficients_olr[2:(length(predictorNames)+1)]

            # Apply the estimates to each column of Rdata
            #Rdata_olr <- Rdata %*% diag(estimates)

            # Apply the weights and biases of the neural network
            predicted_output <- Rdata %*% self$weights + self$biases #_olr
            # predicted_output_learn <- predicted_output
            # if(learnOnlyTrainingRun == TRUE){
            # predicted_output_learn_temp <<- predicted_output_learn
            # }
            # Calculate the error for the entire dataset
            error <<- labels - predicted_output

            # Update the weights; note that we need to transpose the input to match the dimensions
            self$weights <- self$weights - (lr * t(Rdata) %*% error)

            # Update the biases
            self$biases <- self$biases - (lr * colSums(error))

            weights_record_learn <<-  as.matrix(self$weights)
            biases_record_learn <<-  as.matrix(self$biases)
            end_time <- Sys.time()

            # Calculate the prediction time
            learn_time <- as.numeric(difftime(end_time, start_time, units = "secs"))

            return(list(predicted_output_learn = predicted_output,  learn_time = learn_time, weights_record_learn = weights_record_learn, biases_record_learn = biases_record_learn))
        },
        # Method to perform prediction
        predict = function(Rdata) {
            start_time <- Sys.time()

            # Calculate the predicted output for each input
            predicted_output <- (Rdata %*% self$weights) + self$biases
            end_time <- Sys.time()

            # Calculate the prediction time
            prediction_time <- as.numeric(difftime(end_time, start_time, units = "secs"))

            return(list(predicted_output = predicted_output, prediction_time = prediction_time))
        },
        # Method for training the SONN with L2 regularization
        train_with_l2_regularization = function(Rdata, labels, lr, num_epochs, model_iter_num, update_weights, update_biases) {
            start_time <- Sys.time()
            # Convert labels to a column matrix if it is a vector
            if (is.vector(labels)) {

                labels <- matrix(labels, ncol = 1)
            }

            if(never_ran_flag == TRUE) {

                losses <- numeric(num_epochs)

                epoch_in_list <- num_epochs

                }else{

                epoch_in_list <-  num_epochs[[model_iter_num]] #if error here, you need to run all over again.

                losses <- vector("list", length = epoch_in_list)

                }

            # Initialize variables to store the previous weights and biases
            prev_weights <- NULL
            prev_biases <- NULL

            for (epoch in 1:epoch_in_list) {
                #print(paste("Epoch:", epoch))
                num_epochs_check <<- num_epochs
                # Calculate the predicted output for the entire Rdata
                predicted_output <- self$predict(Rdata)
                findout <<- head(predicted_output$predicted_output)
                # Calculate the error for the entire dataset
                error_1000x1 <- labels - predicted_output$predicted_output

                # Calculate the L2 regularization term
                l2_loss <- self$lambda * sum(self$weights^2)

                # Record the loss (mean squared error) for the current epoch
                losses[[epoch]] <- mean(error_1000x1^2) + l2_loss

                error_1000x10 <- do.call(cbind, replicate(ncol(Rdata), error_1000x1, simplify = FALSE))
                # Update the weights with L2 regularization
                if (update_weights) {
                    # Update the weights with L2 regularization
                    weight_update <- (self$lambda * self$weights) - (lr * apply(t(error_1000x10) %*% Rdata, 2, mean))
#                   print(paste("Weight update:", round(weight_update,6)))
                    self$weights <- self$weights - weight_update

                    # Calculate weight difference from previous epoch
                    if (!is.null(prev_weights)) {
                        weight_diff <- weight_update[1] - prev_weights[1]
#                   print(paste("Weight difference from previous epoch:", round(weight_diff, 6)))
                    }

                    # Update previous weights
                    prev_weights <- weight_update[1]
                }
                weights_record <<- as.matrix(self$weights) #might have to be global for new_network DESONN Initialization

                if (update_biases) {

                    # Update the biases
                    self$biases <- self$biases - (lr * apply(error_1000x10, 2, mean))
#                print(paste("Biases:", dim(as.matrix(self$biases))))
                    # Calculate bias difference from previous epoch
                    if (!is.null(prev_biases)) {
                        bias_diff <- self$biases[1] - prev_biases[1]
#                    print(paste("Bias difference from previous epoch:", round(bias_diff, 6)))
                    }

                    # Update previous biases
                    prev_biases <- self$biases
                }

                biases_record <<- as.matrix(self$biases) #might have to be global for new_network DESONN Initialization

                # Print the loss for the current epoch
#                print(paste("Loss for epoch", epoch, ":", round(losses[epoch],6)))

            }
            end_time <- Sys.time()

            # Calculate the training time
            training_time <- as.numeric(difftime(end_time, start_time, units = "secs"))
            if(never_ran_flag == TRUE) {
            # Find the index where the validation loss starts to increase
            optimal_epoch <- which(diff(losses) > 0)[1]
            }else if(never_ran_flag == FALSE){
            losses <- unlist(losses)
            optimal_epoch <- which(diff(losses) > 0)[1]
            # Print the last element in list because we ran before and it is the optimal so it won't show on the graph (unless you explicitly define it like this)
                # if(is.na(optimal_epoch)){
                #     optimal_epoch <- losses[[length(losses)]]
                # }
            }
            # Plot the loss over epochs
            plot(losses, type = 'l', main = paste('Loss Over Epochs for SONN', model_iter_num), xlab = 'Epoch', ylab = 'Loss', col = 'turquoise', lwd = 2.0)

            # Add a point or line indicating the optimal epoch
            points(optimal_epoch, losses[optimal_epoch], col = 'limegreen', pch = 16)
            lossesatoptimalepoch <- losses[optimal_epoch]
            # Add text for the equation
            eq <- paste("Optimal Epoch:", optimal_epoch, "\nLoss:", round(losses[optimal_epoch], 2))
            text(optimal_epoch - 0.7, losses[optimal_epoch] + 1.2, eq, pos = 4, col = "limegreen", adj = 0)

            # Return the predicted output
            return(list(predicted_output_l2 = predicted_output, training_time = training_time, optimal_epoch = optimal_epoch, weights_record = weights_record, biases_record = biases_record, lossesatoptimalepoch = lossesatoptimalepoch))

        },
        # # Method to calculate performance and relevance
        # calculate_metrics = function(Rdata) {
        #
        #     # Calculate performance
        #     self$performance <-  <- self, Rdata)
        #     # Calculate relevance
        #     self$relevance <- calculate_relevance(self, Rdata)
        # },
        # Method to get the neuron's position in the map
        get_neuron_position = function(neuron_index) {
            if (is.null(self$map)) {
                stop("Map has not been initialized.")
            }
            return(which(self$map == neuron_index, arr.ind = TRUE))
        },
        # Custom print method
        print = function() {
            # cat("SONN Object\n")
            # cat("Weights:\n")
            # print(self$weights)
            # cat("Biases:\n")
            # print(self$biases)
            # cat("Map:\n")
            # print(self$map)
            # Print other properties and methods as needed
        }
    )
)
#$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$
#________  ___________ _________________    _______    _______   $$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$
#\______ \ \_   _____//   _____/\_____  \   \      \   \      \  $$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$
# |    |  \ |    __)_ \_____  \  /   |   \  /   |   \  /   |   \ $$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$
# |    `   \|        \/        \/    |    \/    |    \/    |    \$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$
#/_______  /_______  /_______  /\_______  /\____|__  /\____|__ / $$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$
#    \/        \/        \/         \/         \/         \/     $$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$
#$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$

# Step 2: Define the Dynamic Ensemble of Self-Organizing Neural Networks (DESONN) class
DESONN <- R6Class(
    "DESONN",
    public = list(
        ensemble = NULL,  # Define ensemble as a public property
        performance = NULL,   # Initialize performance as NULL
        relevance = NULL,     # Initialize relevance as NULL
        performance_augmentation = NULL,  # Add this line
        relevance_augmentation = NULL,  # Add this line if you plan to use it
        results_list_learnOnly = NULL,
        results_list = NULL,
        predicted_outputAndTime = NULL,
        #ensemble_number = NULL,
        # Constructor
        initialize = function(num_networks, input_size, output_size, N, lambda, ensemble_number) {


            # Initialize an ensemble of SONN networks
            self$ensemble <- lapply(1:num_networks, function(i) {
                ensemble_number <- j
                # Name each model and ensemble
                ensemble_name <- ensemble_number #paste("ensemble", ensemble_number, sep = "_")
                model_name <- i #paste("model", i, sep = "_")

                if (never_ran_flag == FALSE) {
                    # Get the variable name dynamically
                    result_variable_name <- paste0("run_results_1_", i)
                    cat("Trying to get variable:", result_variable_name, "\n")
                    run_result <<- vector("list", length(self$ensemble))
                    weights_record_extract <- vector("list", length(self$ensemble))
                    biases_record_extract <- vector("list", length(self$ensemble))

                    # Ensure the variable exists before accessing it
                    if (exists(result_variable_name, envir = .GlobalEnv)) {
                        # Access the variable using get()
                        run_result[[i]] <<- get(result_variable_name, envir = .GlobalEnv)

                        if (!is.null(run_result[[i]]$weights_record) && !is.null(run_result[[i]]$biases_record)) {
                            weights_record_extract[[i]] <- run_result[[i]]$weights_record
                            biases_record_extract[[i]] <- run_result[[i]]$biases_record
                        } else {
                            stop(paste("Weights or biases not found in", result_variable_name))
                        }
                    } else {
                        stop(paste("Variable", result_variable_name, "does not exist."))
                    }
                }



                # Instantiate SONN without passing weights_record and biases_record;
                new_network <- SONN$new(input_size = input_size, output_size = output_size, N = N, lambda = lambda)

                # Set names for the model
                attr(new_network, "ensemble_name") <- ensemble_name
                attr(new_network, "model_name") <- model_name

                if (never_ran_flag == FALSE) {

                    # Load weights and biases for the current iteration
                    new_network$load_weights(new_weights = weights_record_extract[[i]])
                    new_network$load_biases(new_biases = biases_record_extract[[i]][1,])

                }



                return(new_network)

            })
            self$predicted_outputAndTime <<- list() #vector("list", length(self$ensemble) * 2) #* nrow(hyperparameter_grid))
            results_list_learnOnly <<- list() #vector("list", length(self$ensemble) * 2) #* nrow(hyperparameter_grid))
            results_list <<- list() #vector("list", length(self$ensemble) * 2) #* nrow(hyperparameter_grid))
            ensembles$main_ensemble <<- list(
                run_results_1_1,
                run_results_1_2,
                run_results_1_3,
                run_results_1_4,
                run_results_1_5
            )
            ensembles$temp_ensemble <<- vector("list", length(self$ensemble))


        },
        # Method to normalize input data
        normalize_data = function(Rdata) {
            # Calculate mean and standard deviation for each feature
            means <- colMeans(Rdata)
            std_devs <- apply(Rdata, 2, sd)

            # Normalize the data
            normalized_Rdata <- scale(Rdata, center = means, scale = std_devs)

            return(normalized_Rdata)
        },
        train = function(Rdata, labels, lr, ensemble_number, num_epochs, threshold) {

            # Normalize the input and output data
            normalized_Rdata <- self$normalize_data(Rdata)
            normalized_labels <- self$normalize_data(labels)

            # Initialize lists to store results
            all_predicted_outputAndTime <- vector("list", length(self$ensemble))
            all_predicted_outputs_learn <- vector("list", length(self$ensemble))
            all_predicted_outputs <- vector("list", length(self$ensemble))
            all_prediction_times <- vector("list", length(self$ensemble))
            all_learn_times <- vector("list", length(self$ensemble))
            all_ensemble_name_model_name <- vector("list", length(self$ensemble))
            all_model_iter_num <- vector("list", length(self$ensemble))

            if (never_ran_flag == TRUE) {
                for (i in 1:length(self$ensemble)) {
                    # Add Ensemble and Model names to performance_list
                    ensemble_name <- attr(self$ensemble[[i]], "ensemble_name")
                    model_name <- attr(self$ensemble[[i]], "model_name")



                    ensemble_name_model_name <- paste("Ensemble:", ensemble_name, "Model:", model_name)

                    model_iter_num <- i

                    self$ensemble[[i]]$self_organize(Rdata, lr)

                    if (learnOnlyTrainingRun == FALSE) {
                        learn_results <- self$ensemble[[i]]$learn(Rdata, labels, lr)
                        predicted_outputAndTime <<- suppressMessages(invisible(
                            self$ensemble[[i]]$train_with_l2_regularization(
                                Rdata, labels, lr, num_epochs, model_iter_num, update_weights, update_biases
                            )))

                        all_ensemble_name_model_name[[i]] <- ensemble_name_model_name
                        all_model_iter_num[[i]] <- model_iter_num

                        all_predicted_outputAndTime[[i]] <- list(
                            predicted_output = predicted_outputAndTime$predicted_output_l2$predicted_output,
                            prediction_time = predicted_outputAndTime$predicted_output_l2$prediction_time,
                            training_time = predicted_outputAndTime$training_time,
                            optimal_epoch = predicted_outputAndTime$optimal_epoch,
                            weights_record = predicted_outputAndTime$weights_record,
                            biases_record = predicted_outputAndTime$biases_record,
                            losses_at_optimal_epoch = predicted_outputAndTime$lossesatoptimalepoch
                        )

                        # Store the predictions and prediction times for this iteration
                        all_predicted_outputs[[i]] <- predicted_outputAndTime$predicted_output_l2$predicted_output
                        all_prediction_times[[i]] <- predicted_outputAndTime$predicted_output_l2$prediction_time

                        my_optimal_epoch_out_vector[[i]] <<- predicted_outputAndTime$optimal_epoch
                    } else if (learnOnlyTrainingRun == TRUE) {
                        learn_results <- self$ensemble[[i]]$learn(Rdata, labels, lr)
                        all_learn_times[[i]] <- learn_results$learn_time
                        all_predicted_outputs_learn[[i]] <- learn_results$predicted_output_learn
                        all_ensemble_name_model_name[[i]] <- ensemble_name_model_name
                        all_model_iter_num[[i]] <- model_iter_num
                    }
                }

                if (learnOnlyTrainingRun == FALSE) {
                    print(all_ensemble_name_model_name)
                    all_ensemble_name_model_name <<- do.call(c, all_ensemble_name_model_name)

                    performance_relevance_plots <- self$update_performance_and_relevance(
                        Rdata, labels, lr, ensemble_number, model_iter_num = all_model_iter_num, num_epochs, threshold,
                        learn_results = learn_results,
                        predicted_output_list = all_predicted_outputs,
                        learn_time = NULL,
                        prediction_time_list = all_prediction_times, run_id = all_ensemble_name_model_name, all_predicted_outputAndTime = all_predicted_outputAndTime
                    )
                }
                else if (learnOnlyTrainingRun == TRUE) {
                    all_learn_times <<- do.call(c, all_learn_times)
                    all_predicted_outputs_learn <<- do.call(c, all_predicted_outputs_learn)
                    #all_ensemble_name_model_name <<- do.call(c, all_ensemble_name_model_name)

                    performance_relevance_plots <- self$update_performance_and_relevance(
                        Rdata, labels, lr, ensemble_number, model_iter_num = all_model_iter_num, num_epochs, threshold,
                        learn_results = learn_results,
                        predicted_output_list = all_predicted_outputs_learn,
                        learn_time = all_learn_times,
                        prediction_time_list = NULL, run_id = all_ensemble_name_model_name, all_predicted_outputAndTime = all_predicted_outputAndTime
                    )
                }
            } else if (never_ran_flag == FALSE) {
                for (i in 1:length(self$ensemble)) {
                    # Add Ensemble and Model names to performance_list
                    ensemble_name <- attr(self$ensemble[[i]], "ensemble_name")
                    model_name <- attr(self$ensemble[[i]], "model_name")

                    ensemble_name_model_name <- paste("Ensemble:", ensemble_name, "Model:", model_name)
                    all_ensemble_name_model_name[[i]] <- ensemble_name_model_name
                    model_iter_num <- i
                    all_model_iter_num[[i]] <- model_iter_num

                    if (learnOnlyTrainingRun == FALSE) {
                        predicted_outputAndTime <<- suppressMessages(invisible(
                            self$ensemble[[i]]$train_with_l2_regularization(
                                Rdata, labels, lr, num_epochs, model_iter_num, update_weights, update_biases
                            )))

                        all_predicted_outputAndTime[[i]] <- list(
                            predicted_output = predicted_outputAndTime$predicted_output_l2$predicted_output,
                            prediction_time = predicted_outputAndTime$predicted_output_l2$prediction_time,
                            training_time = predicted_outputAndTime$training_time,
                            optimal_epoch = predicted_outputAndTime$optimal_epoch,
                            weights_record = predicted_outputAndTime$weights_record,
                            biases_record = predicted_outputAndTime$biases_record,
                            losses_at_optimal_epoch = predicted_outputAndTime$lossesatoptimalepoch
                        )

                        # Store the predictions and prediction times for this iteration
                        all_predicted_outputs[[i]] <- predicted_outputAndTime$predicted_output_l2$predicted_output
                        all_prediction_times[[i]] <- predicted_outputAndTime$predicted_output_l2$prediction_time

                        my_optimal_epoch_out_vector[[i]] <<- predicted_outputAndTime$optimal_epoch
                    }
                }

                performance_relevance_plots <<- self$update_performance_and_relevance(
                    Rdata, labels, lr, ensemble_number, model_iter_num = all_model_iter_num, num_epochs, threshold,
                    learn_results = learn_results,
                    predicted_output_list = all_predicted_outputs,
                    learn_time = NULL,
                    prediction_time_list = all_prediction_times, run_id = all_ensemble_name_model_name, all_predicted_outputAndTime = all_predicted_outputAndTime
                )
            }

            if (showMeanBoxPlots == TRUE) {
                print(performance_relevance_plots$performance_high_mean_plots)
                print(performance_relevance_plots$performance_low_mean_plots)
                print(performance_relevance_plots$relevance_high_mean_plots)
                print(performance_relevance_plots$relevance_low_mean_plots)
            }
        }
        ,

# Method for updating performance and relevance metrics
update_performance_and_relevance = function(Rdata, labels, lr, ensemble_number, model_iter_num, num_epochs, threshold, learn_results, predicted_output_list, learn_time, prediction_time_list, run_id, all_predicted_outputAndTime) {

            # Initialize lists to store performance and relevance metrics for each SONN
            performance_list <- list()
            relevance_list <- list()
            model_name_list <-  list()
#████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████



            # Calculate performance and relevance for each SONN in the ensemble
            if (never_ran_flag == TRUE){
            for (i in 1:length(self$ensemble)) {

                single_predicted_outputAndTime <- all_predicted_outputAndTime[[i]] #this is for store metadata
                single_predicted_output <- predicted_output_list[[i]]
                single_ensemble_name_model_name <- all_ensemble_name_model_name[[i]]
                if(learnOnlyTrainingRun == FALSE){


                    #single_predicted_output <- predicted_output_list[[i]]
                    single_prediction_time <- prediction_time_list[[i]]

                    performance_list[[i]] <- calculate_performance(self$ensemble[[i]], Rdata, labels, lr, i, num_epochs, threshold, single_predicted_output, single_prediction_time)

                    relevance_list[[i]] <- calculate_relevance(self$ensemble[[i]], Rdata, labels, i, single_predicted_output)

                    # Append data frames to lists
                    model_name_list[[i]] <- run_id

                    performance_metric <- performance_list[[i]]$metrics
                    relevance_metric <- relevance_list[[i]]$metrics


                }else if(learnOnlyTrainingRun == TRUE){

                    single_predicted_output_learn <- all_predicted_outputs_learn[[i]]
                    single_learn_time <- all_learn_times[[i]]

                    performance_list[[i]] <- calculate_performance_learn(self$ensemble[[i]], Rdata, labels, lr, i, num_epochs, threshold, single_predicted_output_learn, single_learn_time)

                    relevance_list[[i]] <- calculate_relevance_learn(self$ensemble[[i]], Rdata, labels, i, single_learn_time)

                    # Append data frames to lists
                    model_name_list[[i]] <- list(Model_Name = run_id)

                    performance_metric <- performance_list[[i]]$metrics
                    relevance_metric <- relevance_list[[i]]$metrics

                    self$store_metadata_precursor(run_id = single_ensemble_name_model_name, model_iter_num = i, num_epochs, threshold, single_predicted_output_learn, single_learn_time, actual_values = y_v)

                }

                self$store_metadata(run_id = single_ensemble_name_model_name, ensemble_number, model_iter_num = i, num_epochs, threshold, predicted_output = single_predicted_output, actual_values = y_v, performance_metric = performance_metric, relevance_metric = relevance_metric, predicted_outputAndTime = single_predicted_outputAndTime)

            }
                }else if(never_ran_flag == FALSE){
                   for (i in 1:length(self$ensemble)) {
                       single_predicted_outputAndTime <- all_predicted_outputAndTime[[i]] #this is for store metadata
                       single_predicted_output <- predicted_output_list[[i]]
                       single_prediction_time <- prediction_time_list[[i]]
                       single_ensemble_name_model_name <- all_ensemble_name_model_name[[i]]

                        if(learnOnlyTrainingRun == FALSE){

                            performance_list[[i]] <- calculate_performance(self$ensemble[[i]], Rdata, labels, lr, i, num_epochs, threshold, single_predicted_output, single_prediction_time)

                            relevance_list[[i]] <- calculate_relevance(self$ensemble[[i]], Rdata, labels, i, single_predicted_output)

                            # Append data frames to lists
                            model_name_list[[i]] <- run_id

                        }

                       performance_metric <- performance_list[[i]]$metrics
                       relevance_metric <- relevance_list[[i]]$metrics

                       print("debug b4")
                       self$store_metadata(run_id = single_ensemble_name_model_name, ensemble_number, model_iter_num = i, num_epochs, threshold, predicted_output = single_predicted_output, actual_values = y_v, performance_metric = performance_metric, relevance_metric = relevance_metric, predicted_outputAndTime = single_predicted_outputAndTime)

                   }

                  }

#████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████

            # Extract names and metrics for performance and relevance
            performance_metrics <<- lapply(seq_along(performance_list), function(i) performance_list[[i]]$metrics)
            performance_names <<- lapply(seq_along(performance_list), function(i) performance_list[[i]]$names)
            performance_model_names <<- lapply(seq_along(model_name_list), function(i) model_name_list[[i]]$Model_Name)
            relevance_metrics <<- lapply(seq_along(relevance_list), function(i) relevance_list[[i]]$metrics)
            relevance_names <<- lapply(seq_along(relevance_list), function(i) relevance_list[[i]]$names)
            relevance_model_names <<- lapply(seq_along(model_name_list), function(i) model_name_list[[i]]$Model_Name)


            # Convert the matrix to a data frame without modifying row names
            # Initialize empty vectors to store values and row names

            # Process performance matrix
            process_performance <- function(metrics_data, model_names) {


                # Combine the data into a single list of lists
                combined_data <- lapply(seq_along(metrics_data), function(i) {
                    data <- metrics_data[[i]]
                    # Flatten metrics with multiple values into named individual metrics
                    flattened_data <- map2(data, names(data), function(metric, name) {
                        if (length(metric) > 1) {
                            # If metric has multiple values, name each value
                            set_names(as.list(metric), paste0(name, "_", seq_along(metric)))
                        } else {
                            # If metric has a single value, keep it as is
                            set_names(list(metric), name)
                        }
                    }) %>%
                        flatten()
                    flattened_data$Model_Name <- model_names[[i]]
                    return(flattened_data)
                })

                # Convert to a data frame
                df <- bind_rows(combined_data)

                # Ensure all columns are of atomic types
                df[] <- lapply(df, function(x) if (is.list(x)) unlist(x) else x)

                # Reshape the data into long format
                df <- df %>%
                    pivot_longer(cols = -Model_Name, names_to = "Metric", values_to = "Value")

                # Switch column order
                df <- df[, c("Model_Name", "Metric", "Value")]

                # Convert "Value" column to numeric if possible
                df$Value <- as.numeric(as.character(df$Value))

                # Filter out NA values
                df <- df[complete.cases(df), ]

                # Calculate mean for each metric
                mean_metrics <- df %>%
                    group_by(Metric) %>%
                    summarise(mean_value = mean(Value, na.rm = TRUE))

                # Identify metrics with means greater than 10
                high_mean_metrics <- mean_metrics %>%
                    filter(mean_value > 10) %>%
                    pull(Metric)

                # Filter dataframe for metrics with means greater than 10
                high_mean_df <- df %>%
                    filter(Metric %in% high_mean_metrics)

                # Filter dataframe for metrics with means less than or equal to 10
                low_mean_df <- df %>%
                    filter(!Metric %in% high_mean_metrics)

                return(list(high_mean_df = high_mean_df, low_mean_df = low_mean_df))
            }

            performance_results <- process_performance(performance_metrics, model_name_list)
            relevance_results <- process_performance(relevance_metrics, model_name_list)

            performance_high_mean_df <- performance_results$high_mean_df
            performance_low_mean_df <- performance_results$low_mean_df

            relevance_high_mean_df <<- relevance_results$high_mean_df
            relevance_low_mean_df <- relevance_results$low_mean_df

            # Call the two new functions and get the plots
            print("Calling Performance update_performance_and_relevance_high")
            performance_high_mean_plots <- self$update_performance_and_relevance_high(performance_high_mean_df)

            print("Finished Performance update_performance_and_relevance_high")
            print("Calling Performance update_performance_and_relevance_low")
            performance_low_mean_plots <- self$update_performance_and_relevance_low(performance_low_mean_df)

            print("Finished Performance update_performance_and_relevance_low")

            print("Calling Relevance update_performance_and_relevance_high")
            relevance_high_mean_plots <- self$update_performance_and_relevance_high(relevance_high_mean_df)

            print("Finished Relevance update_performance_and_relevance_high")
            print("Calling Relevance update_performance_and_relevance_low")

            relevance_low_mean_plots <- self$update_performance_and_relevance_low(relevance_low_mean_df)
            if(hyperparameter_grid_setup){
            if(never_ran_flag == TRUE){
            if (learnOnlyTrainingRun == FALSE) {
                run_results_1_1 <<- results_list[[1]]
                run_results_1_2 <<- results_list[[2]]
                run_results_1_3 <<- results_list[[3]]
                run_results_1_4 <<- results_list[[4]]
                run_results_1_5 <<- results_list[[5]]
            }else if(learnOnlyTrainingRun == TRUE){
                results_list_learnOnly_1_1 <<- results_list_learnOnly[[1]]
                results_list_learnOnly_1_2 <<- results_list_learnOnly[[2]]
                results_list_learnOnly_1_3 <<- results_list_learnOnly[[3]]
                results_list_learnOnly_1_4 <<- results_list_learnOnly[[4]]
                results_list_learnOnly_1_5 <<- results_list_learnOnly[[5]]
            }}else if(never_ran_flag == FALSE){
                if (learnOnlyTrainingRun == FALSE) {
                run_results_2_1 <<- results_list[[1]]
                run_results_2_2 <<- results_list[[2]]
                run_results_2_3 <<- results_list[[3]]
                run_results_2_4 <<- results_list[[4]]
                run_results_2_5 <<- results_list[[5]]
                }
            }
}

            # Call find_and_print_best_performing_models with appropriate arguments
            find_and_print_best_performing_models(performance_names, relevance_names, performance_metrics, relevance_metrics, target_metric_name_best)

            # Call find_and_print_worst_performing_models with appropriate arguments
            find_and_print_worst_performing_models(performance_names, relevance_names, performance_metrics, relevance_metrics, target_metric_name_worst)

            # Return the lists of plots
            return(list(performance_high_mean_plots = performance_high_mean_plots, performance_low_mean_plots = performance_low_mean_plots, relevance_high_mean_plots = relevance_high_mean_plots, relevance_low_mean_plots = relevance_low_mean_plots))

},

# Function to identify outliers
identify_outliers = function(y) {
    o <- boxplot.stats(y)$out
    return(if(length(o) == 0) NA else o)
},

# Function to create bin labels
create_bin_labels = function(x) {
    breaks <- c(0, 0.05, 0.1, 0.5, 1, 2, 5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100)
    labels <- cut(x, breaks = breaks, include.lowest = TRUE, right = FALSE, labels = FALSE)
    return(sapply(labels, function(l) {
        switch(as.character(l),
               "1" = "0%-0.05%",
               "2" = "0.05%-0.1%",
               "3" = "0.1%-0.5%",
               "4" = "0.5%-1%",
               "5" = "1%-2%",
               "6" = "2%-5%",
               "7" = "5%-10%",
               "8" = "10%-20%",
               "9" = "20%-30%",
               "10" = "30%-40%",
               "11" = "40%-50%",
               "12" = "50%-60%",
               "13" = "60%-70%",
               "14" = "70%-80%",
               "15" = "80%-90%",
               "16" = "90%-100%",
               "100%+")  # Add a catch-all label for unexpected values
    }))
},

update_performance_and_relevance_high = function(high_mean_df) {
    # Initialize empty lists to store the plots
    high_mean_plots <- list()

    # Loop over each unique metric
    for (metric in unique(high_mean_df$Metric)) {
        # Subset the data for the current metric

        # Filter out rows where the Value is 0 for metrics containing "precision" or "mean_precision"
        filtered_high_mean_df <- high_mean_df[!(grepl("precision", high_mean_df$Metric, ignore.case = TRUE) & high_mean_df$Value == 0), ]
        # Subset the data for the current metric
        plot_data_high <<- filtered_high_mean_df[filtered_high_mean_df$Metric == metric, ]

        # Check if plot_data is not empty
        if (nrow(plot_data_high) > 0) {
            # Add a column to identify outliers
            plot_data <- plot_data_high %>%
                mutate(Outlier = ifelse(Value %in% self$identify_outliers(Value), Value, NA))

            # Add a column for row names
            plot_data$Model_Name_Outlier <- plot_data$Model_Name

            # Set the RowName to NA where there are no outliers
            plot_data$Model_Name_Outlier[is.na(plot_data$Outlier)] <- NA

            # Create bin labels for "precisions" or "mean_precisions"
            if (grepl("precision", metric, ignore.case = TRUE)) {
                plot_data$Title <- paste0("Boxplot for ", metric, " (", self$create_bin_labels(plot_data$Value), ")")
            } else {
                plot_data$Title <- paste("Boxplot for", metric)
            }

            # Create box plot
            high_mean_plot <- ggplot(plot_data, aes(x = Metric, y = Value)) +
                geom_boxplot() +
                labs(title = unique(plot_data$Title),
                     x = "Metric",
                     y = "Value") +
                theme_minimal()

            # Add text labels for the outliers
            high_mean_plot <- high_mean_plot +
                geom_text(aes(label = Model_Name_Outlier), na.rm = TRUE, hjust = -0.3)

            # Store the plot in the list
            high_mean_plots[[metric]] <- high_mean_plot
        } else {
            # Print a message if there is no data to plot
            print(paste("No data to plot for metric:", metric))
        }
    }
    return(high_mean_plots)
},

update_performance_and_relevance_low = function(low_mean_df) {
    low_mean_plots <- list()
    # Loop over each unique metric
    for (metric in unique(low_mean_df$Metric)) {
        # Subset the data for the current metric

        # Filter out rows where the Value is 0 for metrics containing "precision" or "mean_precision"
        filtered_low_mean_df <- low_mean_df[!(grepl("precision", low_mean_df$Metric, ignore.case = TRUE) & low_mean_df$Value == 0), ]

        plot_data_low <- filtered_low_mean_df[filtered_low_mean_df$Metric == metric, ]

        # Check if plot_data is not empty
        if (nrow(plot_data_low) > 0) {
            # Add a column to identify outliers
            plot_data <- plot_data_low %>%
                mutate(Outlier = ifelse(Value %in% self$identify_outliers(Value), Value, NA))

            # Add a column for row names
            plot_data$Model_Name_Outlier <- plot_data$Model_Name

            # Set the RowName to NA where there are no outliers
            plot_data$Model_Name_Outlier[is.na(plot_data$Outlier)] <- NA

            # Create bin labels for "precisions" or "mean_precisions"
            if (grepl("precision", metric, ignore.case = TRUE)) {
                plot_data$Title <- paste0("Boxplot for ", metric, " (", self$create_bin_labels(plot_data$Value), ")")
            } else {
                plot_data$Title <- paste("Boxplot for", metric) #, " Ensemble Number: ", ensemble_name)
            }

            # Create box plot
            low_mean_plot <- ggplot(plot_data, aes(x = Metric, y = Value)) +
                geom_boxplot() +
                labs(title = unique(plot_data$Title),
                     x = "Metric",
                     y = "Value") +
                theme_minimal()

            # Add text labels for the outliers
            low_mean_plot <- low_mean_plot +
                geom_text(aes(label = Model_Name_Outlier), na.rm = TRUE, hjust = -0.3)

            # Store the plot in the list
            low_mean_plots[[metric]] <- low_mean_plot
        } else {
            # Print a message if there is no data to plot
            print(paste("No data to plot for metric:", metric))
        }
    }
    return(low_mean_plots)
#},
#         # Method for predicting output values
#         predict = function(Rdata) {
#             # Use the ensemble of SONNs to predict output values
#             predictions <- lapply(self$ensemble, function(SONN) {
#                 SONN$predict(Rdata)
#             })
#             # Combine the predictions from each SONN
#             # (Implementation details omitted for brevity)
#             return(combined_predictions)
#         },
#         # Method for predicting output values using weighted averaging
#         predict_weighted_average = function(Rdata) {
#             predictions <- lapply(self$ensemble, function(SONN) {
#                 SONN$predict(Rdata)
#             })
#
#             # Calculate the performance-weighted average of the predictions
#             weighted_average_predictions <- rowMeans(sapply(seq_along(predictions), function(i) {
#                 predictions[[i]] * self$performance[i]
#             }))
#
#             return(weighted_average_predictions)
         },
#This is for NvrRan TRUE and LearnOnlyTraining TRUE
store_metadata_precursor = function(run_id, model_iter_num, num_epochs, threshold, single_predicted_output_learn, single_learn_time, actual_values){

# Calculate differences
differences <- single_predicted_output_learn - actual_values

# Calculate summary statistics
summary_stats <- summary(differences)
boxplot_stats <- boxplot.stats(differences)

result_learnOnly <- list(
    predicted_output = single_predicted_output_learn,
    learn_time = single_learn_time,
    differences = tail(differences),
    summary_stats = summary_stats,
    boxplot_stats_stats = boxplot_stats$stats,
    boxplot_stats_n = boxplot_stats$n,
    boxplot_stats_conf = boxplot_stats$conf,
    boxplot_stats_out = boxplot_stats$out,
    input_size = input_size,
    output_size = output_size,
    N = N,
    never_ran_flag = never_ran_flag,
    num_samples = num_samples,
    num_test_samples = num_test_samples,
    num_training_samples = num_training_samples,
    num_validation_samples = num_validation_samples,
    num_networks = num_networks,
    update_weights = update_weights,
    update_biases = update_biases,
    lr = lr,
    lambda = lambda,
    num_epochs = num_epochs,
    run_id = run_id,
    model_iter_num = model_iter_num,
    threshold = threshold,
    predicted_output_tail = tail(single_predicted_output_learn),
    actual_values_tail = tail(actual_values),
    X = X,
    y = y,
    weights_record = weights_record_learn,
    biases_record = biases_record_learn
)

# Store the result in the results_list_learnOnly
results_list_learnOnly[[model_iter_num]] <<- result_learnOnly

},

store_metadata = function(run_id, ensemble_number, model_iter_num, num_epochs, threshold, predicted_output, actual_values, performance_metric, relevance_metric, predicted_outputAndTime) {

    # Calculate differences
    differences <- predicted_output - actual_values

    # Calculate summary statistics
    summary_stats <- summary(differences)
    boxplot_stats <- boxplot.stats(differences)

    # Store results in a list
    result <- list(
         input_size = input_size,
         output_size = output_size,
         N = N,
         never_ran_flag = never_ran_flag,
         num_samples = num_samples,
         num_test_samples = num_test_samples,
         num_training_samples = num_training_samples,
         num_validation_samples = num_validation_samples,
         num_networks = num_networks,
         update_weights = update_weights,
         update_biases = update_biases,
         lr = lr,
         lambda = lambda,
         num_epochs = num_epochs,
         optimal_epoch = predicted_outputAndTime$optimal_epoch,
         run_id = run_id,
         ensemble_number = ensemble_number,
         model_iter_num = model_iter_num,
         threshold = threshold,
         predicted_output = predicted_output,
         predicted_output_tail = tail(predicted_output),
         actual_values_tail = tail(actual_values),
         differences = tail(differences),
         summary_stats = summary_stats,
         boxplot_stats = boxplot_stats,
         X = X,
         y = y,
         weights_record = predicted_outputAndTime$weights_record,
         biases_record = predicted_outputAndTime$biases_record,
         lossesatoptimalepoch = predicted_outputAndTime$lossesatoptimalepoch,
         performance_metric  = performance_metric,
         relevance_metric = relevance_metric
     )
#this is for the initial finding the best model out of all the hyperparameters.
    if (hyperparameter_grid_setup && !learnOnlyTrainingRun && (never_ran_flag || !never_ran_flag)) {

        # Append result to the results list
        results_list[[model_iter_num]] <<- result

        # Create dynamic variable name
        variable_name <- paste0(ensemble_number, "_model_", model_iter_num)

        # Assign the result to the dynamic variable
        assign(variable_name, result, envir = .GlobalEnv)
    }else{ #Temp iteration

        # Append result to the temporary ensemble (second list)
        ensembles$temp_ensemble[[model_iter_num]] <<- result


    }
}





    )
)


# Helper functions

calculate_performance <- function(SONN, Rdata, labels, lr, model_iter_num, num_epochs, threshold, predicted_output, prediction_time) {


    # Perform kmeans clustering and obtain cluster assignments
    result <- kmeans(X_v, centers = 3)
    cluster_assignments <- result$cluster  # Cluster assignments

    # Calculate performance metrics
    perf_metrics <- list(
        quantization_error = quantization_error(SONN, Rdata),
        topographic_error = topographic_error(SONN, Rdata, threshold),
        clustering_quality_db = clustering_quality_db(SONN, Rdata, cluster_assignments),
        MSE = MSE(SONN, Rdata, labels, predicted_output),
        #generalization_ability = generalization_ability(SONN, Rdata),
        speed = speed(SONN, prediction_time),
        memory_usage = memory_usage(SONN, Rdata)
        #robustness = robustness(SONN, Rdata, labels, lr, num_epochs, model_iter_num, predicted_output)
    )

    # Handle metrics that may not always be calculated
    for (metric_name in c("quantization_error", "topographic_error", "clustering_quality_db", "MSE", "generalization_ability", "speed", "memory_usage", "robustness")) {
        if (!metric_name %in% names(perf_metrics)) {
            perf_metrics[[metric_name]] <- NULL
        } else {
            metric_value <- perf_metrics[[metric_name]]

            # Check if the metric value is NULL or contains any NA values
            if (is.null(metric_value) || any(is.na(metric_value)) || any(isTRUE(metric_value))) {
                perf_metrics[[metric_name]] <- NULL
            }
        }
    }

    # Get names of the metrics
    perf_names <- names(perf_metrics)

    return(list(metrics = perf_metrics, names = perf_names))
}

calculate_relevance <- function(SONN, Rdata, labels, model_iter_num, predicted_output) {
    # Calculate relevance metrics
    rel_metrics <- list(
        #hit_rate = hit_rate(SONN, Rdata, predicted_output),
        precision = precision(SONN, Rdata, labels, predicted_output),
        #recall = recall(SONN, Rdata, predicted_output),
        MAE = MAE(SONN, Rdata, labels, predicted_output),
        #f1_score = f1_score(SONN, Rdata, labels),
        #ndcg = ndcg(SONN, Rdata, predicted_output_l2),
        mean_precision = mean_precision(SONN, Rdata, labels, predicted_output),
        diversity = diversity(SONN, Rdata, predicted_output),
        RMSE = RMSE(SONN, Rdata, labels, predicted_output),
        serendipity = serendipity(SONN, Rdata, predicted_output)
    )

    # Handle metrics that may not always be calculated
    for (metric_name in c("hit_rate", "recall", "f1_score", "ndcg", "precision", "MAE", "mean_precision", "diversity", "novelty", "serendipity")) {
        if (!metric_name %in% names(rel_metrics)) {
            rel_metrics[[metric_name]] <- NULL
        } else {
            metric_value <- rel_metrics[[metric_name]]

            # Check if the metric value is NULL or contains any NA values
            if (is.null(metric_value) || any(is.na(metric_value)) || any(isTRUE(metric_value))) {
                rel_metrics[[metric_name]] <- NULL
            }
        }
    }


    # Get names of the metrics
    rel_names <- names(rel_metrics)

    return(list(metrics = rel_metrics, names = rel_names))
}

calculate_performance_learn <- function(SONN, Rdata, labels, lr, model_iter_num, num_epochs, threshold, predicted_output, learn_time) {

        # Perform kmeans clustering and obtain cluster assignments
        result <- kmeans(X_v, centers = 3)
        cluster_assignments <- result$cluster  # Cluster assignments

        # Calculate performance metrics
        perf_metrics <- list(
            quantization_error = quantization_error(SONN, Rdata),
            topographic_error = topographic_error(SONN, Rdata, threshold),
            clustering_quality_db = clustering_quality_db(SONN, Rdata, cluster_assignments),
            MSE = MSE(SONN, Rdata, labels, predicted_output),
            #generalization_ability = generalization_ability(SONN, Rdata),
            speed_learn = speed_learn(SONN, learn_time),
            memory_usage = memory_usage(SONN, Rdata)
            #robustness = robustness(SONN, Rdata, labels, lr, num_epochs, model_iter_num, predicted_output)
        )

        # Handle metrics that may not always be calculated
        for (metric_name in c("quantization_error", "topographic_error", "clustering_quality_db", "MSE", "generalization_ability", "speed", "memory_usage", "robustness")) {
            if (!metric_name %in% names(perf_metrics)) {
                perf_metrics[[metric_name]] <- NULL
            } else {
                metric_value <- perf_metrics[[metric_name]]

                # Check if the metric value is NULL or contains any NA values
                if (is.null(metric_value) || any(is.na(metric_value)) || any(isTRUE(metric_value))) {
                    perf_metrics[[metric_name]] <- NULL
                }
            }
        }

        # Get names of the metrics
        perf_names <- names(perf_metrics)

        return(list(metrics = perf_metrics, names = perf_names))
    }

calculate_relevance_learn <- function(SONN, Rdata, labels, model_iter_num, predicted_output) {
        # Calculate relevance metrics
        rel_metrics <- list(
            #hit_rate = hit_rate(SONN, Rdata, predicted_output),
            precision = precision(SONN, Rdata, labels, predicted_output),
            #recall = recall(SONN, Rdata, predicted_output),
            MAE = MAE(SONN, Rdata, labels, predicted_output),
            #f1_score = f1_score(SONN, Rdata, labels),
            #ndcg = ndcg(SONN, Rdata, predicted_output_l2),
            mean_precision = mean_precision(SONN, Rdata, labels, predicted_output),
            diversity = diversity(SONN, Rdata, predicted_output),
            RMSE = RMSE(SONN, Rdata, labels, predicted_output),
            serendipity = serendipity(SONN, Rdata, predicted_output)
        )

        # Handle metrics that may not always be calculated
        for (metric_name in c("hit_rate", "recall", "f1_score", "ndcg", "precision", "MAE", "mean_precision", "diversity", "novelty", "serendipity")) {
            if (!metric_name %in% names(rel_metrics)) {
                rel_metrics[[metric_name]] <- NULL
            } else {
                metric_value <- rel_metrics[[metric_name]]

                # Check if the metric value is NULL or contains any NA values
                if (is.null(metric_value) || any(is.na(metric_value)) || any(isTRUE(metric_value))) {
                    rel_metrics[[metric_name]] <- NULL
                }
            }
        }

        # Get names of the metrics
        rel_names <- names(rel_metrics)

        return(list(metrics = rel_metrics, names = rel_names))
    }

find_and_print_best_performing_models <- function(performance_names, relevance_names, performance_metrics, relevance_metrics, target_metric_name_best) {
    # Initialize an empty list to hold all metric names
    all_metric_names <- union(unlist(performance_names), unlist(relevance_names))

    # Check if the target metric exists in the list of all metrics
    if (!(target_metric_name_best %in% all_metric_names)) {
        cat("Target metric", target_metric_name_best, "not found.\n")
        return(NULL)
    }

    # Determine if the target metric should be minimized or maximized
    minimize_metric <- target_metric_name_best %in% c("speed", "memory_usage", "quantization_error", "topographic_error", "clustering_quality_db", "MSE", "MAE", "RMSE", "serendipity", "diversity", "hit_rate")
    maximize_metric <- target_metric_name_best %in% c("precision", "recall", "f1_score", "ndcg", "mean_precision", "robustness", "generalization_ability")

    # Initialize the best performance value appropriately
    if (minimize_metric) {
        best_performance_value <- Inf
    } else if (maximize_metric) {
        best_performance_value <- -Inf
    } else {
        best_performance_value <- -Inf  # Default to maximizing if not listed
    }

    best_model_index <- NULL

    # Print all metrics for debugging
    # cat("Performance Metrics:\n")
    # print(performance_metrics)
    # cat("Relevance Metrics:\n")
    # print(relevance_metrics)

    # Find the best-performing model for the target metric
    for (i in seq_along(performance_metrics)) {
        metric_index <- match(target_metric_name_best, performance_names[[i]])
        cat("Checking performance model", i, "with metric index", metric_index, "\n")  # Debug print
        if (!is.na(metric_index)) {
            metric_value <- performance_metrics[[i]][[metric_index]]
            cat("Metric value for model", i, "is", metric_value, "\n")  # Debug print
            if (is.numeric(metric_value) && !is.na(metric_value)) {
                if ((minimize_metric && metric_value < best_performance_value) ||
                    (maximize_metric && metric_value > best_performance_value)) {
                    best_performance_value <- metric_value
                    best_model_index <- i
                    cat("New best model index", best_model_index, "with value", best_performance_value, "\n")  # Debug print
                }
            }
        }
    }

    for (i in seq_along(relevance_metrics)) {
        metric_index <- match(target_metric_name_best, relevance_names[[i]])
        cat("Checking relevance model", i, "with metric index", metric_index, "\n")  # Debug print
        if (!is.na(metric_index)) {
            metric_value <- relevance_metrics[[i]][[metric_index]]
            cat("Metric value for model", i, "is", metric_value, "\n")  # Debug print
            if (is.numeric(metric_value) && !is.na(metric_value)) {
                if ((minimize_metric && metric_value < best_performance_value) ||
                    (maximize_metric && metric_value > best_performance_value)) {
                    best_performance_value <- metric_value
                    best_model_index <- i + length(performance_metrics)  # Adjust index for relevance metrics
                    cat("New best model index", best_model_index, "with value", best_performance_value, "\n")  # Debug print
                }
            }
        }
    }

    # Print the result
    if (!is.null(best_model_index)) {
        cat("Best performing model for metric:", target_metric_name_best, "is SONN",
            best_model_index, "with value:", best_performance_value, "\n")
    } else {
        cat("No model found for metric:", target_metric_name_best, "\n")
    }

    return(best_model_index)
}

find_and_print_worst_performing_models <-  function(performance_names, relevance_names, performance_metrics, relevance_metrics, target_metric_name_worst) {
    # Initialize an empty list to hold all metric names
    all_metric_names <- union(unlist(performance_names), unlist(relevance_names))

    # Check if the target metric exists in the list of all metrics
    if (!(target_metric_name_worst %in% all_metric_names)) {
        cat("Target metric", target_metric_name_worst, "not found.\n")
        return(NULL)
    }

    # Determine if the target metric should be minimized or maximized
    minimize_metric <- target_metric_name_worst %in% c("speed", "memory_usage", "quantization_error", "topographic_error", "clustering_quality_db", "MSE", "MAE", "RMSE", "serendipity", "diversity", "hit_rate")
    maximize_metric <- target_metric_name_worst %in% c("precision", "recall", "f1_score", "ndcg", "mean_precision", "robustness", "generalization_ability")

    # Initialize the worst performance value appropriately
    if (minimize_metric) {
        worst_performance_value <- -Inf
    } else if (maximize_metric) {
        worst_performance_value <- Inf
    } else {
        worst_performance_value <- Inf  # Default to minimizing if not listed
    }

    worst_model_index <- NULL

    # Print all metrics for debugging
    # cat("Performance Metrics:\n")
    # print(performance_metrics)
    # cat("Relevance Metrics:\n")
    # print(relevance_metrics)

    # Find the worst-performing model for the target metric
    for (i in seq_along(performance_metrics)) {
        metric_index <- match(target_metric_name_worst, performance_names[[i]])
        #cat("Checking performance model", i, "with metric index", metric_index, "\n")  # Debug print
        if (!is.na(metric_index)) {
            metric_value <- performance_metrics[[i]][[metric_index]]
            ##cat("Metric value for model", i, "is", metric_value, "\n")  # Debug print
            if (is.numeric(metric_value) && !is.na(metric_value)) {
                if ((minimize_metric && metric_value > worst_performance_value) ||
                    (maximize_metric && metric_value < worst_performance_value)) {
                    worst_performance_value <- metric_value
                    worst_model_index <- i
                    ##cat("New worst model index", worst_model_index, "with value", worst_performance_value, "\n")  # Debug print
                }
            }
        }
    }

    for (i in seq_along(relevance_metrics)) {
        metric_index <- match(target_metric_name_worst, relevance_names[[i]])
        ##cat("Checking relevance model", i, "with metric index", metric_index, "\n")  # Debug print
        if (!is.na(metric_index)) {
            metric_value <- relevance_metrics[[i]][[metric_index]]
            cat("Metric value for model", i, "is", metric_value, "\n")  # Debug print
            if (is.numeric(metric_value) && !is.na(metric_value)) {
                if ((minimize_metric && metric_value > worst_performance_value) ||
                    (maximize_metric && metric_value < worst_performance_value)) {
                    worst_performance_value <- metric_value
                    worst_model_index <- i + length(performance_metrics)  # Adjust index for relevance metrics
                    ##cat("New worst model index", worst_model_index, "with value", worst_performance_value, "\n")  # Debug print
                }
            }
        }
    }

    # Print the result
    if (!is.null(worst_model_index)) {
        cat("Worst performing model for metric:", target_metric_name_worst, "is SONN",
            worst_model_index, "with value:", worst_performance_value, "\n")
    } else {
        cat("No model found for metric:", target_metric_name_worst, "\n")
    }

    return(worst_model_index)
}

add_network_to_ensemble <- function(ensembles, metric_name, removed_network, ensemble_number) {
    # Extract performance and relevance metrics
    performance_metrics <- lapply(ensembles$temp_ensemble, function(x) x$performance_metric)
    relevance_metrics <- lapply(ensembles$temp_ensemble, function(x) x$relevance_metric)

    # Debug: Print the length of temp_ensemble
    print(paste("Length of temp_ensemble:", length(ensembles$temp_ensemble)))

    # Extract metric names
    performance_names <- lapply(performance_metrics, names)
    relevance_names <- lapply(relevance_metrics, names)

    # Find the best performing model
    best_model_index <- find_and_print_best_performing_models(performance_names, relevance_names, performance_metrics, relevance_metrics, metric_name)

    # If a best-performing model is found
    if (!is.null(best_model_index)) {
        # Debug: Print the index of the best model
        print(paste("Best model index:", best_model_index))

        # Retrieve the best model and its associated metrics
        best_model <- ensembles$temp_ensemble[[best_model_index]]

        # Debug: Print the performance metric of the best model
        print(paste("Performance metric of the best model:", best_model$performance_metric))

        # Debug: Print the relevance metric of the best model
        print(paste("Relevance metric of the best model:", best_model$relevance_metric))

        # ... rest of your code ...

        # Debug: Print a success message when the best model is added to the main ensemble
        print("Best model successfully added to the main ensemble.")
    } else {
        # If no best model is found, print a message
        cat("No best model found in the temp ensemble based on metric:", metric_name, "\n")
    }

    # Ensure that temp_ensemble is ready for the next iteration (reuse or refresh as needed)
    ensembles$temp_ensemble <- ensembles$temp_ensemble

    # Return the copy of the original main ensemble for backup or logging purposes
    return(ensembles$main_ensemble)
}
prune_network_from_ensemble <- function(ensembles, metric_name) {
    # Extract performance and relevance metrics
    performance_metrics <- lapply(ensembles$main_ensemble, function(x) x$performance_metric)
    relevance_metrics <- lapply(ensembles$main_ensemble, function(x) x$relevance_metric)

    # Extract metric names
    performance_names <- lapply(performance_metrics, names)
    relevance_names <- lapply(relevance_metrics, names)

    # Find the worst performing model
    worst_model_index <- find_and_print_worst_performing_models(performance_names, relevance_names, performance_metrics, relevance_metrics, metric_name)

    # If a worst-performing model is found
    if (!is.null(worst_model_index)) {
        # Remove the worst-performing model from the main ensemble
        removed_network <- ensembles$main_ensemble[[worst_model_index]]
        ensembles$main_ensemble <- ensembles$main_ensemble[-worst_model_index]

        # Print information about the removed network
        cat("Removed network", worst_model_index, "from the main ensemble based on worst", metric_name, "metric\n")

        return(list(removed_network = removed_network, updated_ensemble = ensembles))
    } else {
        cat("No worst-performing model found for metric:", metric_name, "\n")
        return(NULL)
    }
}





#$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$
#      _     _      _     _      _     _      _     _      _     _      _     _      _     _ $$$$$$$$$$$$$$$$$$$$$$$$$
#    (c).-.(c)    (c).-.(c)    (c).-.(c)    (c).-.(c)    (c).-.(c)    (c).-.(c)    (c).-.(c) $$$$$$$$$$$$$$$$$$$$$$$$$
#    / ._. \      / ._. \      / ._. \      / ._. \      / ._. \      / ._. \      / ._. \   $$$$$$$$$$$$$$$$$$$$$$$$$
# __\( Y )/__  __\( Y )/__  __\( Y )/__  __\( Y )/__  __\( Y )/__  __\( Y )/__  __\( Y )/__  $$$$$$$$$$$$$$$$$$$$$$$$$
#(_.-/'-'\-._)(_.-/'-'\-._)(_.-/'-'\-._)(_.-/'-'\-._)(_.-/'-'\-._)(_.-/'-'\-._)(_.-/'-'\-._) $$$$$$$$$$$$$$$$$$$$$$$$$
#   || M ||      || E ||      || T ||      || R ||      || I ||      || C ||      || S ||    $$$$$$$$$$$$$$$$$$$$$$$$$
# _.' `-' '._  _.' `-' '._  _.' `-' '._  _.' `-' '._  _.' `-' '._  _.' `-' '._  _.' `-' '._  $$$$$$$$$$$$$$$$$$$$$$$$$
#(.-./`-'\.-.)(.-./`-'\.-.)(.-./`-'\.-.)(.-./`-`\.-.)(.-./`-'\.-.)(.-./`-'\.-.)(.-./`-`\.-.) $$$$$$$$$$$$$$$$$$$$$$$$$
#`-'     `-'  `-'     `-'  `-'     `-'  `-'     `-'  `-'     `-'  `-'     `-'  `-'     `-'   $$$$$$$$$$$$$$$$$$$$$$$$$
#$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$

quantization_error <- function(SONN, Rdata) {

    # Ensure both SONN$weights and Rdata are numeric matrices
    if (!is.matrix(Rdata)) {
        stop("Rdata must be a matrix.")
    } else if (!is.matrix(SONN$weights)) {
        stop("SONN$weights must be a matrix.")
    }

    if (!is.numeric(SONN$weights) || !is.numeric(Rdata)) {
        stop("Both SONN$weights and Rdata must be numeric matrices. If train data is not numeric, MUST ADD PREPROCESSING: ONE-HOT ENCODING, LABEL ENCODING, NORMALIZING, OR SCALING ALL FEATURES CONTRIBUTE TO DISTANCE CALCULATION EQUALLY")
    }

    # Calculate the distance between each Rdata point and its closest neuron
    distances <- apply(Rdata, 1, function(x) {
        # Calculate Euclidean distance between the input point and each neuron's weight vector
        neuron_distances <- apply(SONN$weights, 1, function(w) {
            dist <- sqrt(sum((x - w)^2))  # Euclidean distance calculation
            dist  # Return the distance
        })

        # Return the minimum distance for the current Rdata point
        min_dist <- min(neuron_distances)
        return(min_dist)  # Return the minimum distance for the current Rdata point
    })

    # Debugging step: Print the distances vector
    # print("Distances vector:")
    # print(distances)

    # Handle empty or all NA distances
    if (length(distances) == 0 || all(is.na(distances))) {
        warning("Distances vector is empty or contains only NA values")
        return(NA)
    }

    # Calculate the mean of distances, ignoring NA values
    mean_distance <- mean(distances, na.rm = TRUE)

    # Print the mean_distance to verify its value
    # print("Mean of distances:")

    print("quantization error")
    # Return the average distance, which measures how well the network represents the input data
    return(mean_distance)
    print("quantization error complete")
}

topographic_error <- function(SONN, Rdata, threshold) {
    # Check if SONN$weights and Rdata are matrices
    if (!is.matrix(SONN$weights) || !is.matrix(Rdata)) {
        stop("SONN$weights and Rdata must be matrices.")
    }

    # Ensure SONN weights are numeric matrices
    if (!is.numeric(SONN$weights) || !is.numeric(Rdata)) {
        stop("Both SONN$weights and Rdata must be numeric matrices.")
    }

    # Calculate the topographic error
    errors <- apply(Rdata, 1, function(x) {
        # Calculate distances from the data point to all neurons
        distances <- apply(SONN$weights, 1, function(w) {
            sqrt(sum((x - w)^2))
        })

        if (nrow(SONN$map) > 1) {
            # Check if SONN$map is a matrix
            if (!is.matrix(SONN$map)) {
                stop("SONN$map must be a matrix.")
            }

            # Find the indices of the first and second closest neurons
            closest_neurons <- order(distances)[1:2]

            # Check if the closest neurons are adjacent in the map
            error <- !is.adjacent(SONN$map, closest_neurons[1], closest_neurons[2])
            print(paste("Adjacency check for neurons", closest_neurons[1], "and", closest_neurons[2], ":", error))
        } else {
            # Check if the distance is greater than the threshold
            error <- min(distances) > threshold
            #print(paste("Distance check:", min(distances), ">", threshold, ":", error)) ####################do a count later
        }

        return(error)
    })

    # # Debugging step: Print the errors vector
    # print("Errors vector:")
    # print(errors)

    # Handle empty or all NA errors
    if (length(errors) == 0 || all(is.na(errors))) {
        warning("Errors vector is empty or contains only NA values")
        return(NA)
    }

    # Calculate the mean of errors, ignoring NA values
    mean_error <- mean(errors, na.rm = TRUE)

    # Print the mean_error to verify its value
    # print("Mean of errors:")

    print("topographic error")
    # Return the topographic error as a proportion
    return(mean_error)
    print("topographic error complete")
}

is.adjacent <- function(map, neuron1, neuron2) {
    # Find the positions of the neurons in the map
    pos1 <- which(map == neuron1, arr.ind = TRUE)
    pos2 <- which(map == neuron2, arr.ind = TRUE)

    # Debugging output for neuron positions
    print(paste("Neuron positions:", neuron1, "at", pos1, "and", neuron2, "at", pos2))

    if (length(pos1) == 0 || length(pos2) == 0) {
        stop(paste("Neurons", neuron1, "or", neuron2, "not found in the map"))
    }

    # Calculate the grid distance between the two neurons
    grid_dist <- sum(abs(pos1 - pos2))

    # Neurons are adjacent if the grid distance is 1
    return(grid_dist == 1)
}

# Clustering quality (Davies-Bouldin index)
clustering_quality_db <- function(SONN, Rdata, cluster_assignments) {
    # Check if cluster_assignments is available
    if (is.null(cluster_assignments)) {
        stop("Cluster assignments not available. Perform kmeans clustering first.")
    }

    # Convert the SONN weights to a matrix (if needed)
    mat_data <- as.matrix(SONN$weights)

    # Calculate the centroids
    centroids <- aggregate(Rdata, by=list(cluster_assignments), FUN=mean)
    centroids <- centroids[,-1]  # Remove the grouping column

    # Initialize a matrix to store squared Euclidean distances between centroids
    n_clusters <- nrow(centroids)
    dist_mat <- matrix(0, nrow = n_clusters, ncol = n_clusters)

    # Calculate squared Euclidean distances between centroids
    for (i in 1:n_clusters) {
        for (j in 1:n_clusters) {
            if (i != j) {
                dist_mat[i, j] <- sum((centroids[i,] - centroids[j,])^2)
            }
        }
    }

    # Initialize variable to store Davies-Bouldin index
    db_index <- 0

    # Loop through each cluster
    for (i in 1:n_clusters) {
        # Initialize variable to store maximum inter-cluster separation
        max_inter_cluster_sep <- -Inf

        # Loop through other clusters
        for (j in 1:n_clusters) {
            if (i != j) {
                # Calculate intra-cluster dispersion
                s_i <- mean(sapply(which(cluster_assignments == i), function(x) sum((Rdata[x,] - centroids[i,])^2)))
                s_j <- mean(sapply(which(cluster_assignments == j), function(x) sum((Rdata[x,] - centroids[j,])^2)))

                # Calculate inter-cluster separation
                inter_cluster_sep <- (s_i + s_j) / sqrt(dist_mat[i, j])

                # Update maximum inter-cluster separation if needed
                if (inter_cluster_sep > max_inter_cluster_sep) {
                    max_inter_cluster_sep <- inter_cluster_sep
                }
            }
        }

        # Update Davies-Bouldin index
        db_index <- db_index + max_inter_cluster_sep
    }

    # Calculate final Davies-Bouldin index
    db_index <- db_index / n_clusters

    print("clustering_quality_db")
    print(db_index)
    return(db_index)
    print("clustering_quality_db complete")
}

# Classification accuracy placeholder
MSE <- function(SONN, Rdata, labels, predicted_output) {

    # Calculate the classification accuracy on the  Rdata
    accuracy <- mean((labels - predicted_output)^2)

    print("MSE")
    print(accuracy)
    # Return the accuracy
    return(accuracy)
    print("MSE complete")
}

# Generalization ability
generalization_ability <- function(SONN, Rdata) {
    # Split the Rdata into training and testing sets
    set.seed(123)
    train_idx <- sample(1:nrow(Rdata), 0.8 * nrow(Rdata))
    train_Rdata <- Rdata[train_idx, ]
    test_Rdata <- Rdata[-train_idx, ]

    print("generalization_ability")

    print("generalization_ability complete")
}

# Speed
speed_learn <- function(SONN, learn_time) {

    print("speed")
    return(learn_time)
    print("speed complete")
}

# Speed
speed <- function(SONN, prediction_time) {


    print("speed")
    return(prediction_time)
    print("speed complete")
}

# Memory usage
memory_usage <- function(SONN, Rdata) {
    # Calculate the memory usage of the SONN object
    object_size <- object.size(SONN)

    # Calculate the memory usage of the Rdata
    Rdata_size <- object.size(Rdata)

    # Return the total memory usage without the word "bytes"
    return(as.numeric(gsub("bytes", "", object_size + Rdata_size)))
}

# Robustness
robustness <- function(SONN, Rdata, labels, lr, num_epochs, model_iter_num, predicted_output) {

# my_robustness_vector <<- seq(40, 0.1, by = -0.2)
# losses <- rep(0, length(my_robustness_vector))
#
# # Add noise to the Rdata
# noisy_Rdata <<- as.matrix(Rdata + rnorm(n = nrow(Rdata) * ncol(Rdata), mean = 0, sd = 0.2)) #my_robustness_vector[200]))
#
# # Add outliers to the Rdata
# outliers <<- as.matrix(rnorm(n = 1.5 * ncol(noisy_Rdata), mean = 5, sd = 1), ncol = ncol(noisy_Rdata))
#
# noisy_Rdata[sample(1:nrow(noisy_Rdata), nrow(outliers)), ] <- outliers

# if(learnOnlyTrainingRun == FALSE){

# predicted_outputAndTime_r <<- suppressMessages(invisible(SONN$train_with_l2_regularization(noisy_Rdata, labels, lr, num_epochs = 105, model_iter_num, update_weights, update_biases)))
# accuracy <<- mean((labels - predicted_outputAndTime_r$predicted_output_l2$predicted_output)^2)
#
# }else if (learnOnlyTrainingRun == TRUE){
#
# learn_r <- SONN$learn(noisy_Rdata, labels, lr)
#
# # for(i in 1:length(my_robustness_vector)){
# #
# #
# #
# # Predict the class of the noisy Rdata
# noisy_Rdata_predictions <- SONN$predict(noisy_Rdata)
#
# # Calculate the error for the entire dataset
# error_1000x1_r <- labels - noisy_Rdata_predictions$predicted_output
# losses <- mean(error_1000x1_r^2)
# # Record the loss (mean squared error) for the current epoch
# # losses[i] <- mean(error_1000x1_r^2)
# # }
# # Find the index where the validation loss starts to increase
# optimal_epoch_robust <- which(diff(losses) > 0)[1]
#
# # Plot the loss over epochs
# plot(losses, type = 'l', main = paste('Loss Over 0.2 SD increase in Noisy Data for SONN', model_iter_num), xlab = 'Robustness', ylab = 'Loss per 0.2 SD Increase', col = 'skyblue', lwd = 2.0)
#
# # Add a point or line indicating the optimal epoch
# points(optimal_epoch_robust, losses[optimal_epoch_robust], col = 'blue', pch = 16)
#
# # Add text for the equation
# eq <- paste("Optimal SD:", optimal_epoch_robust, "\nLoss:", round(losses[optimal_epoch_robust], 2))
# text(optimal_epoch_robust - 0.5, losses[optimal_epoch_robust] + 0.5, eq, pos = 4, col = "blue", adj = 0)
#
#
# # Calculate the classification accuracy on the noisy Rdata
# accuracy <- mean((labels - noisy_Rdata_predictions$predicted_output)^2)
#
# }
#
#
    # print("robustness")

#     # Return the accuracy on the noisy Rdata
    # return(accuracy)
    print("robustness complete")

}

# Hit Rate
hit_rate <- function(SONN, Rdata, predicted_output) {
    # Predict the output for each Rdata point
    # print("hit rate before predict")
    # predictions <- SONN$predict(Rdata)
    # print("hit rate after predict")
    Rdata <- data.frame(Rdata)
    # Identify the relevant Rdata points
    relevant_Rdata <<- Rdata[Rdata$class == "relevant", ]

    # Calculate the hit rate
    hit_rate <- sum(predicted_output %in% relevant_Rdata$id) / nrow(relevant_Rdata)

    # Return the hit rate
    return(hit_rate)
    print("hit_rate")
    print(hit_rate)
    print("hit_rate complete")
}

# Precision
precision <- function(SONN, Rdata, labels, predicted_output) {
    # # Predict the output for each Rdata point
    # predictions <<- SONN$predict(Rdata)

    # Calculate percentage difference between actual and predicted values
    percentage_difference <<- abs(predicted_output - labels) / abs(labels)

    # Define precision percentage bins
    bins <- c(0, 0.05, 0.1, 0.5, 1, 2, 5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100)

    bins_percentage <- bins / 100

    # Initialize counters for each bin
    bin_counts <- rep(0, length(bins) - 1)

    # Iterate through each prediction and assign it to the corresponding bin
    for (i in 1:length(percentage_difference)) {
        for (j in 1:(length(bins) - 1)) {
            if (percentage_difference[i] >= bins_percentage[j] && percentage_difference[i] < bins_percentage[j + 1]) {
                bin_counts[j] <- bin_counts[j] + 1
                break
            }
        }
    }
    bin_counts_review <<- bin_counts
    # Calculate precision for each bin
    precisions <<- bin_counts / sum(bin_counts)

    print("precisions")
    print(precisions)
    # Return the precisions for each bin
    return(precisions)
    print("precisions complete")
}

# Recall
recall <- function(SONN, Rdata, predicted_output) {
    # Predict the output for each Rdata point
    # print("recall before predict")
    # predictions <- SONN$predict(Rdata)
    # print("recall after predict")
    Rdata <- data.frame(Rdata)
    # Identify the relevant Rdata points
    relevant_Rdata <- Rdata[Rdata$class == "relevant", ]

    # Calculate the recall
    recall <<- sum(predicted_output %in% relevant_Rdata$id) / nrow(relevant_Rdata)

    print("recall")
    print(recall)
    # Return the recall
    return(recall)

    print("recall complete")
}

MAE <- function(SONN, Rdata, labels, predicted_output) {

    # Calculate the classification accuracy on the noisy Rdata
    accuracy <- mean(abs(labels - predicted_output))

    print("MAE")
    print(accuracy)
    # Return the accuracy
    return(accuracy)
    print("MAE complete")
}

# F1 Score
f1_score <- function(SONN, Rdata, labels) {
    # Calculate the precision and recall
    precision <- precision(SONN, Rdata, labels)
    recall <- recall(SONN, Rdata)

    # Calculate the F1-score
    f1_score <- 2 * (precision * recall) / (precision + recall)

    print("f1_score")
    print(f1_score)
    # Return the F1-score
    return(f1_score)

    print("f1_score complete")
}

# NDCG (Normalized Discounted Cumulative Gain)
ndcg <- function(SONN, Rdata, predicted_output) {
    # # Predict the output for each Rdata point
    # predictions <- SONN$predict(Rdata)

    # Identify the relevant Rdata points
    relevant_Rdata <- Rdata[Rdata$class == "relevant", ]

    # Calculate the discounted cumulative gain (DCG)
    dcg <- sum(2^rel - 1)

    # Calculate the ideal discounted cumulative gain (IDCG)
    idcg <- sum(2^(sort(rel, decreasing = TRUE)) - 1)

    # Calculate the NDCG
    ndcg <- dcg / idcg

    print("ndcg")
    print(ndcg)
    # Return the NDCG
    return(ndcg)

    print("ndcg complete")
}

# MAP (Mean Average Precision)
mean_precision <- function(SONN, Rdata, labels, predicted_output) {

    # Calculate percentage difference between actual and predicted values
    percentage_difference <<- abs(labels - predicted_output) / abs(labels)

    # Define precision percentage bins
    bins <- c(0, 0.05, 0.1, 0.5, 1, 2, 5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100)

    bins_percentage <<- bins / 100

    # Initialize a list to store precision values for each bin
    bin_counts <<- vector("list", length(bins) - 1)

    # Iterate through each prediction and assign it to the corresponding bin
    for (i in 1:length(percentage_difference)) {
        for (j in 1:(length(bins) - 1)) {
            if (percentage_difference[i] >= bins_percentage[j] && percentage_difference[i] < bins_percentage[j + 1]) {
                # Append the precision value to the corresponding bin
                bin_counts[[j]] <- c(bin_counts[[j]], percentage_difference[i])
                break
            }
        }
    }
    bin_counts_review2 <<- bin_counts

    bin_counts[sapply(bin_counts, is.null)] <- NA
    # Calculate mean precision for each bin
    mean_precisions <- sapply(bin_counts, mean, na.rm = TRUE)
    mean_precisions[is.na(mean_precisions)] <- 0
    print("mean_precisions")
    print(mean_precisions)
    # Return the mean precisions for each bin
    return(mean_precisions)
    print("mean_precisions complete")
}

# Diversity
diversity <- function(SONN, Rdata, predicted_output) {
    # Ensure there are no zero values in predicted_output to avoid log2(0)
    predicted_output[predicted_output == 0] <- .Machine$double.eps

    # Calculate the entropy of the predictions
    entropy <- -sum(predicted_output * log2(predicted_output))

    print("diversity")
    print(entropy)

    # Return the entropy
    return(entropy)
}

# Novelty placeholder
RMSE <- function(SONN, Rdata, labels, predicted_output) {
    # Calculate the squared error between each prediction and its corresponding label
    squared_errors <- mapply(function(x, y) {
        (x - y)^2  # Squared error calculation
    }, predicted_output, labels)

    # Calculate the mean squared error
    mean_squared_error <- mean(squared_errors, na.rm = TRUE)

    # Calculate the RMSE
    rmse <- sqrt(mean_squared_error)

    # Print the RMSE
    print("RMSE")
    return(rmse)
    print("RMSE complete")
}

# Serendipity
serendipity <- function(SONN, Rdata, predicted_output) {
    # # Predict the output for each Rdata point
    # predictions <- SONN$predict(Rdata)

    # Calculate the average number of times each prediction is made
    prediction_counts <- table(predicted_output)

    # Calculate the inverse of the prediction counts
    inverse_prediction_counts <- 1 / prediction_counts

    print("serendipity")
    print(mean(inverse_prediction_counts, na.rm = TRUE))
    # Return the average inverse prediction count
    return(mean(inverse_prediction_counts, na.rm = TRUE))

    print("serendipity complete")
}


