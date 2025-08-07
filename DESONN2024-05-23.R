
function(showlibraries){
# install.packages("R6")
# install.packages("tensorflow")
# install.packages("cluster")
# install.packages("fpc", type = "source")
# install.packages("rlist")
# library(tensorflow)
# library(R6)
# library(cluster)
# library(fpc)
# library(tibble)
# library(dplyr)
# library(tidyverse)
# library(ggplot2)
# library(plotly)
# library(gridExtra)
# library(olr)
# library(rlist)
# library(writexl)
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
        ensemble_number = NULL,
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
            performance_augmentation <<- list()
            relevance_augmentation <<- list()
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

            error_1000x1 <- Rdata - outputs

            error_1000x10 <<- do.call(cbind, replicate(10, error_1000x1, simplify = FALSE))

            # Update weights and biases based on the self-organization algorithm
            self$weights <- self$weights - (lr * apply(t(error_1000x10) %*% Rdata, 2, mean)) # Update weights
            self$biases <- self$biases - (lr * colSums(Rdata - outputs))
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
            end_time <- Sys.time()

            # Calculate the prediction time
            learn_time <- as.numeric(difftime(end_time, start_time, units = "secs"))

            return(list(predicted_output_learn = predicted_output,  learn_time = learn_time))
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
        train_with_l2_regularization = function(Rdata, labels, lr, num_epochs, ensemble_number, update_weights, update_biases) {
            start_time <- Sys.time()
            # Convert labels to a column matrix if it is a vector
            if (is.vector(labels)) {

                labels <- matrix(labels, ncol = 1)
            }

            if(never_ran_flag == TRUE) {

                losses <<- numeric(num_epochs)

                epoch_in_list <- num_epochs

                }else{

                epoch_in_list <<-  num_epochs[[ensemble_number]] #if error here, you need to run all over again.

                losses <<- vector("list", length = epoch_in_list)

                }

            # Initialize variables to store the previous weights and biases
            prev_weights <- NULL
            prev_biases <- NULL

            for (epoch in 1:epoch_in_list) {
                #print(paste("Epoch:", epoch))
                num_epochs_check <<- num_epochs
                # Calculate the predicted output for the entire Rdata
                predicted_output <- self$predict(Rdata)
                #findout <<- head(predicted_output$predicted_output)
                # Calculate the error for the entire dataset
                error_1000x1 <<- labels - predicted_output$predicted_output

                # Calculate the L2 regularization term
                l2_loss <- self$lambda * sum(self$weights^2)

                # Record the loss (mean squared error) for the current epoch
                losses[[epoch]] <<- mean(error_1000x1^2) + l2_loss

                error_1000x10 <<- do.call(cbind, replicate(10, error_1000x1, simplify = FALSE))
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
                weights_record <- as.matrix(self$weights)

                if (update_biases) {
                    checkbias <<- as.matrix(self$biases)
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

                biases_record <- as.matrix(self$biases)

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
            optimal_epoch <<- which(diff(losses) > 0)[1]
            # Print the last element in list because we ran before and it is the optimal so it won't show on the graph (unless you explicitly define it like this)
                # if(is.na(optimal_epoch)){
                #     optimal_epoch <- losses[[length(losses)]]
                # }
            }
            # Plot the loss over epochs
            plot(losses, type = 'l', main = paste('Loss Over Epochs for SONN', ensemble_number), xlab = 'Epoch', ylab = 'Loss', col = 'turquoise', lwd = 2.0)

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
        #     self$performance <- calculate_performance(self, Rdata)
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
        # Constructor
        initialize = function(num_networks, input_size, output_size, N, lambda) {
            # Initialize an ensemble of SONN networks
            self$ensemble <- lapply(1:num_networks, function(i) {
                if (never_ran_flag == FALSE) {
                    # Get the variable name dynamically
                    result_variable_name <- paste0("run_results_1_", i)
                    cat("Trying to get variable:", result_variable_name, "\n")
                    run_result <<- vector("list", length(1:num_networks))
                    weights_record_call <- vector("list", length(1:num_networks))
                    biases_record_call <- vector("list", length(1:num_networks))
                    # Ensure the variable exists before accessing it
                    if (exists(result_variable_name, envir = .GlobalEnv)) {
                        # Access the variable using get()
                        run_result[[i]] <<- get(result_variable_name, envir = .GlobalEnv)

                        # Debugging structure of run_result
                        cat("Structure of", result_variable_name, ":", "\n")
                        print(str(run_result[[i]]))

                        if (!is.null(run_result[[i]]$weights_record) && !is.null(run_result[[i]]$biases_record)) {
                            weights_record_call[[i]] <- run_result[[i]]$weights_record
                            biases_record_call[[i]] <- run_result[[i]]$biases_record
                        } else {
                            stop(paste("Weights or biases not found in", result_variable_name))
                        }
                    } else {
                        stop(paste("Variable", result_variable_name, "does not exist."))
                    }
                }



                # Instantiate SONN without passing weights_record and biases_record;
                 new_network <- SONN$new(input_size = input_size, output_size = output_size, N = N, lambda = lambda)

                if (never_ran_flag == FALSE) {

                    # Load weights and biases for the current iteration
                    new_network$load_weights(new_weights = weights_record_call[[i]])
                    new_network$load_biases(new_biases = biases_record_call[[i]][1,])

                }



                return(new_network)

            })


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
        # Method for training the DESONN
        train = function(Rdata, labels, lr, num_epochs) {

            # Normalize the input data
            normalized_Rdata <- self$normalize_data(Rdata)
            # Normalize the output data
            normalized_labels <- self$normalize_data(labels)

            results_list <- list()

            perform_prediction <- function(run_id, predicted_output = predicted_outputAndTime$predicted_output_l2$predicted_output, actual_values) {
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
                    lossesatoptimalepoch = predicted_outputAndTime$lossesatoptimalepoch

                )

                # Append result to the results list
                results_list <<- c(results_list, list(result))
            }
#---------------------------------------------------------------------------------------------------------------------------------------------#
            if(never_ran_flag == TRUE) {

                predicted_outputAndTime_results_list <<- vector("list", length(self$ensemble))
                all_predicted_outputs_learn <- vector("list", length(self$ensemble))
                all_predicted_outputs <- vector("list", length(self$ensemble))
                all_prediction_times <- vector("list", length(self$ensemble))
                for (i in 1:length(self$ensemble)) {

                    learn_results <- self$ensemble[[i]]$learn(Rdata, labels, lr)
                    all_predicted_outputs_learn[[i]] <- learn_results$predicted_output_learn
                    tryCatch({
                        if (learnOnlyTrainingRun == FALSE) {

                            predicted_outputAndTime <- suppressMessages(invisible(
                                self$ensemble[[i]]$train_with_l2_regularization(
                                    Rdata, labels, lr, num_epochs, i, update_weights, update_biases
                                )))

                            # Store the predictions and prediction times for this iteration
                            all_predicted_outputs[[i]] <- predicted_outputAndTime$predicted_output_l2$predicted_output
                            all_prediction_times[[i]] <- predicted_outputAndTime$predicted_output_l2$prediction_time

                        } else if(learnOnlyTrainingRun == TRUE){

                            # Calculate differences
                            differences <- all_predicted_outputs_learn - labels #would prefer to put actual_values variable here, but that is more of a by-ref variable

                            # Calculate summary statistics
                            summary_stats <- summary(differences)

                            boxplot_stats <- boxplot.stats(differences)

                            predicted_outputAndTime <- list(
                                predicted_output = all_predicted_outputs_learn,
                                prediction_time = NULL,
                                training_time = NULL,
                                optimal_epoch = NULL,
                                weights_record = NULL,
                                biases_record = NULL,
                                lossesasatoptimaelpoch = NULL,
                                differences = tail(differences),
                                summary_stats = summary_stats,
                                boxplot_stats_stats = boxplot_stats$stats,
                                boxplot_stats_n = boxplot_stats$n,
                                boxplot_stats_conf = boxplot_stats$conf,
                                boxplot_stats_out = boxplot_stats$out

                            )

                            # Append the result to the predicted_outputAndTime_results_list
                            predicted_outputAndTime_results_list[[i]] <<- predicted_outputAndTime
                        }
                    }, error = function(e) {
                        # Handle the error and continue to the next iteration
                        message(sprintf("Error in iteration %d: %s", i, e$message))
                        next
                    })

                    my_optimal_epoch_out_vector[[i]] <<- predicted_outputAndTime$optimal_epoch
                    perform_prediction(run_id = paste("run", i), predicted_output = all_predicted_outputs[[i]], actual_values = y)
                }



                run_results_1_1 <<- results_list[[1]]
                run_results_1_2 <<- results_list[[2]]
                run_results_1_3 <<- results_list[[3]]
                run_results_1_4 <<- results_list[[4]]
                run_results_1_5 <<- results_list[[5]]

                predicted_outputAndTime_results_list_1_1 <<- predicted_outputAndTime_results_list[[1]]
                predicted_outputAndTime_results_list_1_2 <<- predicted_outputAndTime_results_list[[2]]
                predicted_outputAndTime_results_list_1_3 <<- predicted_outputAndTime_results_list[[3]]
                predicted_outputAndTime_results_list_1_4 <<- predicted_outputAndTime_results_list[[4]]
                predicted_outputAndTime_results_list_1_5 <<- predicted_outputAndTime_results_list[[5]]

                #$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$

                # Copy the elements you want
            if(learnOnlyTrainingRun == TRUE){
                for (i in 1:num_networks) {  # Loop up to 5 as specified
                    # Create a new list for each run
                    new_run_results <- list(
                        input_size = results_list[[i]]$input_size,
                        output_size = results_list[[i]]$output_size,
                        N = results_list[[i]]$N,
                        never_ran_flag = results_list[[i]]$never_ran_flag,
                        num_samples = results_list[[i]]$num_samples,
                        num_test_samples = results_list[[i]]$num_test_samples,
                        num_training_samples = results_list[[i]]$num_training_samples,
                        num_validation_samples = results_list[[i]]$num_validation_samples,
                        num_networks = results_list[[i]]$num_networks,
                        update_weights = results_list[[i]]$update_weights,
                        update_biases = results_list[[i]]$update_biases,
                        lr = results_list[[i]]$lr,
                        lambda = results_list[[i]]$lambda,
                        num_epochs = results_list[[i]]$num_epochs,
                        run_id = results_list[[i]]$run_id,
                        threshold = results_list[[i]]$threshold,
                        predicted_output = predicted_outputAndTime_results_list[[i]]$predicted_output,
                        predicted_output_tail = tail(predicted_outputAndTime_results_list[[i]]$predicted_output),
                        actual_values_tail = tail(results_list[[i]]$actual_values),
                        differences = tail(predicted_outputAndTime_results_list[[i]]$differences),
                        summary_stats = predicted_outputAndTime_results_list[[i]]$summary_stats,
                        boxplot_stats_stats = predicted_outputAndTime_results_list[[i]]$boxplot_stats_stats,
                        boxplot_stats_n = predicted_outputAndTime_results_list[[i]]$boxplot_stats_n,
                        boxplot_stats_conf = predicted_outputAndTime_results_list[[i]]$boxplot_stats_conf,
                        boxplot_stats_out = predicted_outputAndTime_results_list[[i]]$boxplot_stats_out,
                        X = results_list[[i]]$X,
                        y = results_list[[i]]$y,
                        weights = weights_stored,
                        biases = biases_stored
                    )

                    # Dynamically assign the new list to a variable with a dynamic name
                    assign(paste0("new_list_run_results_1_", i), new_run_results, envir = .GlobalEnv)
                }


            }

                #$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$

            }else if(never_ran_flag == FALSE){

            # Train each SONN in the ensemble on the Rdata
                for (i in 1:length(self$ensemble)) {

                    #self$ensemble[[i]]$learn(Rdata, labels, lr)

                    predicted_outputAndTime <- suppressMessages(invisible(self$ensemble[[i]]$train_with_l2_regularization(Rdata, labels, lr, num_epochs, i, update_weights, update_biases)))

                    my_optimal_epoch_out_vector[[i]] <<- predicted_outputAndTime$optimal_epoch
                    perform_prediction(run_id = paste("run", i), predicted_output = predicted_outputAndTime$predicted_output_l2$predicted_output, actual_values = y)

                }
                #biases will only be a 1x1 not 10x1, because it does not get seasoned by learnl2()
                run_results_2_1 <<- results_list[[1]]
                run_results_2_2 <<- results_list[[2]]
                run_results_2_3 <<- results_list[[3]]
                run_results_2_4 <<- results_list[[4]]
                run_results_2_5 <<- results_list[[5]]

            }
            print(paste("Length of all_predicted_outputs:", length(all_predicted_outputs)))
            print(paste("Length of all_prediction_times:", length(all_prediction_times)))
#---------------------------------------------------------------------------------------------------------------------------------------------#
            # Update performance and relevance metrics
            #for (i in 1:length(self$ensemble)) {
                if(learnOnlyTrainingRun == FALSE){
                    performance_relevance_plots <- self$update_performance_and_relevance(Rdata, labels, lr, ensemble_number, predicted_output_list = all_predicted_outputs, learn_time = NULL, prediction_time_list = all_prediction_times)
                }else if(learnOnlyTrainingRun == TRUE){
                    performance_relevance_plots <- self$update_performance_and_relevance(Rdata, labels, lr, ensemble_number, predicted_output = predicted_output, learn_time = learn_results$learn_time, prediction_time = NULL)
#######----------------------------------->@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@fix predicted_output = predicted_output to make [[ensemble number]]
                }
            #}
            if(showMeanBoxPlots == TRUE){
            print(performance_relevance_plots$performance_high_mean_plots)
            print(performance_relevance_plots$performance_low_mean_plots)
            print(performance_relevance_plots$relevance_high_mean_plots)
            print(performance_relevance_plots$relevance_low_mean_plots)
            }

     },
        # Method for updating performance and relevance metrics
        update_performance_and_relevance = function(Rdata, labels, lr, ensemble_number, predicted_output_list, learn_time, prediction_time_list) {

            # Debugging information
            print(paste("Length of ensemble:", length(self$ensemble)))
            print(paste("Length of predicted_output_list:", length(predicted_output_list)))
            print(paste("Length of prediction_time_list:", length(prediction_time_list)))



            # Initialize lists to store performance and relevance metrics for each SONN
            performance_list <- list()
            relevance_list <- list()

#████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████
            # Calculate performance and relevance for each SONN in the ensemble
            for (i in 1:length(self$ensemble)) {
                if(learnOnlyTrainingRun == FALSE){

                    single_predicted_output <- predicted_output_list[[i]]
                    single_prediction_time <- prediction_time_list[[i]]
                    print("!!!!!!!!!!!!!!!!!!!!!!!!!!!!!")
                    print(head(single_predicted_output))
                    print("!!!!!!!!!!!!!!!!!!!!!!!!!!!!!")
                    print(single_prediction_time)
                    print("!!!!!!!!!!!!!!!!!!!!!!!!!!!!!")
                    performance_list[[i]] <- calculate_performance(self$ensemble[[i]], Rdata, labels, lr, i, single_predicted_output, single_prediction_time)

                    relevance_list[[i]] <- calculate_relevance(self$ensemble[[i]], Rdata, labels, i, single_predicted_output)

                }else if(learnOnlyTrainingRun == TRUE){

                    performance_list[[i]] <- calculate_performance_learn(self$ensemble[[i]], Rdata, labels, lr, i, single_predicted_output, learn_time)

                    relevance_list[[i]] <- calculate_relevance_learn(self$ensemble[[i]], Rdata, labels, i, single_predicted_output)

                }
            }
#████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████

#global for checkng names
            # Extract names and metrics for performance and relevance
            performance_metrics <<- lapply(seq_along(performance_list), function(i) performance_list[[i]]$metrics)
            performance_names <<- lapply(seq_along(performance_list), function(i) performance_list[[i]]$names)
            relevance_metrics <<- lapply(seq_along(relevance_list), function(i) relevance_list[[i]]$metrics)
            relevance_names <<- lapply(seq_along(relevance_list), function(i) relevance_list[[i]]$names)





            # Append performance_list to performance_augmentation
            self$performance_augmentation <- lapply(performance_list, function(x) x$metrics)
            self$relevance_augmentation <- lapply(relevance_list, function(x) x$metrics)






            # Convert the matrix to a data frame without modifying row names
            # Initialize empty vectors to store values and row names
            values <- c()
            metrics <- c()

            # Process performance matrix
            process_performance <- function(matrix_data) {

                # Create a data frame with duplicate row names allowed
                df <- data.frame(Value = as.matrix(unlist(matrix_data)), Metric = rownames(as.matrix(unlist(matrix_data))), row.names = NULL)

                # Switch column order
                df <- df[, c("Metric", "Value")]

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

            performance_results <- process_performance(self$performance_augmentation)
            relevance_results <- process_performance(self$relevance_augmentation)

            performance_high_mean_df <- performance_results$high_mean_df
            performance_low_mean_df <- performance_results$low_mean_df
            if (length(relevance_results$high_mean_df) == 0){
                relevance_high_mean_df <- NULL
            }else{
            relevance_high_mean_df <- relevance_results$high_mean_df
            relevance_low_mean_df <- relevance_results$low_mean_df
            }
            # Call the two new functions and get the plots
            print("Calling Performance update_performance_and_relevance_high")
            performance_high_mean_plots <<- self$update_performance_and_relevance_high(performance_high_mean_df)

            print("Finished Performance update_performance_and_relevance_high")
            print("Calling Performance update_performance_and_relevance_low")
            performance_low_mean_plots <<- self$update_performance_and_relevance_low(performance_low_mean_df)

            print("Finished Performance update_performance_and_relevance_low")

            print("Calling Relevance update_performance_and_relevance_high")
            relevance_high_mean_plots <<- self$update_performance_and_relevance_high(relevance_high_mean_df)

            print("Finished Relevance update_performance_and_relevance_high")
            print("Calling Relevance update_performance_and_relevance_low")

            relevance_low_mean_plots <<- self$update_performance_and_relevance_low(relevance_low_mean_df)

            # Call find_and_print_best_performing_models with appropriate arguments
            self$find_and_print_best_performing_models(performance_names, relevance_names, performance_metrics, relevance_metrics, target_metric_name_best)

            # Call find_and_print_worst_performing_models with appropriate arguments
            self$find_and_print_worst_performing_models(performance_names, relevance_names, performance_metrics, relevance_metrics, target_metric_name_worst)

            # Return the lists of plots
            return(list(performance_high_mean_plots = performance_high_mean_plots, performance_low_mean_plots = performance_low_mean_plots, relevance_high_mean_plots = relevance_high_mean_plots, relevance_low_mean_plots = relevance_low_mean_plots))
        },

update_performance_and_relevance_high = function(high_mean_df) {
    # Initialize empty lists to store the plots
    high_mean_plots <- list()

    # Create box plots for metrics with means greater than 10
    identify_outliers <- function(y) {
        o <- boxplot.stats(y)$out
        return(if(length(o) == 0) NA else o)
    }

    # Create box plots for metrics with means greater than 10
    for (metric in unique(high_mean_df$Metric)) {
        # Subset the data for the current metric
        plot_data <- high_mean_df[high_mean_df$Metric == metric, ]

        # Add a column to identify outliers and row names
        plot_data <- plot_data %>%
            mutate(Outlier = ifelse(Value %in% identify_outliers(Value), Value, as.numeric(NA)),
                   RowName = rownames(plot_data$RowNamesManaul))

        # Set the RowName to NA where there are no outliers
        plot_data$RowName[which(is.na(plot_data$Outlier))] <- as.numeric(NA)

        # Create box plot
        high_mean_plot <- ggplot(plot_data, aes(x = Metric, y = Value)) +
            geom_boxplot() +
            geom_text(aes(label = RowName), na.rm = TRUE, hjust = -0.3) +
            labs(title = paste("Boxplot for", metric),
                 x = "Metric",
                 y = "Value") +
            theme_minimal()
        high_mean_plot
        # Store the plot in the list
        high_mean_plots[[metric]] <- high_mean_plot
    }
    return(high_mean_plots)
    #return(grid.arrange(grobs = high_mean_plots, ncol = length(unique(high_mean_df$Metric))))
},

update_performance_and_relevance_low = function(low_mean_df) {
    identify_outliers <- function(y) {
        o <- boxplot.stats(y)$out
        return(if(length(o) == 0) NA else o)
    }

    low_mean_plots <- list()
    # Loop over each unique metric
    for (metric in unique(low_mean_df$Metric)) {
        # Subset the data for the current metric
        plot_data <- low_mean_df[low_mean_df$Metric == metric, ]

        # Add a column to identify outliers and row names
        plot_data <- plot_data %>%
            mutate(Outlier = ifelse(Value %in% identify_outliers(Value), Value, as.numeric(NA)),
                   RowName = rownames(plot_data$RowNamesManaul))

        # Set the RowName to NA where there are no outliers
        plot_data$RowName[which(is.na(plot_data$Outlier))] <- as.numeric(NA)

        # Create box plot
        low_mean_plot <- ggplot(plot_data, aes(x = Metric, y = Value)) +
            geom_boxplot() +
            labs(title = paste("Boxplot for", metric),
                 x = "Metric",
                 y = "Value") +
            theme_minimal()

        # Add text labels for the outliers
        low_mean_plot <- low_mean_plot +
            geom_text(aes(label = RowName), na.rm = TRUE, hjust = -0.3)

        # Store the plot in the list
        low_mean_plots[[metric]] <- low_mean_plot
    }
    return(low_mean_plots)
    #return(grid.arrange(grobs = low_mean_plots, ncol = length(unique(16))))
# },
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

find_and_print_best_performing_models = function(performance_names, relevance_names, performance_metrics, relevance_metrics, target_metric_name_best) {
    # Initialize an empty list to hold all metric names
    all_metric_names <- union(unlist(performance_names), unlist(relevance_names))

    # Check if the target metric exists in the list of all metrics
    if (!(target_metric_name_best %in% all_metric_names)) {
        cat("Target metric", target_metric_name_best, "not found.")
        return(NULL)
    }

    # Now, let's find the best-performing model for the target metric
    best_performance_value <- -Inf
    best_model_index <- NULL

    for (i in seq_along(performance_metrics)) {
        metric_index <- match(target_metric_name_best, performance_names[[i]])
        if (!is.na(metric_index)) {
            metric_value <- performance_metrics[[i]][[metric_index]]
            if (!is.null(metric_value) && !any(is.na(metric_value)) && !any(isTRUE(metric_value)) && all(metric_value > best_performance_value)) {
                best_performance_value <- metric_value
                best_model_index <- i
            }
        }
    }

    for (i in seq_along(relevance_metrics)) {
        metric_index <- match(target_metric_name_best, relevance_names[[i]])
        if (!is.na(metric_index)) {
            metric_value <- relevance_metrics[[i]][[metric_index]]
            if (!is.null(metric_value) && !any(is.na(metric_value)) && !any(isTRUE(metric_value)) && all(metric_value > best_performance_value)) {
                best_performance_value <- metric_value
                best_model_index <- i + length(performance_metrics)  # Adjust index for relevance metrics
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
},

find_and_print_worst_performing_models = function(performance_names, relevance_names, performance_metrics, relevance_metrics, target_metric_name_worst) {
    # Initialize an empty list to hold all metric names
    all_metric_names <- union(unlist(performance_names), unlist(relevance_names))

    # Check if the target metric exists in the list of all metrics
    if (!(target_metric_name_worst %in% all_metric_names)) {
        cat("Target metric", target_metric_name_worst, "not found.")
        return(NULL)
    }

    # Now, let's find the worst-performing model for the target metric
    worst_performance_value <- Inf
    worst_model_index <- NULL

    for (i in seq_along(performance_metrics)) {
        metric_index <- match(target_metric_name_worst, performance_names[[i]])
        if (!is.na(metric_index)) {
            metric_value <- performance_metrics[[i]][[metric_index]]
            if (!is.null(metric_value) && !any(is.na(metric_value)) && !any(isTRUE(metric_value)) && all(metric_value < worst_performance_value)) {
                worst_performance_value <- metric_value
                worst_model_index <- i
            }
        }
    }

    for (i in seq_along(relevance_metrics)) {
        metric_index <- match(target_metric_name_worst, relevance_names[[i]])
        if (!is.na(metric_index)) {
            metric_value <- relevance_metrics[[i]][[metric_index]]
            if (!is.null(metric_value) && !any(is.na(metric_value)) && !any(isTRUE(metric_value)) && all(metric_value < worst_performance_value)) {
                worst_performance_value <- metric_value
                worst_model_index <- i + length(performance_metrics)  # Adjust index for relevance metrics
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
}





    )
)


# Helper functions

calculate_performance <- function(SONN, Rdata, labels, lr, ensemble_number, predicted_output = predicted_output, prediction_time) {

    # Perform kmeans clustering and obtain cluster assignments
    result <- kmeans(X, centers = 3)
    cluster_assignments <- result$cluster  # Cluster assignments

    # Calculate performance metrics
    perf_metrics <- list(
        #quantization_error = quantization_error(SONN, Rdata),
        topographic_error = topographic_error(SONN, Rdata, threshold),
        clustering_quality_db = clustering_quality_db(SONN, Rdata, cluster_assignments),
        MSE = MSE(SONN, Rdata, labels, predicted_output),
        #generalization_ability = generalization_ability(SONN, Rdata),
        speed = speed(SONN, learn_time, prediction_time),
        memory_usage = memory_usage(SONN, Rdata),
        robustness = robustness(SONN, Rdata, labels, lr, num_epochs, ensemble_number, predicted_output)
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

calculate_relevance <- function(SONN, Rdata, labels, ensemble_number, predicted_output = predicted_output) {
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
        novelty = novelty(SONN, Rdata, labels, predicted_output),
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

calculate_performance_learn <- function(SONN, Rdata, labels, lr, ensemble_number, predicted_output = predicted_output$predicted_output, learn_timeL) {

        # Perform kmeans clustering and obtain cluster assignments
        result <- kmeans(X, centers = 3)
        cluster_assignments <- result$cluster  # Cluster assignments

        # Calculate performance metrics
        perf_metrics <- list(
            #quantization_error = quantization_error(SONN, Rdata),
            topographic_error = topographic_error(SONN, Rdata, threshold),
            clustering_quality_db = clustering_quality_db(SONN, Rdata, cluster_assignments),
            MSE = MSE(SONN, Rdata, labels, predicted_output),
            #generalization_ability = generalization_ability(SONN, Rdata),
            speed = speedspeed(SONN, learn_time, prediction_time),
            memory_usage = memory_usage(SONN, Rdata),
            robustness = robustness(SONN, Rdata, labels, lr, num_epochs, ensemble_number, predicted_output)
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

calculate_relevance_learn <- function(SONN, Rdata, labels, ensemble_number, predicted_output = predicted_output$prediction_time) {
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
            novelty = novelty(SONN, Rdata, labels, predicted_output),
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


add_network_to_ensemble <- function(ensemble, new_networks, Rdata, labels, lr, predicted_output, metric_name) {
    best_model_index <- NULL
    best_performance_value <- -Inf  # Initialize with negative infinity for maximization

    # Evaluate performance of each new network
    for (i in seq_along(new_networks)) {
        new_network <- new_networks[[i]]

        # Ensure the new network is compatible
        if (new_network$input_size != ensemble$input_size || new_network$output_size != ensemble$output_size) {
            stop("New network is not compatible with the ensemble.")
        }

        # Calculate performance for the new network
        new_performance <- calculate_performance(new_network, Rdata, labels, lr, length(ensemble$ensemble) + 1, predicted_output)

        metric_index <- match(metric_name, new_performance$names)
        if (!is.na(metric_index)) {
            metric_value <- new_performance$metrics[[metric_index]]
            if (!is.null(metric_value) && !any(is.na(metric_value)) && !any(isTRUE(metric_value)) && all(metric_value > best_performance_value)) {  # Change this comparison if you need to minimize
                best_performance_value <- metric_value
                best_model_index <- i
            }
        }
    }

    # Add the best-performing network to the ensemble
    if (!is.null(best_model_index)) {
        best_network <- new_networks[[best_model_index]]
        ensemble$ensemble <- c(ensemble$ensemble, list(best_network))

        # Update the performance metrics for the ensemble
        new_performance <- calculate_performance(best_network, Rdata, labels, lr, length(ensemble$ensemble), predicted_output)
        ensemble$performance <- c(ensemble$performance, new_performance$metrics)
        ensemble$performance_names <- c(ensemble$performance_names, new_performance$names)

        cat("Added SONN", best_model_index, "to the ensemble based on best", metric_name, "metric:", best_performance_value, "\n")
    } else {
        cat("No best-performing model found for metric:", metric_name, "\n")
    }
}

prune_network_from_ensemble <- function(ensemble, metric_name) {
    # Initialize the worst model index and worst performance value
    worst_model_index <- NULL
    worst_performance_value <- Inf

    # Loop through each network in the ensemble to find the worst-performing one for the specified metric
    for (i in seq_along(ensemble$ensemble)) {
        metric_index <- match(metric_name, ensemble$performance_names[[i]])
        if (!is.na(metric_index)) {
            metric_value <- ensemble$performance_metrics[[i]][[metric_index]]
            if (!is.null(metric_value) && !any(is.na(metric_value)) && !any(isTRUE(metric_value)) && all(metric_value < worst_performance_value)) {
                worst_performance_value <- metric_value
                worst_model_index <- i
            }
        }
    }

    # If a worst-performing model is found, remove it from the ensemble
    if (!is.null(worst_model_index)) {
        removed_network <- ensemble$ensemble[[worst_model_index]]
        ensemble$ensemble <- ensemble$ensemble[-worst_model_index]
        ensemble$performance_metrics <- ensemble$performance_metrics[-worst_model_index]
        ensemble$performance_names <- ensemble$performance_names[-worst_model_index]

        # Print information about the removed network
        cat("Removed SONN", worst_model_index, "from the ensemble based on worst", metric_name, "metric:", worst_performance_value, "\n")

        return(removed_network)
    } else {
        cat("No worst-performing model found for metric:", metric_name, "\n")
        return(NULL)
    }
}



# Define a list of ports
ports <- c("localhost:80", "localhost:8082", "localhost:7680")

# Define the train_decentralized function
train_decentralized <- function(Rdata, labels, ensemble, ports) {
    # Create a TensorFlow cluster with custom ports
    cluster <- tf$train$ClusterSpec(
        worker = ports
    )

    # Create a server for the cluster
    server <- tf$train$Server(cluster, job_name = "worker", task_index = 0)

    # Create a TensorFlow session
    sess <- tf$Session(server$target, config = tf$ConfigProto(log_device_placement = TRUE))

    # Initialize the ensemble of SONNs
    for (i in 1:length(ensemble$ensemble)) {
        ensemble$ensemble[[i]]$initialize_weights_and_biases(sess)
    }

    # Train the ensemble on the Rdata
    for (epoch in 1:num_epochs) {
        for (i in 1:nrow(Rdata)) {
            # Get the current batch of Rdata
            batch_Rdata <- Rdata[i:(i + batch_size), , drop = FALSE]
            batch_labels <- labels[i:(i + batch_size)]

            # Train each SONN in the ensemble on the batch Rdata
            for (j in 1:length(ensemble$ensemble)) {
                ensemble$ensemble[[j]]$train(sess, batch_Rdata, batch_labels)
            }
        }

        # Update the performance and relevance metrics
        for (k in 1:length(ensemble$ensemble)) {
            performance_list[[k]] <- calculate_performance(ensemble$ensemble[[k]], Rdata, labels, lr, k, predicted_output)
            relevance_list[[k]] <- calculate_relevance(ensemble$ensemble[[k]], Rdata, labels, k, predicted_output)
        }
    }

    # Close the TensorFlow session
    sess$close()
}
#$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$
#    _     _      _     _      _     _      _     _      _     _      _     _      _     _  $$$$$$$$$$$$$$$$$$$$$$$$$$
#   (c).-.(c)    (c).-.(c)    (c).-.(c)    (c).-.(c)    (c).-.(c)    (c).-.(c)    (c).-.(c) $$$$$$$$$$$$$$$$$$$$$$$$$$
#    / ._. \      / ._. \      / ._. \      / ._. \      / ._. \      / ._. \      / ._. \  $$$$$$$$$$$$$$$$$$$$$$$$$$
# __\( Y )/__  __\( Y )/__  __\( Y )/__  __\( Y )/__  __\( Y )/__  __\( Y )/__  __\( Y )/__ $$$$$$$$$$$$$$$$$$$$$$$$$$
#(_.-/'-'\-._)(_.-/'-'\-._)(_.-/'-'\-._)(_.-/'-'\-._)(_.-/'-'\-._)(_.-/'-'\-._)(_.-/'-'\-._)$$$$$$$$$$$$$$$$$$$$$$$$$$
#   || M ||      || E ||      || T ||      || R ||      || I ||      || C ||      || S ||   $$$$$$$$$$$$$$$$$$$$$$$$$$
# _.' `-' '._  _.' `-' '._  _.' `-' '._  _.' `-' '._  _.' `-' '._  _.' `-' '._  _.' `-' '._ $$$$$$$$$$$$$$$$$$$$$$$$$$
#(.-./`-'\.-.)(.-./`-'\.-.)(.-./`-'\.-.)(.-./`-`\.-.)(.-./`-'\.-.)(.-./`-'\.-.)(.-./`-`\.-.)$$$$$$$$$$$$$$$$$$$$$$$$$$
#`-'     `-'  `-'     `-'  `-'     `-'  `-'     `-'  `-'     `-'  `-'     `-'  `-'     `-'  $$$$$$$$$$$$$$$$$$$$$$$$$$
#$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$

quantization_error <- function(SONN, Rdata) {

    # Ensure both SONN$weights and Rdata are numeric matrices
    if (!is.matrix(Rdata)) {
        stop("Rdata must be a matrix.")
    }else if (!is.matrix(SONN$weights)){
        stop("SONN$weights must be a matrix.")
    }

    if (!is.numeric(SONN$weights) || !is.numeric(Rdata)) {
        stop("Both SONN$weights and Rdata must be numeric matrices. If train data is not numeric MUST ADD PREPROCESSING ONE-HOTENCODING OR LABEL ENCODING NORMALZING OR SCALING ALL FEATURES CONTR TO DIST CALC EQUALLY")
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
        min_dist  # Return the minimum distance for the current Rdata point
    })
    print("quantization error")
    print(mean(distances, na.rm = TRUE))
    # Return the average distance, which measures how well the network represents the input data
    mean(distances, na.rm = TRUE)  # Remove NA values when calculating the mean
    print("quantization error complete")
}

topographic_error <- function(SONN, Rdata, N, threshold = NULL) {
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

        if (N > 1) {
            # Check if SONN$map is a matrix
            if (!is.matrix(SONN$map)) {
                stop("SONN$map must be a matrix.")
            }

            # Find the indices of the first and second closest neurons
            closest_neurons <- order(distances)[1:2]

            # Check if the closest neurons are adjacent in the map
            error <- !is.adjacent(SONN$map, closest_neurons[1], closest_neurons[2])
        } else {
            # Check if the distance is greater than the threshold
            error <- min(distances) > threshold
        }

        error
    })
    print("topographic error")
    print(errors, na.rm = TRUE)
    # Return the topographic error as a proportion
    mean(errors, na.rm = TRUE)
    print("topographic error complete")
}

is.adjacent <- function(map, neuron1, neuron2) {
    # Find the positions of the neurons in the map
    pos1 <- which(map == neuron1, arr.ind = TRUE)
    pos2 <- which(map == neuron2, arr.ind = TRUE)

    # Calculate the grid distance between the two neurons
    grid_dist <- sum(abs(pos1 - pos2))

    # Neurons are adjacent if the grid distance is 1
    grid_dist == 1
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
    # print(head(Rdata))
    # print(head(labels))
    # print(head(predicted_output))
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
speed <- function(SONN, learn_time, prediction_time) {

    if(learnOnlyTrainingRun == FALSE){
        print("Prediction Time")
        print(prediction_time)
    }else if (learnOnlyTrainingRun == TRUE){
        print("Learning Time")
        print(learn_time)
    }
    print("speed")

    print("speed complete")
}

# Memory usage
memory_usage <- function(SONN, Rdata) {
    # Calculate the memory usage of the SONN object
    object_size <- object.size(SONN)

    # Calculate the memory usage of the Rdata
    Rdata_size <- object.size(Rdata)

    # Return the total memory usage
    return(object_size + Rdata_size)

    print("memory")
    print(memory)
    print("memory_usage complete")
}

# Robustness
robustness <- function(SONN, Rdata, labels, lr, num_epochs, ensemble_number, predicted_output) {
#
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
#
#
# learn_r <- SONN$learn(noisy_Rdata, labels, lr)
# predicted_outputAndTime_r <<- suppressMessages(invisible(SONN$train_with_l2_regularization(noisy_Rdata, labels, lr, num_epochs, ensemble_number, update_weights, update_biases)))
#
#
#
# # for(i in 1:length(my_robustness_vector)){
# #
# #
# #
# # # # Predict the class of the noisy Rdata
# # noisy_Rdata_predictions <<- SONN$predict(noisy_Rdata)
# #
# # # Calculate the error for the entire dataset
# # error_1000x1_r <- labels - noisy_Rdata_predictions$predicted_output
# #
# # # Record the loss (mean squared error) for the current epoch
# # losses[i] <- mean(error_1000x1_r^2)
# # }
# # # Find the index where the validation loss starts to increase
# # optimal_epoch_robust <- which(diff(losses) > 0)[1]
# #
# # # Plot the loss over epochs
# # plot(losses, type = 'l', main = paste('Loss Over 0.2 SD increase in Noisy Data for SONN', ensemble_number), xlab = 'Robustness', ylab = 'Loss per 0.2 SD Increase', col = 'skyblue', lwd = 2.0)
# #
# # # Add a point or line indicating the optimal epoch
# # points(optimal_epoch_robust, losses[optimal_epoch_robust], col = 'blue', pch = 16)
# #
# # # Add text for the equation
# # eq <- paste("Optimal SD:", optimal_epoch_robust, "\nLoss:", round(losses[optimal_epoch_robust], 2))
# # text(optimal_epoch_robust - 0.5, losses[optimal_epoch_robust] + 0.5, eq, pos = 4, col = "blue", adj = 0)
# #
# #
# # # Calculate the classification accuracy on the noisy Rdata
# # accuracy <<- mean((labels - noisy_Rdata_predictions$predicted_output)^2)
# #
# accuracy <<- mean((labels - predicted_outputAndTime_r$predicted_output_l2$predicted_output)^2)
#
# # # Return the accuracy on the noisy Rdata
# return(accuracy)
#
# print("robustness")
# print(accuracy)
# print("robustness complete")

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
    # # Predict the output for each Rdata point
    # predictions <- SONN$predict(Rdata)

    # Calculate the entropy of the predictions
    entropy <- -sum(predicted_output * log2(predicted_output))

    print("diversity")
    print(entropy)
    # Return the entropy
    return(entropy)

    print("diversity complete")
}

# Novelty MSE
novelty <- function(SONN, Rdata, labels, predicted_output) {
    # # Predict the output for each Rdata point
    # predictions <- SONN$predict(Rdata)

    # Calculate the distance between each prediction and its corresponding label
    distances <- mapply(function(x, y) {
        sqrt(sum((x - y)^2))  # Euclidean distance calculation
    }, predicted_output, labels)

    # Calculate the average distance
    avg_distance <- mean(distances, na.rm = TRUE)

    print("novelty")
    print(avg_distance)
    return(avg_distance)

    print("novelty complete")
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


