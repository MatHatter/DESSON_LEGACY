# dist_mat <- dist(do.call(rbind, centroids))^2
print("dim(self$weights)") ###
print(dim(self$weights))
print("class(self$weights)")
print(class(self$weights))
print("dim(noisy)")
print(dim((noisy_Rdata)))
print("class(noisy)")
print(class((noisy_Rdata)))
print("dim(self$biases)")
print(dim(as.matrix(self$biases)))
print("class(self$biases)")
print(class(as.matrix(self$biases)))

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

# 407
# # Performance High Mean DataFrame
# performance_high_mean_df <- performance_results$high_mean_df
# print("Performance High Mean DataFrame:")
# print(performance_high_mean_df)
#
# # Performance Low Mean DataFrame
# performance_low_mean_df <- performance_results$low_mean_df
# print("Performance Low Mean DataFrame:")
# print(performance_low_mean_df)
#
# # Relevance High Mean DataFrame
# relevance_high_mean_df <- relevance_results$high_mean_df
# print("Relevance High Mean DataFrame:")
# print(relevance_high_mean_df)
#
# # Relevance Low Mean DataFrame
# relevance_low_mean_df <- relevance_results$low_mean_df
# print("Relevance Low Mean DataFrame:")
# print(relevance_low_mean_df)

#pass bin names to plt

#speed work around but try test the proper way
speed <- function() {
    # Return the training and prediction times
    return(list(training_time = predicted_outputAndTime$training_time, prediction_time = predicted_outputAndTime$predicted_output_l2$prediction_time))
}

#label the plots for precision and mean precision

#make an on/off switch for mean boxplots


#   ===============================> predicted_output = predicted_output
#perform_prediction <- function(run_id, ensemble_number, num_epochs, threshold, predicted_output = predicted_outputAndTime$predicted_output_l2$predicted_output, actual_values) {

#475
learn_results <<- self$ensemble[[i]]$learn(Rdata, labels, lr)
all_learn_times[[i]] <- learn_results$learn_time
all_predicted_outputs_learn[[i]] <- learn_results$predicted_output_learn
#Had to assign gloabl vairable, because normal local list assigning was not working
assign(paste0("all_learn_times_", i), all_learn_times, envir = .GlobalEnv)
assign(paste0("all_predicted_outputs_learn_", i), all_predicted_outputs_learn, envir = .GlobalEnv)

# Combine the assigned values into a single list
all_learn_times <<- all_learn_times_5
all_predicted_outputs_learn <<- all_predicted_outputs_learn_5
# print("@@@@@@@@@@@@@@@@@@@@@@@@@")
# print(head(all_learn_times[[i]]))
# print(head(all_predicted_outputs_learn[[i]]))
# print("@@@@@@@@@@@@@@@@@@@@@@@@@")
lr <- c(0.0010,

    lr     lambda       significant_numeric
2  0.0010  0.1000                   1
5  0.0001  0.0100                   1
6  0.0010  0.0100                   1
9  0.0001  0.0010                   1
10 0.0010  0.0010                   1
13 0.0001  0.0001                   1
14 0.0010  0.0001                   1

maybe add # Add Ensemble and Model names to performance_list
ensemble_name <- attr(self$ensemble[[i]], "ensemble_name")
model_name <- attr(self$ensemble[[i]], "model_name")

ensemble_name_model_name <- paste("Ensemble:", ensemble_name, "Model:", model_name)
to update  update_performance_and_relevance only
