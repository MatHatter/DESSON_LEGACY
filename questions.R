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
