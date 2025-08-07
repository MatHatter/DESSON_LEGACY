# Create a matrix of data
mat_data <- matrix(c(1, 2, 3, NA, 5, 6, 7, 8, 9), ncol = 3)

# Create a vector of cluster assignments
cluster_assignments <- c(1, 2, 3, 1, NA, 2, 3, NA, 1)

# Create a subset of mat_data that only includes the rows with valid cluster assignments
mat_data_subset <- mat_data[rownames(mat_data) %in% cluster_assignments,]

mat_data <- matrix(c(1, 2, 3, NA, 5, 6, 7, 8, 9), ncol = 3,
                   dimnames = list(c("1", "2", "3"),
                                   c("col1", "col2", "col3")))

cluster_assignments <- c(1, 2, 3, 1, 3, 2, 3, 2, 1)

mat_data_subset <- mat_data[rownames(mat_data) %in% cluster_assignments,]

mat_data_subset

#######################################
 mat_data <- matrix(c(1, 2, 3, NA, 5, 6, 7, 8, 9), ncol = 3,
                                         dimnames = list(c("1", "2", "3"),
                                                           c("col1", "col2", "col3")))

cluster_assignments <- c(1, 2, 3, 1, 3, 2, 3, 2, 1)

mat_data_subset <- mat_data[rownames(mat_data) %in% cluster_assignments,]

mat_data_subset
tapply(mat_data_subset, cluster_assignments, FUN = function(x) colMeans(x))
###############################

mat_data <- matrix(c(1, 2, 3, 4, 5, 6, 7, 8, 9), ncol = 3,dimnames = list(c("1", "2", "3"),
                                                                          c("col1", "col2", "col3")))

# Create a vector of cluster assignments
cluster_assignments <- c(1, 2, 3, 1, NA, 2, 3, NA, 1)

# Create a subset of mat_data that only includes the rows with valid cluster assignments
mat_data_subset <- mat_data[rownames(mat_data) %in% cluster_assignments,]
mat_data_subset
tapply(mat_data_subset, cluster_assignments, FUN = function(x) colMeans(x))
