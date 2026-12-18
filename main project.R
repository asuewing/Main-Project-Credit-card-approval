# For my project I what to explore a binary outcome of some dataset
# My initial thoughts are to use a credit card approval dataset but if 
# I can't find the data for that I will explore other options
# I will carry out EDA to explore the data and then if there are no major
# issues I will continue with classification models.

install.packages("DiagrammeR")

library(pdftools)
library(SmartEDA)
library(dplyr)
library(ggplot2)
library(patchwork)
library(tidyr)
library(GGally)
library(caret)
library(randomForest)
library(keras3)
library(ResourceSelection)
library(pROC)
library(gridExtra)
library(grid)
library(DiagrammeR)


# Import Dataset
text <- pdf_text("/Users/ascomputer/Library/CloudStorage/OneDrive-UniversityofKent/Maths Degree/Machine Learning/Main Project/cc_approvals dataset.pdf")
# Convert text into a vector and remove empty lines
lines <- unlist(strsplit(paste(text, collapse = "\n"), "\n"))
lines <- lines[lines != ""]

# Convert the data into dataframe
credit <- read.csv(
  text = paste(lines, collapse = "\n"),
  header = FALSE,
  na.strings = "?"
)

# Add column names
colnames(credit) <- c(
  "Gender", "Age", "Debt", "Married",
  "BankCustomer", "EducationLevel", "Ethnicity", "YearsEmployed",
  "PriorDefault", "Employed", "CreditScore", "DriversLicense",
  "Citizen", "ZipCode", "Income", "ApprovalStatus"
)

# Change credit approval status into 1 and 0 instead of + and - to be able to use glm
credit$ApprovalStatus <- factor(
  credit$ApprovalStatus,
  levels = c("-", "+"),
  labels = c(0, 1)
)

# Check structure
str(credit)

# View first few rows
head(credit)

# Check dimensions
dim(credit)
# Dimension of data is less than 1000 so pick a different dataset

# Import the new dataset
application <- read.csv("/Users/ascomputer/Library/CloudStorage/OneDrive-UniversityofKent/Maths Degree/Machine Learning/Main Project/Application_Data.csv")

################### EDA ##############################################

# Find out the dimensions of the application dataset
dim(application)
# Has enough data with 25128 lines and 21 columns

summary(application)

names(application)

##Data Quality##

# Explore the data
ExpData(data=application,type=1)
ExpData(data=application,type=2)

#Check an overview of the data to check the variable type and initial first few rows
str(application)

# Identify the names of the columns
names(application)

# Check if there any missing values
sum(is.na(application))
# As there was no missing values we don't need to remove any observations

#check if there are duplicated rows
sum(duplicated(application))
# No duplicated rows

## Univariate Analysis ##

# visually check the categorical data using barchart
ggplot(application, aes(x = Status)) +
  geom_bar()                     #plot status
# As there are hardly any were rejected (Status 0) it would be hard to predict
# rejected clients with this data. The model I find would have low sensitivity 
# for identifying rejected applicants. I will check the percentage first

# Number of applicants accepted/rejected
table(application$Status)

# Percentage table of applicants accepted/rejected
prop.table(table(application$Status)) * 100
# This shows that there is less than 0.5 percent of applicants that were rejected
# A model predicting everyone is accepted would achieve over 99.5% accuracy.
# I decided to select a different dataset due to the limited number of rejected applicants 
# relative to the number of predictor variables. With approximately 100 rejected applicants
# and over 10 predictors, there was a risk of overfitting and unreliable model estimates,
# potentially limiting the validity of comparisons between classification models.

# After exploring several other options decided on gym churn dataset from kaggle with 4000 lines
gym_churn <- read.csv("/Users/ascomputer/Library/CloudStorage/OneDrive-UniversityofKent/Maths Degree/Machine Learning/Main Project/gym_churn_us.csv")

################### EDA ##############################################

summary(gym_churn)

##Data Quality##

# Check a description of the data
ExpData(data=gym_churn,type=1)
ExpData(data=gym_churn,type=2)
# There are 14 variables which is over the 10 required for the project and 4000 lines 
# this is over the 1000 required for the project

#Check an overview of the data to check the variable type and initial first few rows
str(gym_churn)
# several of the variables are binary (gender, near location, partner, promo, phone, group
# and churn). The other variables are either integers (contract period, age) or numeric (additional
# charges and class frequency)

# Convert binary variables to factors
gym_churn$gender <- factor(gym_churn$gender)
gym_churn$Near_Location <- factor(gym_churn$Near_Location)
gym_churn$Partner <- factor(gym_churn$Partner)
gym_churn$Promo_friends <- factor(gym_churn$Promo_friends)
gym_churn$Group_visits <- factor(gym_churn$Group_visits)
gym_churn$Churn <- factor(gym_churn$Churn)

# Identify the names of the columns
names(gym_churn)

# Find out the dimensions of the medal dataset
dim(gym_churn)
# confirms the previous result from expdata that there are 4000 lines and 14 variables

# Check if there any missing values
sum(is.na(gym_churn))
# As there was no missing values I don't need to remove any observations

#check if there are duplicated rows
sum(duplicated(gym_churn))
# No duplicated rows

## Univariate Analysis ##

# visually check the continuous variables using boxplots and histograms

# Boxplots
b1 <- ggplot(gym_churn, aes(y = Age)) +
  geom_boxplot()                     #plot age

b2 <- ggplot(gym_churn, aes(y = Avg_additional_charges_total)) +
  geom_boxplot()                     #plot average additional charges spent 

b3 <- ggplot(gym_churn, aes(y = Lifetime)) +
  geom_boxplot()                     #plot lifetime

b4 <- ggplot(gym_churn, aes(y = Avg_class_frequency_total)) +
  geom_boxplot()                     #plot average class frequency

b5 <- ggplot(gym_churn, aes(y = Avg_class_frequency_current_month)) +
  geom_boxplot()                     #plot average frequency of the current month

# Histograms
h1 <- ggplot(gym_churn, aes(x = Age)) +
  geom_histogram(binwidth = 1)                     #plot age

h2 <- ggplot(gym_churn, aes(x = Avg_additional_charges_total)) +
  geom_histogram(binwidth = 30)                     #plot average additional charges spent

h3 <- ggplot(gym_churn, aes(x = Lifetime)) +
  geom_histogram(binwidth = 1)                     #plot lifetime

h4 <- ggplot(gym_churn, aes(x = Avg_class_frequency_total)) +
  geom_histogram(binwidth = 1)                     #plot average class frequency

h5 <- ggplot(gym_churn, aes(x = Avg_class_frequency_current_month)) +
  geom_histogram(binwidth = 1)                     #plot average frequency of the current month

b1 + h1 + b2 + h2 + b3 + h3 + b4 + h4 + b5 + h5 #show boxplots and histograms for each variable side by side

# Check summary again to get numeric values for the quartiles
summary(gym_churn)

# get the values of the outliers in order of size
sort(boxplot.stats(gym_churn$Age)$out)
sort(boxplot.stats(gym_churn$Avg_additional_charges_total)$out)
sort(boxplot.stats(gym_churn$Lifetime)$out)
sort(boxplot.stats(gym_churn$Avg_class_frequency_total)$out)
sort(boxplot.stats(gym_churn$Avg_class_frequency_current_month)$out)

# Age is normally distributed around 29 and has a lowest outlier of 18 and highest outlier of 38
# this makes sense so no need to remove
# Avg additional charges has a median of 136 has a minimum value of 0.1482 which isnt an outlier
# but seems very small but could be due to a customer only making one small purchase
# Lifetime has the highest frequency at the second bin of around 850 and then decreases after that
# Average class frequency and average class frequency current month have a similar distribution
# for their histograms so this could indicate that they are correlated so check that when doing bivariate
# analysis. There is the highest class frequency at around 2 classes and there are only high outliers
# with the highest being 6.1 classes.

# use barcharts to check categorical and discrete variables
c1 <- ggplot(gym_churn, aes(x = factor(Churn))) +
  geom_bar()                         #plot for churn (use factor to make sure the x axis shows categories not continuous)

c2 <- ggplot(gym_churn, aes(x = factor(gender))) +
  geom_bar()                          #plot for gender

c3 <- ggplot(gym_churn, aes(x = factor(Near_Location))) +
  geom_bar()                          #plot for being far or near the gym

c4 <- ggplot(gym_churn, aes(x = factor(Partner))) +
  geom_bar()                        #plot for if they have a partner

c5 <- ggplot(gym_churn, aes(x = factor(Promo_friends))) +
  geom_bar()                        #plot for whether they were referred by a friend

c6 <- ggplot(gym_churn, aes(x = factor(Phone))) +
  geom_bar()                        #plot for if they provided a phone number

c7 <- ggplot(gym_churn, aes(x = factor(Group_visits))) +
  geom_bar()                        #plot for if they visit as group

c8 <- ggplot(gym_churn, aes(x = factor(Contract_period))) +
  geom_bar()                        #plot for contract period length

c9 <- ggplot(gym_churn, aes(x = factor(Month_to_end_contract))) +
  geom_bar()                        #plot for remaining time on contract

c1 + c2 + c3 + c4 + c5 + c6 + c7 + c8 + c9 #show the plots together

# Make a table to show the values in the barcharts and the percentage split for binary variables
# Select categorical variables 
factor_vars <- c("Churn", "gender", "Near_Location",
                 "Partner", "Promo_friends", "Phone",
                 "Group_visits")

# Create frequency table
frequency_table <- gym_churn %>%
  select(all_of(factor_vars)) %>%
  mutate(across(everything(), as.character)) %>%
  pivot_longer(
    everything(),
    names_to = "Variable",
    values_to = "Category"
  ) %>%
  count(Variable, Category) %>%
  group_by(Variable) %>%
  mutate(Percentage = round(100 * n / sum(n), 2)) %>%
  ungroup()

# Display table
print(frequency_table, n = Inf)

# Show the count for factors that have more than two outcomes
gym_churn %>%
  count(Contract_period) %>%
  mutate(Percentage = round(n / sum(n) * 100, 2))

gym_churn %>%
  count(Month_to_end_contract) %>%
  mutate(Percentage = round(n / sum(n) * 100, 2))

# There are more people in the dataset that didnt churn than did churn with 73.5% of people
# not churning and 26.5 churning. This is enough to be able to be able to predict whether 
# someone will churn or not as that means we have over 1000 people that churned.
# There is a close split between male and female with 51% male.
# There are a lot more people that are close to the location than are far with 84.5% close
# There is a pretty even split of people that have a partner at the gym vs dont with 48.7 
# having a partner. 
# Quite a lot of people had a friend refer them with 30.8% being referred. 
# Most people provided their phone number with 90.4 giving it.
# There were 41.2% people that had visited as a group.
# Interesting the month to the end of contract had the highest frequencies at the lengths of
# the contract periods (55% cancelling in the 1 month to the end of contract, 16% cancelling 6
# months to end of contract and 13% cancelling 12 months to end of contract)

## Bivariate Analysis ##

# Compare medal with all the other variables and numeric variables with each other
# (Numeric predictors vs medal do boxplot)
# (Categorical predictors vs medal do a bar chart)
# (Numeric with numeric do scatter plot)

# Numeric predictors vs Churn (boxplots)

bc1 <- ggplot(gym_churn, aes(x = factor(Churn), y = Age)) +
  geom_boxplot()

bc2 <- ggplot(gym_churn, aes(x = factor(Churn), y = Avg_additional_charges_total)) +
  geom_boxplot()

bc3 <- ggplot(gym_churn, aes(x = factor(Churn), y = Lifetime)) +
  geom_boxplot()

bc4 <- ggplot(gym_churn, aes(x = factor(Churn), y = Avg_class_frequency_total)) +
  geom_boxplot()

bc5 <- ggplot(gym_churn, aes(x = factor(Churn), y = Avg_class_frequency_current_month)) +
  geom_boxplot()

# Show plots together
(bc1 + bc2 + bc3) / (bc4 + bc5)

# Show the median values in a table
gym_churn %>%
  group_by(Churn) %>%
  summarise(
    Age = median(Age),
    Additional_charges = median(Avg_additional_charges_total),
    Lifetime = median(Lifetime),
    Class_frequency = median(Avg_class_frequency_total),
    Current_month_frequency = median(Avg_class_frequency_current_month)
  )

# Show the interquartile range in a table
gym_churn %>%
  group_by(Churn) %>%
  summarise(
    Age = IQR(Age),
    Additional_charges = IQR(Avg_additional_charges_total),
    Lifetime = IQR(Lifetime),
    Class_frequency = IQR(Avg_class_frequency_total),
    Current_month_frequency = IQR(Avg_class_frequency_current_month)
  )

# There is a higher churn ran for people that are younger with a median of 30 not churning
# and a median of 27 churning. However there is a similar spread with both having an interquartile
# range of 4.
# People that churned had a lower additional charges with 104 compared to 150 for people 
# that haven't churned.
# The people that churned have a very low lifetime of a median of 1 compared to 4 of people
# that haven't churned
# For both avg class frequencies there was a higher frequency for people that didn't churn
# with median of just over 2 compared to 1.49 and 0.979.

# Categorical predictors vs Churn (bar charts)

bp1 <- ggplot(gym_churn, aes(x = factor(gender), fill = factor(Churn))) +
  geom_bar(position = "fill")

bp2 <- ggplot(gym_churn, aes(x = factor(Near_Location), fill = factor(Churn))) +
  geom_bar(position = "fill")

bp3 <- ggplot(gym_churn, aes(x = factor(Partner), fill = factor(Churn))) +
  geom_bar(position = "fill")

bp4 <- ggplot(gym_churn, aes(x = factor(Promo_friends), fill = factor(Churn))) +
  geom_bar(position = "fill")

bp5 <- ggplot(gym_churn, aes(x = factor(Phone), fill = factor(Churn))) +
  geom_bar(position = "fill")

bp6 <- ggplot(gym_churn, aes(x = factor(Group_visits), fill = factor(Churn))) +
  geom_bar(position = "fill")

bp7 <- ggplot(gym_churn, aes(x = factor(Contract_period), fill = factor(Churn))) +
  geom_bar(position = "fill")

bp8 <- ggplot(gym_churn, aes(x = factor(Month_to_end_contract), fill = factor(Churn))) +
  geom_bar(position = "fill")

# Show plots together
(bp1 + bp2 + bp3 + bp4) / (bp5 + bp6 + bp7 + bp8)

# Make a table to show the percentages
percentage_table <- gym_churn %>%
  pivot_longer(
    cols = c(gender, Near_Location, Partner, Promo_friends,
             Phone, Group_visits, Contract_period,
             Month_to_end_contract),
    names_to = "Variable",
    values_to = "Category",
    values_transform = list(Category = as.character)
  ) %>%
  group_by(Variable, Category, Churn) %>%
  summarise(Count = n(), .groups = "drop") %>%
  group_by(Variable, Category) %>%
  mutate(Percentage = round(Count / sum(Count) * 100, 2)) %>%
  ungroup()

print(percentage_table, n=54)

# The churn split for women and men is almost equal with 73.5% of women not churning
# and 73.4% of men not churning.
# There were 75.9% of people that were close that didnt churn compared to 60.3%
# for people that were far.
# 19.4% of people that had a partner churned vs 33.3% for people without a partner.
# 15.8% of people that were referred by a friend churned vs 31.3% for people that
# weren't referred.
# Providing vs not providing a phone number didnt have much difference with 27% churning
# for both.
# 17% of people that had done a group visit churned vs 33% for those that didn't.
# Having a longer contract period had a lower percentage churn with 42%, 13% and 2%
# for 1, 6 and 12 months respectively.
# Finally month to end of contract had noticeably higher churn percent for 1 month of
# 42% compared to the next largest percentage of 15% for 5th month.

# Numerical predictors vs numerical predictors (scatterplots)
ggpairs(
  gym_churn[, c(
    "Age",
    "Avg_additional_charges_total",
    "Lifetime",
    "Avg_class_frequency_total",
    "Avg_class_frequency_current_month"
  )]
)
# As average class frequency total and average class frequency current month have a high correlation of 0.953
# this is multicollinearity and would impact the logistic regression model so as I am trying to predict whether
# clients will leave the gym I want to know before the month they leave so current month is not as important as
# I wouldn't have that information yet so when I do logistic regression I will leave out the current month.
# Other variables don't have a high correlation so aren't a problem.


# Following the exploratory data analysis (EDA), the gym churn dataset was considered suitable for classification modelling.
# Four classification methods will be investigated:
# 1. Logistic Regression (GLM)
# 2. Support Vector Machine (SVM)
# 3. Random Forest
# 4. Deep Learning (Neural Network)
# The mathematical foundations, assumptions, advantages and limitations of each method will be explored. 
# The models will then be evaluated and compared to investigate the extent to which more complex machine learning methods
# improve the prediction of gym membership churn compared with traditional logistic regression.

# One issue with using the data to predict if someone will churn or not is when the
# data was taken because if I use lifetime and 

############### PREPARE DATA ################

# Make a copy of the original dataset
gym_data <- gym_churn

# Ensure Churn is a factor
# Set Churn as the outcome being predicted
gym_data$Churn <- factor(
  gym_data$Churn,
  levels = c(0, 1),
  labels = c("NoChurn", "Churn")
)

# Check factor levels
levels(gym_data$Churn)

# Check response balance
table(gym_data$Churn)

prop.table(table(gym_data$Churn)) * 100

# Check missing values
colSums(is.na(gym_data))


############### TRAIN/TEST SPLIT ################

# Set seed for reproducibility
set.seed(1)

# Stratified 80/20 split
train_index <- createDataPartition(
  gym_data$Churn,
  p = 0.8,
  list = FALSE
)

# Create training and testing datasets
train_data <- gym_data[train_index, ]

test_data <- gym_data[-train_index, ]

# Check dataset sizes
nrow(train_data)
nrow(test_data)

# Check class proportions
prop.table(table(train_data$Churn)) * 100

prop.table(table(test_data$Churn)) * 100


############### LOGISTIC REGRESSION ################

# Define predictors
# Exclude Lifetime and Avg_class_frequency_current_month
model_formula <- Churn ~
  gender +
  Near_Location +
  Partner +
  Promo_friends +
  Phone +
  Contract_period +
  Group_visits +
  Age +
  Avg_additional_charges_total +
  Month_to_end_contract +
  Avg_class_frequency_total

# Fit logistic regression using training data
full <- glm(
  model_formula,
  data = train_data,
  family = binomial
)

# Create coefficient table
coef_table <- data.frame(
  Variable = rownames(summary(full)$coefficients),
  Estimate = round(coef(full), 3),
  Odds_Ratio = round(exp(coef(full)), 3),
  CI_Lower = round(exp(confint.default(full))[, 1], 3),
  CI_Upper = round(exp(confint.default(full))[, 2], 3),
  P_Value = signif(summary(full)$coefficients[, 4], 3)
)

rownames(coef_table) <- NULL

# Display table in Plots tab
grid.table(coef_table)

# Examine model coefficients
summary(full)
# This gives 8 significant variables with age, additional charges and average class
# frequency being the most significant with p values of 2e-16 .
# Group visits, Promotional referrals, Near location, Partner and Contract period are also significant 
# Gender, phone and month to end contract were not significant.

# Calculate odds ratios
exp(coef(full))
# The odds ratio for Age was 0.707, indicating that each additional year of age
# was associated with a 29.34% reduction in the odds of gym membership churn, 
# while keeping other predictors constant.
# For every one-unit increase in average additional charges, the odds of a gym 
# member churning decrease by approximately 0.52%, holding all other variables constant.
# This is very small but the range for 552 so Although 0.52% seems small, 
# the effect becomes more noticeable over larger increases.
# The coefficient for average class frequency was negative (-0.7153), corresponding 
# to an odds ratio of 0.489. This indicates that each additional class attended per week
# is associated with a 51.10% decrease in the odds of gym membership churn, 
# holding all other variables constant.
# Members who participate in group visits have approximately 45.52% lower odds of
# churning compared with those who do not, holding other variables constant.
# Members who joined through a friend's promotion have approximately 31.95% lower 
# odds of churning than those who did not.
# For every additional month of contract duration, the odds of churning decrease by 
# approximately 24.09%. This suggests that members with longer contracts are less likely to churn.
# Members who live or work near the gym have approximately 25.85% lower odds of churning than those who do not.
# This suggests that convenience and accessibility may influence membership retention.

# Calculate 95% confidence intervals for odds ratios
exp(confint.default(full))
# The 95% confidence intervals further supported the statistical significance of several predictors.
# Age (95% CI: 0.680–0.734), average class frequency (95% CI: 0.433–0.552), and group visits
# (95% CI: 0.437–0.680) all had confidence intervals entirely below 1, indicating statistically 
# significant negative associations with churn. Conversely, gender (95% CI: 0.842–1.266), phone (95% CI: 0.627–1.257),
# and months until contract expiration (95% CI: 0.800–1.190) had confidence intervals containing 1,
# suggesting insufficient evidence of an association with churn after controlling for other variables.

############### LOGISTIC REGRESSION PREDICTIONS ################

# Predict probability of churn on test data
log_probs <- predict(
  full,
  newdata = test_data,
  type = "response"
)

# Convert probabilities into classifications
# Probability >= 0.5 predicts Churn
log_predictions <- factor(
  ifelse(log_probs >= 0.5, "Churn", "NoChurn"),
  levels = c("NoChurn", "Churn")
)

############### LOGISTIC REGRESSION CV ################

# Create a copy of training data for cross-validation
cv_data <- train_data

# Set Churn as the first factor level for caret
cv_data$Churn <- factor(
  cv_data$Churn,
  levels = c("Churn", "NoChurn")
)

# Define 10-fold cross-validation
ctrl <- trainControl(
  method = "cv",
  number = 10,
  classProbs = TRUE,
  summaryFunction = twoClassSummary,
  savePredictions = "final"
)

# Set seed for reproducibility
set.seed(1)

# Perform cross-validation
log_cv <- train(
  model_formula,
  data = cv_data,
  method = "glm",
  family = binomial,
  metric = "ROC",
  trControl = ctrl
)

# Display cross-validation results
log_cv

log_cv$results

# Save performance metrics
log_cv_auc <- log_cv$results$ROC

log_cv_sens <- log_cv$results$Sens

log_cv_spec <- log_cv$results$Spec

# Print results
log_cv_auc
log_cv_sens
log_cv_spec

# To assess the logistic regression model's predictive performance, 10-fold
# cross-validation was conducted on the training dataset containing 3,201 observations.
# The model achieved a mean ROC-AUC of 0.887 (SD = 0.016), indicating good 
# discriminatory ability between members who churned and those who remained.
# Sensitivity was 60.54%, suggesting that the model correctly identified approximately
# 61% of churners but failed to identify approximately 39%. In contrast, specificity was 90.94%, 
# indicating that the model was substantially more effective at identifying members 
# who did not churn. This represents a limitation, as the primary objective is to 
# identify customers at risk of leaving. Nevertheless, the relatively low standard 
# deviations suggest that model performance was consistent across the cross-validation folds.


############### LOGISTIC REGRESSION EVALUATION ################

# Confusion matrix
log_cm <- confusionMatrix(
  log_predictions,
  test_data$Churn,
  positive = "Churn"
)

# Display confusion matrix and performance metrics
log_cm

# Extract accuracy
log_accuracy <- log_cm$overall["Accuracy"]

# Extract sensitivity
log_sensitivity <- log_cm$byClass["Sensitivity"]

# Extract specificity
log_specificity <- log_cm$byClass["Specificity"]

# Extract precision
log_precision <- log_cm$byClass["Precision"]

# Extract F1 score
log_f1 <- log_cm$byClass["F1"]

# Display results
log_accuracy
log_sensitivity
log_specificity
log_precision
log_f1


# Logistic Regression Model Evaluation
# The logistic regression model was evaluated using an independent test dataset containing 799 observations. The model achieved an accuracy of 83.98%, exceeding the no-information rate of 73.47%, indicating an improvement over simply predicting the majority class.
# The model achieved a sensitivity of 64.15%, correctly identifying 136 of the 212 customers who churned. However, 76 churners were incorrectly classified as non-churners, highlighting a limitation in identifying customers at risk of leaving.
# In contrast, specificity was 91.14%, indicating that the model was considerably more effective at identifying customers who remained at the gym. Precision was 72.34%, while the F1 score was 0.680, reflecting a reasonable balance between precision and sensitivity.
# The test-set sensitivity and specificity were also consistent with the 10-fold cross-validation results of 60.54% and 90.94%, respectively. This suggests relatively stable predictive performance across the training and test datasets.
# Overall, the logistic regression model demonstrated good classification performance. However, its lower sensitivity indicates that improvements may be needed to identify a greater proportion of customers at risk of churning.


############### ROC CURVE AND AUC ################

# Calculate ROC curve
log_roc <- roc(
  response = test_data$Churn,
  predictor = log_probs,
  levels = c("NoChurn", "Churn"),
  direction = "<"
)

# Calculate AUC
log_auc <- as.numeric(auc(log_roc))

log_auc

# Plot ROC curve
plot(
  log_roc,
  main = "Logistic Regression ROC Curve",
  col = "blue",
  lwd = 2
)
#  The logistic regression model achieved a test ROC-AUC of 0.8975, indicating good discriminatory ability between customers who churned and those who remained. This was consistent with the 10-fold cross-validation ROC-AUC of 0.8867, suggesting that the model generalised reasonably well to unseen data.
# Despite this strong discriminatory performance, the model achieved a sensitivity of only 64.15% at the 0.5 classification threshold, meaning that approximately 35.85% of churners were incorrectly classified as non-churners.
# Therefore, although the model effectively distinguishes between customers with different churn risks, its ability to identify actual churners at the chosen threshold remains a limitation.


############### MODEL PERFORMANCE SUMMARY ################

# Create a table of performance metrics
log_results <- data.frame(
  Model = "Logistic Regression",
  Accuracy = as.numeric(log_accuracy),
  Sensitivity = as.numeric(log_sensitivity),
  Specificity = as.numeric(log_specificity),
  Precision = as.numeric(log_precision),
  F1 = as.numeric(log_f1),
  AUC = log_auc
)

# Display results
log_results

# The logistic regression demonstrates good overall predictive performance, particularly as the ROC-AUC is 0.8975.
# However, its sensitivity of 64.15% indicates that approximately 35.85% of actual churners were missed.
# This is an important limitation because my objective is to identify gym members at risk of leaving.

############### SVM ################

# Ensure Churn is the positive class
cv_data$Churn <- factor(
  cv_data$Churn,
  levels = c("Churn", "NoChurn")
)

# Set seed for reproducibility
set.seed(1)

# Fit radial SVM
svm_cv <- train(
  model_formula,
  data = cv_data,
  method = "svmRadial",
  metric = "ROC",
  trControl = ctrl,
  preProcess = c("center", "scale"),
  tuneLength = 5
)

# Display SVM model
svm_cv

# Show cross-validation results
svm_cv$results

# Identify best tuning parameters
svm_cv$bestTune

# Find best AUC
best_svm <- which.max(svm_cv$results$ROC)

# Save metrics
svm_auc <- svm_cv$results$ROC[best_svm]
svm_sens <- svm_cv$results$Sens[best_svm]
svm_spec <- svm_cv$results$Spec[best_svm]

# Display results
svm_auc
svm_sens
svm_spec

# A support vector machine (SVM) with a radial basis function kernel was fitted using 10-fold cross-validation. Predictor variables were centred and scaled to ensure that differences in measurement scales did not disproportionately influence the model.
# Five values of the regularisation parameter C were evaluated, with C = 0.25 producing the highest mean ROC-AUC of 0.8842. The kernel parameter sigma was held constant at 0.0691.
# The model achieved a sensitivity of 58.31% and specificity of 91.96%, indicating that it was considerably more effective at identifying customers who remained at the gym than those who churned.
# Compared with logistic regression, which achieved a cross-validated ROC-AUC of 0.8867 and sensitivity of 60.54%, the SVM demonstrated slightly lower discriminatory ability and churn detection sensitivity.
# However, the differences were relatively small, suggesting that both models performed similarly during cross-validation.

############### COMPARE LOGISTIC REGRESSION AND SVM MODELS ################

results_table <- data.frame(
  Model = c("Logistic Regression", "SVM"),
  
  AUC = c(
    log_cv_auc,
    svm_auc
  ),
  
  Sensitivity = c(
    log_cv_sens,
    svm_sens
  ),
  
  Specificity = c(
    log_cv_spec,
    svm_spec
  )
)

results_table[-1] <- round(
  results_table[-1],
  3
)

print(results_table)

# Both Logistic Regression and SVM demonstrated good predictive performance,
# achieving AUC values of 0.897 and 0.884, respectively. Logistic Regression performed slightly better overall, 
# with a higher AUC and sensitivity (61.5% compared with 58.3%). This suggests that Logistic Regression
# is more effective at identifying customers who are likely to churn. However, SVM achieved marginally
# higher specificity (92.0% compared with 91.4%), indicating that it was slightly better at correctly 
# identifying customers who remain members.
# Both models demonstrated considerably higher specificity than sensitivity, suggesting that they 
# were more effective at identifying customers who remain members than those who churn. This is an important
# limitation, as the primary objective is to identify customers at risk of cancelling their memberships so 
# that preventative measures can be implemented. Overall, Logistic Regression appears to be the preferable model,
# although the differences in performance are relatively small.


############### CONFUSION MATRICES ################

# Make sure the classes are the right way around
log_pred <- factor(log_pred, levels = levels(test_data$Churn))
svm_pred <- factor(svm_pred, levels = levels(test_data$Churn))

# Logistic regression predictions
log_pred <- predict(
  log_cv,
  newdata = test_data
)

# SVM predictions
svm_pred <- predict(
  svm_cv,
  newdata = test_data
)

# Logistic regression confusion matrix
log_cm <- confusionMatrix(
  log_pred,
  test_data$Churn,
  positive = "Churn"
)

# SVM confusion matrix
svm_cm <- confusionMatrix(
  svm_pred,
  test_data$Churn,
  positive = "Churn"
)

# Display confusion matrices
log_cm
svm_cm

############### ROC CURVES ################

# Logistic regression probabilities
log_prob <- predict(
  log_cv,
  newdata = test_data,
  type = "prob"
)[, "Churn"]

# SVM probabilities
svm_prob <- predict(
  svm_cv,
  newdata = test_data,
  type = "prob"
)[, "Churn"]

# Calculate ROC curves
log_roc <- roc(
  test_data$Churn,
  log_prob,
  levels = c("NoChurn", "Churn"),
  direction = "<"
)

svm_roc <- roc(
  test_data$Churn,
  svm_prob,
  levels = c("NoChurn", "Churn"),
  direction = "<"
)

# Plot logistic regression ROC
plot(
  log_roc,
  col = "blue",
  lwd = 2,
  main = "ROC Curves for Gym Churn Prediction"
)

# Add SVM ROC
plot(
  svm_roc,
  col = "red",
  lwd = 2,
  add = TRUE
)

# Add random classifier line
abline(0, 1, lty = 2)

# Add legend
legend(
  "bottomright",
  legend = c("Logistic Regression", "SVM"),
  col = c("blue", "red"),
  lwd = 2
)

# Print test AUC
auc(log_roc)
auc(svm_roc)

# Area under curve is similar so 0.8975 for logistic regression and 0.8923 for SVM
# This means that they had a similar predictive performance.

############### FINAL MODEL COMPARISON ################

comparison <- data.frame(
  Model = c("Logistic Regression", "SVM"),
  
  CV_AUC = c(
    log_cv_auc,
    svm_auc
  ),
  
  Test_AUC = c(
    as.numeric(auc(log_roc)),
    as.numeric(auc(svm_roc))
  ),
  
  Test_Accuracy = c(
    log_cm$overall["Accuracy"],
    svm_cm$overall["Accuracy"]
  ),
  
  Test_Sensitivity = c(
    log_cm$byClass["Sensitivity"],
    svm_cm$byClass["Sensitivity"]
  ),
  
  Test_Specificity = c(
    log_cm$byClass["Specificity"],
    svm_cm$byClass["Specificity"]
  )
)

comparison[-1] <- round(
  comparison[-1],
  3
)

print(comparison)

# Create a new plot page
grid.newpage()

grid.table(
  comparison,
  rows = NULL,
  theme = ttheme_minimal(
    base_size = 11,
    colhead = list(
      fg_params = list(fontface = "bold")
    )
  )
)
# Shows what was previously discussed and can be used in report to show all results together

############################ Random Forest #############################################

set.seed(1)

rf_model <- randomForest(
  Churn ~ . - Lifetime - Avg_class_frequency_current_month,
  data = train_data,
  mtry = 3,
  importance = TRUE
)

# View model
print(rf_model)

# Predict on test set
rf_predictions <- predict(
  rf_model,
  newdata = test_data,
  type = "class"
)

# Confusion matrix
rf_confusion <- confusionMatrix(
  rf_predictions,
  test_data$Churn,
  positive = "Churn"
)

rf_confusion

# Predict probabilities
rf_probabilities <- predict(
  rf_model,
  newdata = test_data,
  type = "prob"
)[, "Churn"]

# ROC curve
rf_roc <- roc(
  response = test_data$Churn,
  predictor = rf_probabilities,
  levels = c("NoChurn", "Churn"),
  direction = "<"
)

# AUC
auc(rf_roc)

# Plot ROC curve
plot(rf_roc, main = "Random Forest ROC Curve")

# Variable importance (as in textbook)
importance(rf_model)

varImpPlot(rf_model)

# Model evaluation
rf_confusion$overall["Accuracy"]
rf_confusion$byClass["Sensitivity"]
rf_confusion$byClass["Specificity"]
as.numeric(auc(rf_roc))

# Didn't have time to further explore this and also my report was 
# already too long so focused on neural network

keras3::install_keras()

######################## Neural Network ########################

# Remove predictors we decided to exclude
train_dl <- subset(
  train_data,
  select = -c(Lifetime, Avg_class_frequency_current_month)
)

test_dl <- subset(
  test_data,
  select = -c(Lifetime, Avg_class_frequency_current_month)
)

# Ensure 1 is churn and 0 is nochurn
y_train <- ifelse(train_dl$Churn == "Churn", 1, 0)
y_test <- ifelse(test_dl$Churn == "Churn", 1, 0)

# Remove outcome from predictors
train_dl$Churn <- NULL
test_dl$Churn <- NULL

# Convert categorical predictors into numeric dummy variables
dummy_model <- dummyVars(
  ~ .,
  data = train_dl,
  fullRank = TRUE
)

x_train <- predict(dummy_model, newdata = train_dl)
x_test <- predict(dummy_model, newdata = test_dl)

# Standardise using training data only
preprocess_model <- preProcess(
  x_train,
  method = c("center", "scale")
)

x_train <- predict(preprocess_model, x_train)
x_test <- predict(preprocess_model, x_test)

# Convert to matrices
x_train <- as.matrix(x_train)
x_test <- as.matrix(x_test)

set.seed(1)
keras3::set_random_seed(1)

# Create neural network
dl_model <- keras_model_sequential() |>
  layer_dense(
    units = 16,
    activation = "relu",
    input_shape = ncol(x_train)
  ) |>
  layer_dense(
    units = 8,
    activation = "relu"
  ) |>
  layer_dense(
    units = 1,
    activation = "sigmoid"
  )

# Compile neural network using SGD
dl_model |> compile(
  optimizer = optimizer_sgd(learning_rate = 0.01),
  loss = "binary_crossentropy",
  metrics = c("accuracy")
)

# Train neural network
set.seed(1)
keras3::set_random_seed(1)

history <- dl_model |> fit(
  x_train,
  y_train,
  epochs = 50,
  batch_size = 1,
  validation_split = 0.2,
  shuffle = TRUE,
  verbose = 1
)

# Visualise neural network architecture
grViz("
digraph neural_network {

  graph [rankdir = LR]

  node [shape = box, style = filled, fillcolor = lightblue]

  Input [label = 'Input Layer\nPredictors']
  Hidden1 [label = 'Hidden Layer 1\n16 neurons\nReLU']
  Hidden2 [label = 'Hidden Layer 2\n8 neurons\nReLU']
  Output [label = 'Output Layer\n1 neuron\nSigmoid']

  Input -> Hidden1
  Hidden1 -> Hidden2
  Hidden2 -> Output
}
")

# Plot training and validation performance
plot(history)
plot(history)

# The neural network demonstrated evidence of overfitting during training. 
# Although training accuracy increased to approximately 84%, validation accuracy
# remained relatively stable before declining slightly to approximately 83%. 
# Also, training loss consistently decreased, while validation loss gradually
# increased throughout training. This suggests that the model was increasingly fitting
# the training data without improving its ability to generalise to unseen observations.
# Early stopping or regularisation could potentially reduce overfitting and improve generalisation.

dl_probabilities <- as.numeric(
  predict(dl_model, x_test)
)

dl_predictions <- ifelse(
  dl_probabilities >= 0.5,
  1,
  0
)

dl_predictions <- factor(
  dl_predictions,
  levels = c(0, 1)
)

dl_confusion <- confusionMatrix(
  dl_predictions,
  factor(y_test, levels = c(0, 1)),
  positive = "1"
)

dl_confusion

# Accuracy
dl_confusion$overall["Accuracy"]

# Sensitivity
dl_confusion$byClass["Sensitivity"]

# Specificity
dl_confusion$byClass["Specificity"]

dl_roc <- roc(
  response = y_test,
  predictor = dl_probabilities,
  levels = c(0, 1),
  direction = "<"
)

auc(dl_roc)

plot(
  dl_roc,
  main = "Deep Learning ROC Curve"
)

dl_results <- data.frame(
  Model = "Deep Learning",
  Accuracy = as.numeric(
    dl_confusion$overall["Accuracy"]
  ),
  Sensitivity = as.numeric(
    dl_confusion$byClass["Sensitivity"]
  ),
  Specificity = as.numeric(
    dl_confusion$byClass["Specificity"]
  ),
  AUC = as.numeric(auc(dl_roc))
)

dl_results

################## Logistic Regression and Neural Network Comparison ##############

results_table <- data.frame(
  Model = c("Logistic Regression", "Deep Learning"),
  

  AUC = c(
    as.numeric(auc(log_roc)),
    as.numeric(auc(dl_roc))
  ),
  
  Sensitivity = c(
    log_cm$byClass["Sensitivity"],
    dl_confusion$byClass["Sensitivity"]
  ),
  
  Specificity = c(
    log_cm$byClass["Specificity"],
    dl_confusion$byClass["Specificity"]
  )
)

results_table[-1] <- round(
  results_table[-1],
  3
)

print(results_table)


############### CONFUSION MATRICES ################

# Logistic regression predictions
log_pred <- factor(
  log_pred,
  levels = levels(test_data$Churn)
)

# Logistic regression confusion matrix
log_cm <- confusionMatrix(
  log_pred,
  test_data$Churn,
  positive = "Churn"
)

# Deep learning confusion matrix
dl_confusion <- confusionMatrix(
  dl_predictions,
  factor(y_test, levels = c(0, 1)),
  positive = "1"
)

# Display confusion matrices
log_cm
dl_confusion


############### ROC CURVES ################

# Logistic regression probabilities
log_prob <- predict(
  log_cv,
  newdata = test_data,
  type = "prob"
)[, "Churn"]

# Deep learning probabilities
dl_probabilities <- as.numeric(
  predict(dl_model, x_test)
)

# Calculate logistic regression ROC
log_roc <- roc(
  test_data$Churn,
  log_prob,
  levels = c("NoChurn", "Churn"),
  direction = "<"
)

# Calculate deep learning ROC
dl_roc <- roc(
  y_test,
  dl_probabilities,
  levels = c(0, 1),
  direction = "<"
)

# Plot logistic regression ROC
plot(
  log_roc,
  col = "blue",
  lwd = 2,
  main = "ROC Curves for Gym Churn Prediction"
)

# Add deep learning ROC
plot(
  dl_roc,
  col = "purple",
  lwd = 2,
  add = TRUE
)

# Add random classifier line
abline(0, 1, lty = 2)

# Add legend
legend(
  "bottomright",
  legend = c("Logistic Regression", "Deep Learning"),
  col = c("blue", "purple"),
  lwd = 2
)

# Print test AUC
auc(log_roc)
auc(dl_roc)
# Area under the curve is 0.8975 for logistic regression and 


############### FINAL MODEL COMPARISON ################

comparison <- data.frame(
  Model = c("Logistic Regression", "Deep Learning"),
  
  CV_AUC = c(
    log_cv_auc,
    NA
  ),
  
  Test_AUC = c(
    as.numeric(auc(log_roc)),
    as.numeric(auc(dl_roc))
  ),
  
  Test_Accuracy = c(
    log_cm$overall["Accuracy"],
    dl_confusion$overall["Accuracy"]
  ),
  
  Test_Sensitivity = c(
    log_cm$byClass["Sensitivity"],
    dl_confusion$byClass["Sensitivity"]
  ),
  
  Test_Specificity = c(
    log_cm$byClass["Specificity"],
    dl_confusion$byClass["Specificity"]
  )
)

comparison[-1] <- round(
  comparison[-1],
  3
)

print(comparison)


############### DISPLAY COMPARISON TABLE IN PLOTS ################

library(grid)
library(gridExtra)

# Create a new plot page
grid.newpage()

grid.table(
  comparison,
  rows = NULL,
  theme = ttheme_minimal(
    base_size = 11,
    colhead = list(
      fg_params = list(fontface = "bold")
    )
  )
)

# Reproducibility information
sessionInfo()

# R version 4.6.1 (2026-06-24)
# Platform: aarch64-apple-darwin23
# Running under: macOS Sequoia 15.6

# Matrix products: default
# BLAS:   /System/Library/Frameworks/Accelerate.framework/Versions/A/Frameworks/vecLib.framework/Versions/A/libBLAS.dylib 
# LAPACK: /Library/Frameworks/R.framework/Versions/4.6/Resources/lib/libRlapack.dylib;  LAPACK version 3.12.1

# locale:
#  [1] en_US.UTF-8/en_US.UTF-8/en_US.UTF-8/C/en_US.UTF-8/en_US.UTF-8

# time zone: Europe/London
# tzcode source: internal

# attached base packages:
#  [1] grid      stats     graphics  grDevices utils     datasets  methods   base     

# other attached packages:
#  [1] DiagrammeR_1.0.12       gridExtra_2.3.1         pROC_1.19.1             ResourceSelection_0.3-6
# [5] keras3_1.5.1            randomForest_4.7-1.2    caret_7.0-1             lattice_0.23-1         
# [9] GGally_2.4.0            tidyr_1.3.2             patchwork_1.3.2         ggplot2_4.0.3          
# [13] dplyr_1.2.1             SmartEDA_0.3.10         pdftools_3.9.1         

# loaded via a namespace (and not attached):
#  [1] tidyselect_1.2.1         timeDate_4052.112        farver_2.1.2            
# [4] tensorflow_2.20.0        S7_1.0.1                 fastmap_1.2.0           
# [7] digest_0.6.39            rpart_4.1.27             timechange_0.4.0        
#[10] lifecycle_1.0.5          qpdf_1.4.1               survival_3.8-12         
# [13] ISLR_1.4                 magrittr_2.0.5           kernlab_0.9-33          
# [16] compiler_4.6.1           rlang_1.3.0              tools_4.6.1             
# [19] data.table_1.18.6.1      knitr_1.52               htmlwidgets_1.6.4       
# [22] askpass_1.2.1            reticulate_1.48.0        plyr_1.8.9              
# [25] RColorBrewer_1.1-3       registry_0.5-1           withr_3.0.3             
# [28] purrr_1.2.2              numDeriv_2016.8-1.1      nnet_7.3-21             
# [31] stats4_4.6.1             future_1.82.0            globals_0.20.0          
# [34] scales_1.4.0             iterators_1.0.14         MASS_7.3-66             
# [37] zeallot_0.2.0            cli_3.6.6                rmarkdown_2.32          
# [40] generics_0.1.4           otel_0.3.0               rstudioapi_0.19.0       
# [43] future.apply_1.21.0      reshape2_1.4.5           visNetwork_2.1.4        
# [46] sampling_2.11            tfruns_1.5.4             stringr_1.6.0           
# [49] splines_4.6.1            parallel_4.6.1           base64enc_0.1-6         
# [52] vctrs_0.7.3              hardhat_1.4.3            Matrix_1.7-6            
# [55] jsonlite_2.0.0           slam_0.1-57              ROI.plugin.lpsolve_1.0-3
# [58] listenv_1.1.0            foreach_1.5.2            gower_1.0.2             
# [61] recipes_1.4.0            glue_1.8.1               ROI_1.0-2               
# [64] parallelly_1.50.0        ggstats_0.14.0           codetools_0.2-20        
# [67] lubridate_1.9.5          stringi_1.8.9            gtable_0.3.6            
# [70] tibble_3.3.1             pillar_1.11.1            htmltools_0.5.9         
# [73] ipred_0.9-16             lava_1.10                R6_2.6.1                
# [76] lpSolve_5.6.23           evaluate_1.0.5           lpSolveAPI_5.5.2.0-17.15
# [79] png_0.1-9                backports_1.5.1          detectseparation_0.4.0  
# [82] class_7.3-24             Rcpp_1.1.2               dotty_0.1.0             
# [85] nlme_3.1-172             prodlim_2026.03.11       checkmate_2.3.4         
# [88] xfun_0.62                whisker_0.4.1            ModelMetrics_1.2.2.2    
# [91] pkgconfig_2.0.3         

