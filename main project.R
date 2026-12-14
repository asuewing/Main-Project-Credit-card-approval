install.packages("")

library(pdftools)
library(SmartEDA)
library(dplyr)
library(ggplot2)
library(patchwork)
library(tidyr)
library(GGally)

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
ExpData(data=medals,type=1)
ExpData(data=medals,type=2)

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

#Check an overview of the data to check the variable type and initial first few rows
str(gym_churn)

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
  geom_histogram()                     #plot average additional charges spent

h3 <- ggplot(gym_churn, aes(x = Lifetime)) +
  geom_histogram(binwidth = 1)                     #plot lifetime

h4 <- ggplot(gym_churn, aes(x = Avg_class_frequency_total)) +
  geom_histogram()                     #plot average class frequency

h5 <- ggplot(gym_churn, aes(x = Avg_class_frequency_current_month)) +
  geom_histogram()                     #plot average frequency of the current month

b1 + b2 + b3 + b4 + b5 #show boxplots side by side
h1 + h2 + h3 + h4 + h5 #show histograms side by side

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

# 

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
# I wouldn't have that information yet so when I do logistic regression I will leave out the current month

# Mean values for customers who churned vs stayed
aggregate(
  cbind(Age, Avg_additional_charges_total,
        Lifetime, Avg_class_frequency_total,
        Avg_class_frequency_current_month) ~ Churn,
  data = gym_churn,
  FUN = mean
)

# Percentage of customers who churned by contract period
prop.table(
  table(gym_churn$Contract_period, gym_churn$Churn),
  margin = 1
) * 100

########## Logistic Regression #######################

glm(Churn~. -Avg_class_frequency_current_month
            -Lifetime,
    data=gym_churn, family=binomial)



