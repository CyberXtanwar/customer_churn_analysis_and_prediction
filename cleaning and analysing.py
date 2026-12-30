########### importing data
import pandas as pd
df= pd.read_csv(r"D:\Tarun\data practice\data analysis project 3\WA_Fn-UseC_-Telco-Customer-Churn.csv")

################ understanding the data

shape = df.shape
# print(df.head())
# print(df.describe())
# information = df.info()

## checking missing & duplicated data

missing_value =df.isna().sum()   ### no missing 
dups = df.duplicated().sum()     ### no dups
# print(missing_value,dups)

## 11 nan values in total charges filled with 0 , bc tenure is 0 month , & total_charge = tenure*monthly charge

# print(df[df['TotalCharges'].isna()][['customerID', 'tenure', 'MonthlyCharges', 'TotalCharges']])
# print(df[df['TotalCharges'].isna()]['tenure'].value_counts())
df['TotalCharges'] = df['TotalCharges'].fillna(0)

### converting the dtype

df["TotalCharges"]= pd.to_numeric(df["TotalCharges"],errors="coerce")
# df.info()

### checking for incons

# print(df["gender"].unique())
# print(df["PaymentMethod"].unique())
# print(df["MonthlyCharges"].unique())
# print(df["TotalCharges"].unique())
# print(df["Churn"].unique())

# print(df.columns)

########### EDA
churned = df[df["Churn"]=="Yes"]
retained = df[df["Churn"]=="No"]

# customers ----

total_customers = df["customerID"].nunique()
churn_customers = churned["customerID"].nunique()
retained_customers = retained["customerID"].nunique()
churn_rate = round(churn_customers/total_customers *100,2)


# Average customer metrics ---
avg_tenure = df["tenure"].mean().round(2)
avg_monthly_charges = df["MonthlyCharges"].mean().round(2)
avg_total_charges = df["TotalCharges"].mean().round(2)
lost_revenue =df["MonthlyCharges"].sum() -churned["MonthlyCharges"].sum()
# print(lost_revenue)

# Average metrics by churn status  -------
avg_metrics_by_churn = df.groupby("Churn")[
    ["tenure", "MonthlyCharges", "TotalCharges"]
].mean().round(2)


##   churn  VS columns################

def churn_analysis(column):
    total = df.groupby(column)["customerID"].nunique()
    churn_count =churned.groupby(column)["customerID"].nunique()
    retaining_count = retained.groupby(column)["customerID"].nunique()
    churn_rate= (churn_count/total *100).round(2)

    return {
        "total": total,
        "churn_count": churn_count,
        "retaining_count": retaining_count,
        "churn_rate": churn_rate
    }

### demographic analysis ########

# by gender ---
gender_analysis = churn_analysis("gender")

##  age ---
age_analysis = churn_analysis("SeniorCitizen")

# partner--
partner_analysis = churn_analysis("Partner")

# dependent --
dependent_analysis = churn_analysis("Dependents")


# print(df.columns)

#######  services VS churn ###########

# main services--
phone_service  =churn_analysis("PhoneService")
multiple_line_service  =churn_analysis("MultipleLines")
internet_service  =churn_analysis("InternetService")

# additional services --
online_security  =churn_analysis("OnlineSecurity")
online_backup  =churn_analysis("OnlineBackup")
device_protection  =churn_analysis("DeviceProtection")
tech_support  =churn_analysis("TechSupport")

# entertainment services--
streaming_tv  =churn_analysis("StreamingTV")
streaming_movie  =churn_analysis("StreamingMovies")

###
contract_analysis = churn_analysis("Contract")
paperless_billing_analysis = churn_analysis("PaperlessBilling")
payment_Method_analysis = churn_analysis("PaymentMethod")

### numerical analysis

df.groupby("Churn")["tenure"].agg(
["mean", "median", "min", "max", "std"]
).round(2)

## corelations -- 
df["churn_num"] = df["Churn"].map({"Yes":1,"No":0}) #converting churn data into numeric 0,1
converted_df = pd.get_dummies(
    df.drop(columns=["customerID", "Churn"]),
    dtype=int ) #making saperate colunms from one
correlation = converted_df.corr(numeric_only=True)["churn_num"]
correlation = correlation.sort_values()

# print(correlation)

# print(df.to_csv(r"D:\Tarun\data practice\data analysis project 3\cleaned_churn.csv",index=False))

