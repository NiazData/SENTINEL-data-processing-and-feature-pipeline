#This README.md file is for the Feature Engineering section only
Understanding this Python code: Fraud Detection Feature Engineering
This code is part of a fraud detection feature engineering pipeline. Its purpose is to enrich transaction records with additional information that can help a machine learning model identify suspicious transactions.

In simple terms, the code takes your existing transaction, customer, merchant, and outcome data and calculates useful features, such as:
- Whether a transaction involves a high-risk merchant category.
- Whether the customer and merchant locations are far apart.
- Whether the customer has a newly created account.
- Whether a transaction occurs at night.
- How many failed transactions a customer has experienced.
- How long it takes to process a transaction outcome.
These calculated values are called features. They can later be used by a machine learning model or a rule-based fraud detection system.

Let's break the code into sections, just as you could explain it in your YouTube video.
1. Define fraud detection constants
Your code starts with:
HIGH_RISK_MCC = {"electronics", "gaming", "gift_cards"}GEO_MISMATCH_KM = 500.0IST_OFFSET = timedelta(hours=5, minutes=30)


These are configuration values that will be reused throughout the feature engineering process.
1.1 HIGH_RISK_MCC
HIGH_RISK_MCC = {"electronics", "gaming", "gift_cards"}


Here, we create a Python set containing three merchant categories.
- Electronics
- Gaming
- Gift cards
MCC usually stands for Merchant Category Code. In this particular dataset, the values are category names rather than necessarily standardized numerical MCC codes.

Why do we define these categories?

Certain merchant categories may be considered higher risk in a particular fraud detection scenario.

For example, a gift-card transaction might deserve additional scrutiny because gift cards can be used in certain types of fraudulent activity.

Later, we can use this set to create a feature such as:
tx["is_high_risk_merchant"] = (    tx["merchant_category"].isin(HIGH_RISK_MCC))


This produces a Boolean value:
Merchant category	is_high_risk_merchant
gift_cards	True
gaming	True
electronics	True
groceries	False
restaurants	False
Important: Your current code defines this set but does not yet use it. The example above shows one way it could be used later.
1.2 GEO_MISMATCH_KM
GEO_MISMATCH_KM = 500.0


This defines a geographical distance threshold of 500 kilometers.

Imagine:
- Customer location: Bengaluru
- Merchant location: Delhi
- Distance: approximately 1,740 km
That transaction could be flagged for further investigation if it exceeds the 500 km threshold.

This constant is also defined here but is not yet used in the supplied code.

We could use it later:
tx["is_geo_mismatch"] = (    tx["customer_merchant_distance_km"] > GEO_MISMATCH_KM)


1.3 IST_OFFSET
IST_OFFSET = timedelta(hours=5, minutes=30)


IST stands for Indian Standard Time.

India is UTC +05:30.

Your transaction timestamps may be stored in UTC, but your fraud detection rules may need to consider local Indian time.

This constant represents the 5-hour-and-30-minute difference.

For example:
UTC time	IST time
18:30	00:00 next day
20:00	01:30 next day
22:00	03:30 next day
We will see how this is used later to identify nighttime transactions.
2. Calculate geographical distance using the Haversine formula
Now let's look at your first function:
def haversine_km(lat1, lon1, lat2, lon2):    if any(pd.isna(v) for v in (lat1, lon1, lat2, lon2)):        return float("nan")    r = 6371.0    p1, p2 = math.radians(lat1), math.radians(lat2)    dphi = math.radians(lat2 - lat1)    dlambda = math.radians(lon2 - lon1)    a = (        math.sin(dphi / 2) ** 2        + math.cos(p1) * math.cos(p2)        * math.sin(dlambda / 2) ** 2    )    return 2 * r * math.asin(math.sqrt(a))


This function calculates the approximate distance between two geographical coordinates.

It uses something called the Haversine formula.
2.1 Why do we need this function?
Suppose a customer is located in Bengaluru, but a transaction happens at a merchant in Mumbai.

We want to calculate the geographical distance between those two locations.

To calculate this, we need four values:
Variable	Meaning
lat1	Customer latitude
lon1	Customer longitude
lat2	Merchant latitude
lon2	Merchant longitude
For example:
customer_lat = 12.9716customer_lon = 77.5946merchant_lat = 19.0760merchant_lon = 72.8777


These coordinates represent Bengaluru and Mumbai.
voyages-d-affaires.com


The function calculates the approximate distance between these two points along the Earth's surface.
2.2 Handle missing geographical coordinates
if any(pd.isna(v) for v in (lat1, lon1, lat2, lon2)):    return float("nan")


Let's break this down.

pd.isna() checks whether a value is missing.

For example:
pd.isna(None)   # Truepd.isna(float("nan"))  # Truepd.isna(12.97)  # False


The any() function checks whether at least one of the four coordinate values is missing.

If even one coordinate is missing, the function returns:
float("nan")


NaN means Not a Number.

Why is this important?

We cannot calculate a geographical distance if we don't have all four coordinates.
2.3 Define the Earth's radius
r = 6371.0


The average radius of the Earth is approximately 6,371 kilometers.

The Haversine formula uses this value to convert angular distance into kilometers.
2.4 Convert degrees into radians
p1, p2 = math.radians(lat1), math.radians(lat2)


Geographical coordinates are normally represented in degrees.

However, Python's trigonometric functions, such as math.sin() and math.cos(), expect radians.

Therefore, we convert the latitude values into radians.

For example:
math.radians(180)


Returns approximately:
3.14159


2.5 Calculate the differences
dphi = math.radians(lat2 - lat1)dlambda = math.radians(lon2 - lon1)


Here:
- dphi represents the difference in latitude.
- dlambda represents the difference in longitude.
These values are also converted into radians.
2.6 Calculate the Haversine intermediate value
a = (    math.sin(dphi / 2) ** 2    + math.cos(p1) * math.cos(p2)    * math.sin(dlambda / 2) ** 2)


This is the mathematical core of the Haversine formula.

You don't need to memorize the mathematical equation for your video. Explain that it combines latitude and longitude differences to calculate the angular distance between two points on a sphere.
2.7 Calculate the final distance
return 2 * r * math.asin(math.sqrt(a))


This converts the angular distance into kilometers.

The function returns the geographical distance between the customer and merchant.

For example, the output might be:
Customer–merchant distance: 837.5 km


The actual result depends on the coordinates supplied.
Haversine function: The complete process
1. Receive customer and merchant coordinates.
2. Check whether any coordinate is missing.
3. Convert degrees into radians.
4. Calculate latitude and longitude differences.
5. Apply the Haversine formula.
6. Return the distance in kilometers.

This geographical distance can help a fraud detection system identify unusual transactions.
Pasted text.txt
3. Create lookup tables using set_index()
Next, we have:
merchants_idx = merchants.set_index("merchant_id")customers_idx = customers.set_index("customer_id")


Before understanding this code, let's understand what your DataFrames look like.

Imagine your merchants DataFrame contains:
merchant_id	merchant_category	city
M001	gift_cards	Bengaluru
M002	electronics	Mumbai
M003	groceries	Delhi
And your customers DataFrame contains:
customer_id	customer_age	created_at
C001	35	2024-01-01
C002	42	2023-06-15
C003	28	2024-05-10
Now consider:
merchants_idx = merchants.set_index("merchant_id")


This changes the DataFrame's index from the default row numbers (0, 1, 2...) to merchant_id.

Before:
Index	merchant_id	merchant_category
0	M001	gift_cards
1	M002	electronics
2	M003	groceries
After:
Index (merchant_id)	merchant_category
M001	gift_cards
M002	electronics
M003	groceries
Now we can retrieve merchant information using its ID.

For example:
merchants_idx.loc["M001"]


This retrieves the merchant record for M001.

The same concept applies to:
customers_idx = customers.set_index("customer_id")


Why do we do this?

Because your transaction records contain customer IDs and merchant IDs. We need an efficient way to look up the associated information.
4. Create a copy of the transactions DataFrame
tx = transactions.copy()


This creates a separate copy of your original transactions DataFrame.

Why not directly modify transactions?

Because we want to preserve the original dataset.

Our feature engineering process will add many new columns to the transaction records.

For example:

Original:
transaction_id	customer_id	merchant_id
TX001	C001	M001
After feature engineering, we might have:
transaction_id	customer_id	merchant_id	merchant_category	account_age_days
TX001	C001	M001	gift_cards	120
Using .copy() means these changes happen in tx, not the original transactions DataFrame.

This is a good practice when working with data in pandas.
5. Enrich transactions with merchant information
Your next three lines are:
tx["merchant_category"] = tx["merchant_id"].map(    merchants_idx["merchant_category"])tx["merchant_city"] = tx["merchant_id"].map(    lambda m: merchants_idx.loc[m, "merchant_location"]["city"])tx["merchant_lat"] = tx["merchant_id"].map(    lambda m: merchants_idx.loc[m, "merchant_location"]["lat"])tx["merchant_lon"] = tx["merchant_id"].map(    lambda m: merchants_idx.loc[m, "merchant_location"]["lon"])


These lines retrieve merchant information and add it to the transactions DataFrame.

Let's understand the concept using an example.

Suppose your transactions DataFrame contains:
transaction_id	merchant_id
TX001	M001
TX002	M002
TX003	M001
And your merchants DataFrame contains:
merchant_id	merchant_category	merchant_location
M001	gift_cards	Bengaluru coordinates
M002	electronics	Mumbai coordinates
We want to bring merchant information into the transactions DataFrame.
5.1 Retrieve the merchant category
tx["merchant_category"] = tx["merchant_id"].map(    merchants_idx["merchant_category"])


The .map() method maps each merchant ID to its corresponding merchant category.

For example:
M001 → gift_cards
M002 → electronics
M001 → gift_cards


The result:
transaction_id	merchant_id	merchant_category
TX001	M001	gift_cards
TX002	M002	electronics
TX003	M001	gift_cards
Notice that we don't need to write a Python for loop.

Pandas performs this mapping across the entire column.
5.2 Retrieve the merchant city
tx["merchant_city"] = tx["merchant_id"].map(    lambda m: merchants_idx.loc[m, "merchant_location"]["city"])


This line is a little more advanced.

Let's break it down.

First:
lambda m:


A lambda is a small anonymous function.

It receives one value, which is the merchant ID.

For example:
lambda m: m


If we pass "M001", it returns "M001".

Next:
merchants_idx.loc[m, "merchant_location"]


This retrieves the merchant's merchant_location dictionary.

For example:
{    "city": "Bengaluru",    "lat": 12.97,    "lon": 77.59}


Finally:
["city"]


Extracts the city from that dictionary.

The complete process is:
Merchant ID
M001

Look up merchant record
{    "city": "Bengaluru",    "lat": 12.97,    "lon": 77.59}



Extract city
Bengaluru


5.3 Retrieve latitude and longitude
The next two lines use exactly the same concept:
tx["merchant_lat"] = tx["merchant_id"].map(    lambda m: merchants_idx.loc[m, "merchant_location"]["lat"])tx["merchant_lon"] = tx["merchant_id"].map(    lambda m: merchants_idx.loc[m, "merchant_location"]["lon"])


They retrieve the merchant's geographical coordinates.

For example:
merchant_lat = 12.97merchant_lon = 77.59


We need these coordinates later to calculate the distance between customers and merchants.

Important: These lookup expressions assume that every merchant ID exists in merchants_idx and that its merchant_location is a valid dictionary. If some records are missing, these lines may raise an error. You can make them more robust later.
6. Extract customer location information
Now we have:
tx["customer_loc_city"] = tx["customer_location"].map(    lambda l: l.get("city") if isinstance(l, dict) else None)tx["customer_loc_lat"] = tx["customer_location"].map(    lambda l: l.get("lat") if isinstance(l, dict) else None)tx["customer_loc_lon"] = tx["customer_location"].map(    lambda l: l.get("lon") if isinstance(l, dict) else None)tx["missing_customer_location"] = tx["customer_location"].isna()


This is similar to what we did for merchant locations, but there is an important difference.

Your transaction records may contain missing customer locations.

For example, one transaction might contain:
customer_location = {    "city": "Bengaluru",    "lat": 12.97,    "lon": 77.59}


Another might contain:
customer_location = None


We need to handle both situations.
6.1 Extract the customer city
tx["customer_loc_city"] = tx["customer_location"].map(    lambda l: l.get("city") if isinstance(l, dict) else None)


Let's break this down:
isinstance(l, dict)


Checks whether l is a Python dictionary.

If it is a dictionary:
l.get("city")


Extracts the city.

If it isn't a dictionary:
None


Returns a missing value.

For example:
customer_location	customer_loc_city
"{""city"": ""Bengaluru"", ...}"	Bengaluru
"{""city"": ""Mumbai"", ...}"	Mumbai
None	None
6.2 Extract latitude and longitude
tx["customer_loc_lat"] = tx["customer_location"].map(    lambda l: l.get("lat") if isinstance(l, dict) else None)


This retrieves the customer's latitude.

Similarly:
tx["customer_loc_lon"] = tx["customer_location"].map(    lambda l: l.get("lon") if isinstance(l, dict) else None)


This retrieves the longitude.

These coordinates will be used in the Haversine function.
6.3 Identify missing customer locations
tx["missing_customer_location"] = tx["customer_location"].isna()


This creates a Boolean feature.
customer_location	missing_customer_location
Valid location dictionary	False
None	True
NaN	True
Why is this useful?

Missing location information might itself be relevant to fraud analysis. For example, you may want a model to learn whether transactions without location data have different fraud patterns.

However, missing information is not automatically evidence of fraud.
7. Calculate account age
Your next section is:
tx["account_created_at"] = tx["customer_id"].map(    customers_idx["created_at"])tx["account_age_days"] = (    tx["transaction_time"] - tx["account_created_at"]).dt.daystx["is_new_account"] = tx["account_age_days"] < 30


This is an important fraud detection feature.

We want to know how old the customer's account was when the transaction occurred.
7.1 Retrieve the account creation date
tx["account_created_at"] = tx["customer_id"].map(    customers_idx["created_at"])


This uses the customer ID to retrieve the account creation date from the customers DataFrame.

For example:
customer_id: C001
created_at: 2024-01-01


Now each transaction has its customer's account creation date.
7.2 Calculate account age in days
tx["account_age_days"] = (    tx["transaction_time"] - tx["account_created_at"]).dt.days


Let's use an example.

Suppose:
Account creation date: January 1, 2024
Transaction date: January 21, 2024


The calculation is:
transaction_time - account_created_at


Result:
20 days


The .dt.days accessor extracts the number of complete days from the resulting pandas timedelta.

So the new column becomes:
customer_id	account_created_at	transaction_time	account_age_days
C001	Jan 1	Jan 21	20
C002	Jan 1	Mar 1	60
C003	Jan 1	Apr 15	105
7.3 Identify new accounts
tx["is_new_account"] = tx["account_age_days"] < 30


This checks whether the account is younger than 30 days at the time of the transaction.
account_age_days	is_new_account
10	True
20	True
29	True
30	False
100	False
Why is this relevant?

A newly created account may deserve additional monitoring, especially when combined with other suspicious behavior.

Again, a new account does not automatically mean fraud.
Feature created: is_new_account
30 days
The threshold used in this code

Accounts younger than 30 days receive True; accounts 30 days old or older receive False.

8. Convert transaction time to Indian Standard Time
Your code:
tx["hour_of_day_ist"] = (    tx["transaction_time"] + IST_OFFSET).dt.hour


Remember that we defined:
IST_OFFSET = timedelta(hours=5, minutes=30)


Your transaction timestamps may be stored in UTC.

But we want to analyze transactions according to Indian local time.

Let's take an example:
Transaction time (UTC): 20:00


Add 5 hours and 30 minutes:
Transaction time (IST): 01:30


The code extracts the hour:
.dt.hour


Result:
1


So the new feature might look like:
Transaction time UTC	Hour in IST
04:30	10
12:00	17
18:30	0
20:00	1
22:30	4
This gives us the hour of the transaction in Indian Standard Time.

Important: This addition works as intended when transaction_time is timezone-aware and represents UTC. If your timestamps are already in IST, adding the offset again would be incorrect.
9. Identify nighttime transactions
tx["is_night"] = tx["hour_of_day_ist"].between(0, 4)


The .between() method checks whether a value falls within a specified range.

Here:
between(0, 4)


Checks whether the hour is between 0 and 4, inclusive.

That means:
Hour in IST	is_night
0	True
1	True
2	True
3	True
4	True
5	False
12	False
23	False
This creates a Boolean feature indicating whether a transaction occurred during the defined nighttime period.

Why might this help detect fraud?

A transaction made during unusual hours could be more suspicious when combined with other indicators, such as:
- A newly created account.
- A high-risk merchant category.
- A large geographical distance.
- Multiple failed payment attempts.
But nighttime transactions alone do not establish fraudulent behavior.
10. Calculate the customer-to-merchant distance
Now we use the Haversine function we discussed earlier.
tx["customer_merchant_distance_km"] = tx.apply(    lambda r: haversine_km(        r["customer_loc_lat"],        r["customer_loc_lon"],        r["merchant_lat"],        r["merchant_lon"]    ),    axis=1,)


This is an important pandas operation.

Let's break it down.
10.1 What is .apply()?
.apply() allows us to execute a function across DataFrame rows or columns.

Here:
axis=1


Means apply the function row by row.

Compare:
- axis=0: Apply down each column.
- axis=1: Apply across each row.
10.2 Understand the lambda function
lambda r: haversine_km(    r["customer_loc_lat"],    r["customer_loc_lon"],    r["merchant_lat"],    r["merchant_lon"])


Here, r represents one transaction row.

For each transaction, the function retrieves:
1. Customer latitude.
2. Customer longitude.
3. Merchant latitude.
4. Merchant longitude.
Then it passes those four values to haversine_km().
10.3 Store the result
The calculated distance is saved in:
customer_merchant_distance_km


For example:
Transaction	Customer city	Merchant city	Distance (km)
TX001	Bengaluru	Bengaluru	5
TX002	Bengaluru	Mumbai	840
TX003	Mumbai	Delhi	1,150
These values are illustrative.

This feature can later be compared against the threshold:
GEO_MISMATCH_KM = 500.0


For example:
tx["is_geo_mismatch"] = (    tx["customer_merchant_distance_km"] > GEO_MISMATCH_KM)


This creates another Boolean feature.
Important observation
Your supplied code calculates the geographical distance but does not yet compare it against the 500 km threshold. That comparison must happen in a later step if you want to create a geographical mismatch flag.
11. Calculate failed payment outcomes per customer
Now we reach a more advanced section of your code.
failed_by_customer = {}if not outcomes.empty:    outcomes_tx = outcomes.merge(        tx[["transaction_id", "customer_id"]],        on="transaction_id",        how="left"    )    failed = outcomes_tx[        outcomes_tx["status"] == "FAILED"    ]    for cust, grp in failed.groupby("customer_id"):        failed_by_customer[cust] = sorted(            grp["outcome_time"].tolist()        )


This section prepares information for something called velocity-of-failures analysis.

The comment in your code mentions:
# failed-outcome timestamps per customer,# for the R04 velocity-of-failures check


Let's understand the process.
11.1 Create an empty dictionary
failed_by_customer = {}


This dictionary will store failed transaction timestamps for each customer.

The intended structure looks like:
{    "C001": [        "2024-11-01 10:00:00",        "2024-11-01 10:05:00",        "2024-11-01 10:10:00"    ],    "C002": [        "2024-11-02 12:00:00",        "2024-11-02 12:15:00"    ]}


This is just an illustrative example.
11.2 Check whether outcomes contains data
if not outcomes.empty:


The .empty property checks whether a pandas DataFrame has any rows.

For example:
outcomes.empty


Returns:
- True if the DataFrame has no rows.
- False if it contains rows.
The not reverses that condition.

So this block executes only if outcomes contains data.
11.3 Merge outcomes with transaction information
outcomes_tx = outcomes.merge(    tx[["transaction_id", "customer_id"]],    on="transaction_id",    how="left")


This is similar to a SQL JOIN.

Why do we need this?

Your outcomes DataFrame contains transaction outcomes, but we need to know which customer made each transaction.

Suppose outcomes contains:
transaction_id	status	outcome_time
TX001	FAILED	10:00
TX002	SUCCESS	10:05
TX003	FAILED	10:10
And tx contains:
transaction_id	customer_id
TX001	C001
TX002	C002
TX003	C001
We merge them using:
on="transaction_id"


The resulting DataFrame:
transaction_id	status	outcome_time	customer_id
TX001	FAILED	10:00	C001
TX002	SUCCESS	10:05	C002
TX003	FAILED	10:10	C001
What does how="left" mean?
A left join preserves all rows from the left DataFrame, which in this case is outcomes.

If an outcome has no matching transaction, its customer_id will be missing.

This is important because we don't want to accidentally discard outcome records during the join.
11.4 Filter failed transactions
failed = outcomes_tx[    outcomes_tx["status"] == "FAILED"]


This filters the merged DataFrame.

Only rows where the status equals "FAILED" are retained.

For example:
transaction_id	status	customer_id
TX001	FAILED	C001
TX003	FAILED	C001
Successful transactions are excluded.
11.5 Group failed transactions by customer
for cust, grp in failed.groupby("customer_id"):


This is another important pandas concept.

.groupby("customer_id") groups all failed transactions belonging to the same customer.

For example:

Customer C001
transaction_id	outcome_time
TX001	10:00
TX003	10:10
TX005	10:20
Customer C002
transaction_id	outcome_time
TX004	11:00
TX006	11:15
The loop produces:
- cust: Customer ID.
- grp: The DataFrame containing that customer's failed transactions.
11.6 Convert timestamps into a list and sort them
failed_by_customer[cust] = sorted(    grp["outcome_time"].tolist())


Let's break this down.

First:
grp["outcome_time"]


Selects the timestamp column.

Next:
.tolist()


Converts the pandas Series into a regular Python list.

Finally:
sorted(...)


Sorts the timestamps in ascending order.

The resulting dictionary stores each customer's failed payment timestamps chronologically.

For example:
{    "C001": [        "10:00",        "10:10",        "10:20"    ],    "C002": [        "11:00",        "11:15"    ]}


Why do we need this?
This dictionary can be used to calculate how frequently a customer experiences failed payments.

For example:
- 3 failed payments within 5 minutes.
- 5 failed payments within 10 minutes.
- 10 failed payments within 30 minutes.
A sudden increase in failed payment attempts could indicate suspicious activity, such as repeated payment attempts or card-testing behavior.

Your code only prepares the timestamps. It does not yet calculate the actual number of failures within a rolling time window. That is presumably done later as part of R04.
12. Sort transactions by customer and transaction time
Your final section is:
tx = tx.sort_values(    ["customer_id", "transaction_time"]).reset_index(drop=True)


This sorts the transactions by two columns.

First:
"customer_id"


Groups the transactions in customer order.

Second:
"transaction_time"


Sorts transactions chronologically within each customer.

For example, before sorting:
customer_id	transaction_time
C002	11:00
C001	10:30
C001	09:00
C002	08:00
After sorting:
customer_id	transaction_time
C001	09:00
C001	10:30
C002	08:00
C002	11:00
Why is this useful?

Sorting is particularly helpful when calculating time-based features, such as:
- Time since the customer's previous transaction.
- Number of transactions within the previous 10 minutes.
- Number of transactions within the previous 24 hours.
- Transaction velocity.
What does reset_index(drop=True) do?
After sorting, the old DataFrame index might be out of order.

For example:
Index    Customer
  5        C001
  2        C001
  8        C002
  1        C002


The method:
.reset_index(drop=True)


creates a new sequential index:
Index    Customer
  0        C001
  1        C001
  2        C002
  3        C002


The drop=True argument prevents the old index from becoming an additional column.
13. Print the final number of transactions
Your last line:
print(    f"{len(tx)} transactions ready for feature computation")


This displays the number of transactions in the DataFrame after the enrichment and sorting steps.

For example:
5000 transactions ready for feature computation


This is a simple confirmation that the transaction DataFrame is ready for the next feature computation stage.
14. Overall workflow: What does the entire code accomplish?
Let's put everything together.
Fraud detection feature engineering workflow
Original DataFrames

transactions · customers · merchants · outcomes

1. Define configuration

High-risk merchant categories, distance threshold, IST offset

2. Enrich transactions

Merchant category, city, latitude and longitude; customer location

3. Calculate customer features

Account age, new-account flag, local transaction hour, nighttime flag

4. Calculate geographical features

Haversine distance between customer and merchant

5. Prepare failure history

Merge outcomes, identify failed transactions, group timestamps by customer

6. Sort transactions

Customer ID and transaction time

Enriched transaction dataset
Ready for feature computation


15. What features does this code actually create?
Here is a useful summary for your YouTube explanation.
Feature	Description
merchant_category	Merchant's category
merchant_city	Merchant's city
merchant_lat	Merchant's latitude
merchant_lon	Merchant's longitude
customer_loc_city	Customer's city, if available
customer_loc_lat	Customer's latitude
customer_loc_lon	Customer's longitude
missing_customer_location	Whether customer location is missing
account_created_at	Customer account creation timestamp
account_age_days	Account age at transaction time
is_new_account	Whether account is younger than 30 days
hour_of_day_ist	Transaction hour in Indian time
is_night	Whether transaction happened between midnight and 4 AM
customer_merchant_distance_km	Distance between customer and merchant
Additionally, the code creates a separate Python dictionary:
failed_by_customer


This stores the sorted timestamps of failed outcomes for each customer.

Two important observations about your code:
1. HIGH_RISK_MCC and GEO_MISMATCH_KM are defined but not actually used to create features in this particular snippet. They are likely intended for later rule calculations.
2. failed_by_customer is prepared for the R04 velocity-of-failures check, but the actual rolling-window failure count is not calculated here.
16. A few technical checks before using these features
There are four things I would verify in your notebook.

A. Datetime compatibility

Both columns below should be pandas datetime values with compatible time zones:
tx["transaction_time"]customers["created_at"]


Otherwise, subtraction may raise an error.

You can check:
print(tx["transaction_time"].dtype)print(customers["created_at"].dtype)


B. Missing merchant records

These expressions:
merchants_idx.loc[m, "merchant_location"]


assume every transaction's merchant ID exists in the merchant lookup and its location is present. Missing records can cause KeyError or other errors.

C. Missing customer coordinates

Your Haversine function correctly returns NaN when coordinates are missing. This is important because your SENTINEL data includes transactions with missing customer location information.

D. Outcome timestamp ordering

Your code uses:
sorted(grp["outcome_time"].tolist())


For reliable chronological sorting, make sure outcome_time is parsed as a consistent datetime type before sorting.
