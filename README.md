WEEK ONE
OBTAINING AND UNDERSTANDING THE DATASET.
#loaded data
import pandas as pd
df = pd.read_csv(r'c:\Users\PC\Desktop\PROJECTS\HR-Employee-Attrition.csv')
#display first 10 rows
df.head(10)

WEEK TWO
EXPLORATORY DATA ANALYSIS.
#checking for missing values
df.isnull().sum()

# installed matplotlib and imported plotting backend
%pip install matplotlib --quiet
import matplotlib.pyplot as plt

# visualization of attrition column
df.Attrition.value_counts().plot(kind='bar')
plt.show()

WEEK THREE
CREATING NEW FEATURES AND REMOVING IRRELEVANT FEATURES.
Instaled the scikit-learning
#scikit-learn for machine learning
%pip install scikit-learn --quiet
import pandas as pd
df = pd.read_csv(r'c:\Users\PC\Desktop\PROJECTS\HR-Employee-Attrition.csv')

from sklearn.model_selection import train_test_split
x = df.drop('Attrition', axis=1)
print(x.shape)

#encoding categorical variables
x = pd.get_dummies(x, drop_first=True)
y = df['Attrition'].apply(lambda val: 1 if val == 'Yes' else 0)
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)
print(x_train.shape, x_test.shape)

#train-test split
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)
# y/y_train are encoded as 1 for 'Yes' and 0 for 'No'
vc = y_train.value_counts()
yes_train = int(vc.get(1, 0))
no_train = int(vc.get(0, 0))
print(f'Training set: Yes={yes_train}, No={no_train}')

#testing set
vc_test = y_test.value_counts()
yes_test = int(vc_test.get(1, 0))
no_test = int(vc_test.get(0, 0))
print(f'Testing set: Yes={yes_test}, No={no_test}')

#feature names
feature_names = x.columns.tolist()
print(feature_names)

WEEK FOUR
TRAINING A MACHINE LEARNING MODEL.
#corelation features
# use numeric columns only to avoid converting string columns like 'Yes'/'No'
correlation_matrix = df.select_dtypes(include='number').corr()
print(correlation_matrix)

#visualizing the correlation matrix
%pip install seaborn matplotlib --quiet
import seaborn as sns
import matplotlib.pyplot as plt

plt.figure(figsize=(12,10))

# draw correlation heatmap (uses correlation_matrix defined in a previous cell)
sns.heatmap(correlation_matrix, annot=True, fmt=".2f", cmap='coolwarm', square=True)
plt.title('Correlation matrix')
plt.show()

%pip install scikit-learn --quiet
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
if 'x_train' not in globals():
	# creating x and y 
	if 'x' not in globals() or 'y' not in globals():
		import pandas as pd
		df = pd.read_csv(r'c:\Users\PC\Desktop\PROJECTS\HR-Employee-Attrition.csv')
		x = df.drop('Attrition', axis=1)
		x = pd.get_dummies(x, drop_first=True)
		y = df['Attrition'].apply(lambda val: 1 if val == 'Yes' else 0)
	from sklearn.model_selection import train_test_split
	x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

# train the model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(x_train, y_train)

# training model 
if 'model' not in globals():
	%pip install scikit-learn --quiet
	from sklearn.ensemble import RandomForestClassifier
	from sklearn.model_selection import train_test_split
	import pandas as pd

	df = pd.read_csv(r'c:\Users\PC\Desktop\PROJECTS\HR-Employee-Attrition.csv')
	x = df.drop('Attrition', axis=1)
	x = pd.get_dummies(x, drop_first=True)
	y = df['Attrition'].apply(lambda val: 1 if val == 'Yes' else 0)
	x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

	model = RandomForestClassifier(n_estimators=100, random_state=42)
	model.fit(x_train, y_train)
else:
	if 'x_train' not in globals() or 'y_train' not in globals():
		from sklearn.model_selection import train_test_split
		import pandas as pd
		df = pd.read_csv(r'c:\Users\PC\Desktop\PROJECTS\HR-Employee-Attrition.csv')
		x = df.drop('Attrition', axis=1)
		x = pd.get_dummies(x, drop_first=True)
		y = df['Attrition'].apply(lambda val: 1 if val == 'Yes' else 0)
		x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

from sklearn.metrics import confusion_matrix, classification_report, accuracy_score

y_train_pred = model.predict(x_train)
print("Training Set Evaluation:")
print(confusion_matrix(y_train, y_train_pred))
print(classification_report(y_train, y_train_pred))
print('Accuracy:', accuracy_score(y_train, y_train_pred))

# making predictions
y_test_pred = model.predict(x_test)
# testing model evaluation
print("Testing Set Evaluation:")
print(confusion_matrix(y_test, y_test_pred))
print(classification_report(y_test, y_test_pred))

WEEK FIVE
MODEL EVALUATION AND REPORT.
#evaluation using accuracy score 
print('Accuracy Score on Test Set:', accuracy_score(y_test, y_test_pred))

#precision recall and f1-score support
from sklearn.metrics import classification_report
print(classification_report(y_test, y_test_pred)


 *Project Summary*

The dataset was split into training and testing sets.

* *Training set:* 198 “Yes” cases and 978 “No” cases
* *Testing set:* 39 “Yes” cases and 255 “No” cases

A *RandomForestClassifier* (default parameters, random_state=42) was trained to predict employee attrition.

*Model performance on the test set:*

* *Accuracy:* ~0.88
* The model predicts the “No” class very well (high recall = 1.00).
* Performance on the “Yes” class is much weaker (recall = 0.10), meaning the model misses many true attrition cases.

Overall, the model achieves good accuracy but struggles to correctly identify employees who actually leave, likely due to class imbalance.




















