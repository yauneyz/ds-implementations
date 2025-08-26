import pandas as pd
from naive_bayes import *
from sklearn.model_selection import train_test_split

data = pd.read_csv("sms_spam_collection.csv")

X = data["Message"]
y = data["Label"]

Xtrain, Xtest, ytrain, ytest = train_test_split(X, y, test_size=.3)

# bayes = NaiveBayesFilter()
# bayes.fit(Xtrain, ytrain)
# print(bayes.score(Xtest, ytest))
# print(bayes.predict(X[530:535]))
# print(bayes.data)
# print(bayes.predict_log_proba(X[530:535]))
# print(bayes.predict_log_proba(X[[1085, 2010]]))
# p = PoissonBayesFilter()
# p.fit(Xtrain, ytrain)
# print(p.score(Xtest, ytest))
# print(p.predict(X[530:535]))
# print(classify(X[:300], y[:300], X[530:535]))
# print(p.data.loc["spam", "i"])
t = sklearn_method(Xtrain, ytrain, Xtest)
print(sum(t == ytest) / len(ytest))
