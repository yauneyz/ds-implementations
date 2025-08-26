import pandas as pd
import numpy as np
from scipy.stats import poisson
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.base import ClassifierMixin

# To ignore warnings when we take logs of 0 for log probabilities
np.seterr(divide="ignore")


class NaiveBayesFilter(ClassifierMixin):
    def __init__(self):
        pass

    def fit(self, X, y):
        # List of unique words
        spam_counts = {}
        ham_counts = {}
        spam_count = 0
        ham_count = 0

        # Counter for classes
        spam_count = 0

        for i in X.index:
            # Create a new row
            message = X[i]
            label = y[i]

            # Decide which dict to update
            if label == "spam":
                target = spam_counts
                spam_count += 1
            else:
                target = ham_counts
                ham_count += 1

            # Get words, record counts
            for word in message.split(" "):
                if word in target:
                    target[word] += 1
                else:
                    target[word] = 1

        self.data = pd.DataFrame([spam_counts, ham_counts],
                                 index=["spam", "ham"]).fillna(0)

        # The number of training samples
        self.n = len(y)
        self.spam_count = spam_count
        self.ham_count = ham_count

    def predict_proba(self, X):
        results = []

        # Total words in each category
        totals = self.data.sum(axis=1)
        spam_total = totals["spam"]
        ham_total = totals["ham"]

        # P(C=k)
        spam_base = self.spam_count / self.n
        ham_base = self.ham_count / self.n

        # Loop through and assign probabilities
        for sample in X:
            # Get a dictionary of word counts
            words = {}
            for word in sample.split(" "):
                if word in words:
                    words[word] += 1
                else:
                    words[word] = 1

            # P(x_I|C=k)
            spam_vals = []
            ham_vals = []
            for word, count in words.items():
                if word in self.data.columns:
                    spam_vals.append(
                        (self.data.loc["spam"][word] / spam_total)**count)
                    ham_vals.append(
                        (self.data.loc["ham"][word] / ham_total)**count)
            spam_prod = np.prod(spam_vals)
            ham_prod = np.prod(ham_vals)

            # Store the results
            results.append([ham_base * ham_prod, spam_base * spam_prod])

        return np.array(results)

    def predict(self, X):
        result = []
        for sample in self.predict_proba(X):
            if sample[0] >= sample[1]:
                result.append("ham")
            else:
                result.append("spam")
        return result

    def predict_log_proba(self, X):
        results = []

        # Total words in each category
        totals = self.data.sum(axis=1)
        spam_total = totals["spam"]
        ham_total = totals["ham"]

        # P(C=k)
        spam_base = np.log(self.spam_count / self.n)
        ham_base = np.log(self.ham_count / self.n)
        # Loop through and assign probabilities
        for sample in X:

            # Get a dictionary of word counts
            words = {}
            for word in sample.split(" "):
                if word in words:
                    words[word] += 1
                else:
                    words[word] = 1

            # P(x_I|C=k)
            spam_vals = []
            ham_vals = []
            for word, count in words.items():
                if word in self.data.columns:
                    spam_vals.append(
                        count *
                        np.log(self.data.loc["spam"][word] / spam_total))
                    ham_vals.append(
                        count * np.log(self.data.loc["ham"][word] / ham_total))
            spam_prod = np.sum(spam_vals)
            ham_prod = np.sum(ham_vals)

            # Store the results
            results.append([ham_base + ham_prod, spam_base + spam_prod])

        return np.array(results)

    def predict_log(self, X):
        result = []
        for sample in self.predict_log_proba(X):
            if sample[0] >= sample[1]:
                result.append("ham")
            else:
                result.append("spam")
        return result


class PoissonBayesFilter(ClassifierMixin):
    def __init__(self):
        pass

    def fit(self, X, y):
        # List of the rows that we are adding to the dataframe
        data = []

        # List of unique words
        spam_counts = {}
        ham_counts = {}
        spam_count = 0
        ham_count = 0

        # Counter for classes
        spam_count = 0

        for i in X.index:
            # Create a new row
            message = X[i]
            label = y[i]

            # Decide which dict to update
            if label == "spam":
                target = spam_counts
                spam_count += 1
            else:
                target = ham_counts
                ham_count += 1

            # Get words, record counts
            for word in message.split(" "):
                if word in target:
                    target[word] += 1
                else:
                    target[word] = 1

        # A list of the rates of each word
        data = pd.DataFrame([spam_counts, ham_counts], index=["spam",
                                                              "ham"]).fillna(0)

        # Total words in each category
        totals = data.sum(axis=1)
        spam_total = totals["spam"]
        ham_total = totals["ham"]

        # Function that computes poisson rates for a word
        def poisson_rate(col):
            return [col[0] / spam_total, col[1] / ham_total]

        # Apply rates function to each word
        rates = data.apply(poisson_rate, axis=0)

        self.spam_rates = rates.loc["spam"]
        self.ham_rates = rates.loc["ham"]

        # For computing base probabilities later
        self.spam_count = spam_count
        self.ham_count = ham_count
        self.n = len(y)

        self.data = data

    def predict_proba(self, X):
        results = []

        # P(C=k)
        spam_base = self.spam_count / self.n
        ham_base = self.ham_count / self.n

        # Loop through and assign probabilities
        for sample in X:
            # Get a dictionary of word counts
            words = {}

            # Length of word
            n = 0

            for word in sample.split(" "):
                if word in words:
                    words[word] += 1
                else:
                    words[word] = 1
                n += 1

            # Poisson probability
            spam_vals = []
            ham_vals = []

            for word, count in words.items():
                if word in self.data.columns:
                    spam_vals.append(
                        (np.log(poisson.pmf(count,
                                            self.spam_rates[word] * n))))
                    ham_vals.append(
                        (np.log(poisson.pmf(count, self.ham_rates[word] * n))))
            spam_prod = np.sum(spam_vals)
            ham_prod = np.sum(ham_vals)

            # Store the results
            results.append([ham_base + ham_prod, spam_base + spam_prod])

        return np.array(results)

    def predict(self, X):
        result = []
        for sample in self.predict_proba(X):
            if sample[0] >= sample[1]:
                result.append("ham")
            else:
                result.append("spam")
        return result


def sklearn_method(X_train, y_train, X_test):
    cv = CountVectorizer()
    nb = MultinomialNB()

    # Fit transform
    X = cv.fit_transform(X_train)
    nb.fit(X, y_train)

    test_input = cv.transform(X_test)
    return nb.predict(test_input)
