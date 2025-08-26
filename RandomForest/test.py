from random_forest import *

# Question 2

animals = np.loadtxt("animals.csv", delimiter=",")
features = np.loadtxt("animal_features.csv",
                      delimiter=",",
                      dtype=str,
                      comments=None)
names = np.loadtxt("animal_names.csv", delimiter=",", dtype=str)

# print(gini(animals))
# print(info_gain(animals[:50], animals[50:], gini(animals)))
# print(find_best_split(animals, features))

tree = build_tree(animals[:80], features, random_subset=True)
Q = Question(2, 0, features)
l, r = partition_safe(animals, Q)
print(len(l), len(r))
# draw_tree(tree)

scores = []
for i in range(100):
    np.random.shuffle(animals)
    tree = build_tree(animals[:80], features, random_subset=False)
    scores.append(analyze_tree(animals[80:], tree))

print(sum(scores) / len(scores))

# for f in prob8():
# print(f)
