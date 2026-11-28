from ucimlrepo import fetch_ucirepo



def load_data():
    spambase = fetch_ucirepo(id=94)

    X = spambase.data.features
    y = spambase.data.targets

    return X,y
