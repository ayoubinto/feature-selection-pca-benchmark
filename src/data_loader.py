from ucimlrepo import fetch_ucirepo



def load_data():
    spambase = fetch_ucirepo(id=94)

    X = spambase.data.features
    y = spambase.data.targets

    # Compatibility with XGBoost
    X = X.rename(columns={
        "char_freq_[": "char_freq_left_bracket"
    })

    return X,y
