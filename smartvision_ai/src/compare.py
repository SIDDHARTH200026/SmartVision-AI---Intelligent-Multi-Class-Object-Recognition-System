import pandas as pd

def compare(d):
    return pd.DataFrame(d).sort_values("accuracy",ascending=False)