from src.data_loader import load_data

X , y = load_data()

print("Dimensions de X :", X.shape)
print("Dimensions de y :", y.shape)