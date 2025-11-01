from train import train_model
from evaluate import evaluate_model
from predict import predict_image

if __name__ == "__main__":
    print("Choose an option:")
    print("1 - Train model")
    print("2 - Evaluate model")
    print("3 - Predict single image")

    choice = input("Enter choice: ")

    if choice == "1":
        train_model()
    elif choice == "2":
        evaluate_model()
    elif choice == "3":
        path = input("Enter image path: ")
        predict_image(path)
    else:
        print("Invalid choice!")
