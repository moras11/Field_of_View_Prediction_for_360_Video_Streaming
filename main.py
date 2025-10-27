import sys

def run_train(mode):
    from scripts import train_lstm
    train_lstm.main(train_mode=mode)

def run_train_dynamic():
    from scripts import train_lstm_dynamic_only
    train_lstm_dynamic_only.main()

def run_evaluate():
    import scripts.evaluate_model as evaluate_model
    evaluate_model.main()

def main():
    if len(sys.argv) < 2:
        print("Usage: python main.py [train_fixed | train_tuned | train_dynamic | evaluate]")
        return

    mode = sys.argv[1].lower()

    if mode == "train_fixed":
        print(" Running fixed-architecture training mode...")
        run_train("fixed")
    elif mode == "train_tuned":
        print(" Running hyperparameter tuning mode...")
        run_train("tuned")
    elif mode == "train_dynamic":
        print(" Running dynamic-only training mode...")
        run_train_dynamic()
    elif mode == "evaluate":
        print(" Running evaluation mode...")
        run_evaluate()
    else:
        print(f" Unknown mode '{mode}'. Use 'train_fixed', 'train_tuned', 'train_dynamic', or 'evaluate'.")

if __name__ == "__main__":
    main()
