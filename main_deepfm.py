
from train_deepfm import train_deepfm

if __name__ == "__main__":
    user_feat_path = "data_files/user_features.csv"
    note_path = "data_files/user_to_notes.csv"
    data_path = "data_files/user_features_to_notes.csv"

    train_deepfm(
        data_path=data_path,
        embedding_dim=10,
        hidden_dims=[128, 64],
        dropout=0.4,
        epochs=20,
        batch_size=64
    )
