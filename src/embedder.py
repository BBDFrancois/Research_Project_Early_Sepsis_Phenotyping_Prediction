import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import os

from pypots.imputation import SAITS
from pypots.representation import TS2Vec
from processor import SepsisDataProcessor


class SimpleAutoEncoder(nn.Module):
    """
    Autoencoder for dimensionality reduction of flattened temporal embeddings.
    Encoder compresses input to a latent representation, decoder reconstructs it.
    """

    def __init__(self, input_dim, latent_dim=32):
        super(SimpleAutoEncoder, self).__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Linear(128, latent_dim),
            nn.ReLU()
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Linear(128, input_dim)
        )

    def forward(self, x):
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return encoded, decoded


class SepsisEncodingPipeline:
    """
    End-to-end encoding pipeline for the sepsis dataset.
    Sequentially applies SAITS imputation, TS2Vec temporal embedding,
    and an autoencoder to produce fixed-size patient-level representations.
    Pre-trained models can be injected to skip individual training steps.
    """

    def __init__(self,
                 file_path='data/Dataset.csv',
                 window_start=-17,
                 window_end=-6,
                 min_presence_pct=0.5,
                 essential_cols=None,
                 validation_split=0.2,
                 test_split=0.2,
                 saits_epochs=10,
                 saits_batch_size=32,
                 ts2vec_output_dims=32,
                 ts2vec_epochs=20,
                 ts2vec_batch_size=32,
                 ae_latent_dim=32,
                 ae_epochs=40,
                 ae_batch_size=64,
                 ae_lr=1e-3,
                 device=None,
                 random_state=42):

        self.file_path = file_path
        self.essential_cols = essential_cols
        self.validation_split = validation_split
        self.test_split = test_split
        self.random_state = random_state

        self.window_params = {
            'window_start': window_start, 'window_end': window_end,
            'start_for_non_sepsis': False, 'non_sepsis_ratio': 1.0
        }
        self.min_presence_pct = min_presence_pct

        self.saits_params = {
            'n_layers': 2, 'd_model': 128, 'n_heads': 4, 'd_k': 32, 'd_v': 32,
            'd_ffn': 128, 'dropout': 0.1, 'epochs': saits_epochs, 'batch_size': saits_batch_size
        }
        self.ts2vec_params = {
            'n_output_dims': ts2vec_output_dims, 'd_hidden': 32, 'n_layers': 2,
            'mask_mode': 'binomial', 'epochs': ts2vec_epochs, 'batch_size': ts2vec_batch_size
        }
        self.ae_params = {
            'latent_dim': ae_latent_dim, 'epochs': ae_epochs,
            'batch_size': ae_batch_size, 'lr': ae_lr
        }

        if device is None:
            import torch_directml
            if torch_directml.is_available():
                self.device = torch_directml.device()
            else:
                self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = device

        self.scaler_ae = StandardScaler()

    @staticmethod
    def save_model(model, path):
        """Saves a PyTorch model to the specified path, creating directories as needed."""
        try:
            directory = os.path.dirname(path)
            if directory and not os.path.exists(directory):
                os.makedirs(directory)
            torch.save(model, path)
            print(f"Model saved: {path}")
        except Exception as e:
            print(f"Error saving {path}: {e}")

    def _plot_training_curve(self, train_history, val_history, title="Training Curve"):
        """Plots train and validation loss curves over epochs."""
        try:
            plt.figure(figsize=(10, 5))
            plt.plot(train_history, label='Train Loss', color='blue')
            if val_history:
                plt.plot(val_history, label='Validation Loss', color='orange', linestyle='--')
            plt.title(title)
            plt.xlabel('Epochs')
            plt.ylabel('Loss')
            plt.legend()
            plt.grid(True, alpha=0.3)
            plt.show()
        except Exception as e:
            print(f"Could not display plot ({e})")

    def run(self, saits_model=None, ts2vec_model=None, ae_model=None):
        """
        Executes the full encoding pipeline.
        If a model is provided for any step, training is skipped and inference is run directly.
        Returns encoded train/test arrays, labels, patient IDs, and the three trained models.
        """

        # Step 1: Data preparation
        print("Step 1: Data preparation and train/test split")
        processor = SepsisDataProcessor(self.file_path)
        # processor.initial_prep()
        processor.initial_prep(return_copy=False)  # Its returned full copy was discarded.
        processor.window_selection(**self.window_params)
        processor.filter_physio_variables()

        df_cleaned = processor.filter_variables(
            min_patient_presence_pct=self.min_presence_pct,
            essential_cols=self.essential_cols
        )
        print(df_cleaned.info())

        df_train, df_val, df_test = processor.split_train_val_test(
            val_size=self.validation_split, test_size=self.test_split, random_state=self.random_state)

        X_test_raw, y_test, X_test_pids = processor.to_tensor(df_test)
        X_val_raw, y_val, X_val_pids = processor.to_tensor(df_val)
        X_train_raw, y_train, X_train_pids = processor.to_tensor(df_train)
        del df_train, df_val, df_test, processor  # df_cleaned remains available for analysis.

        # X_train_raw, X_val_raw, X_test_raw = processor.standardize_tensors(X_train_raw, X_val_raw, X_test_raw)
        X_train_raw, X_val_raw, X_test_raw = SepsisDataProcessor.standardize_tensors(X_train_raw, X_val_raw, X_test_raw)

        n_steps, n_features = X_train_raw.shape[1], X_train_raw.shape[2]

        # Step 2: SAITS imputation
        print("Step 2: SAITS imputation")
        if saits_model is None:
            print("Training SAITS...")
            saits = SAITS(n_steps=n_steps, n_features=n_features, device=self.device,
                          saving_path="models/saits_tmp", **self.saits_params)
            saits.fit(train_set={"X": X_train_raw}) # changer why not
            saits_model = saits
        else:
            print("Pre-trained SAITS provided, running inference.")

        # X_train_imp = saits_model.predict({"X": X_train_raw})["imputation"].astype('float32')
        # X_val_imp = saits_model.predict({"X": X_val_raw})["imputation"].astype('float32')
        # X_test_imp = saits_model.predict({"X": X_test_raw})["imputation"].astype('float32')
        X_train_imp = saits_model.predict({"X": X_train_raw})["imputation"].astype('float32', copy=False)
        X_val_imp = saits_model.predict({"X": X_val_raw})["imputation"].astype('float32', copy=False)
        X_test_imp = saits_model.predict({"X": X_test_raw})["imputation"].astype('float32', copy=False)

        # Step 3: TS2Vec temporal embedding
        print("Step 3: TS2Vec embedding")
        if ts2vec_model is None:
            print("Training TS2Vec...")
            ts2vec = TS2Vec(n_steps=n_steps, n_features=n_features, device=self.device,
                            saving_path="models/ts2vec_tmp", **self.ts2vec_params)
            ts2vec.fit(train_set={"X": X_train_imp}) # changer why not
            ts2vec_model = ts2vec
        else:
            print("Pre-trained TS2Vec provided, running inference.")

        emb_train = ts2vec_model.predict({"X": X_train_imp})["representation"]
        N_train, T, F_emb = emb_train.shape
        X_train_flat = emb_train.reshape(N_train, T * F_emb)

        emb_val = ts2vec_model.predict({"X": X_val_imp})["representation"]
        X_val_flat = emb_val.reshape(emb_val.shape[0], T * F_emb)

        emb_test = ts2vec_model.predict({"X": X_test_imp})["representation"]
        X_test_flat = emb_test.reshape(emb_test.shape[0], T * F_emb)

        # Step 4: Autoencoder
        print("Step 4: Autoencoder")
        X_train_ae_in = self.scaler_ae.fit_transform(X_train_flat)
        tensor_train = torch.FloatTensor(X_train_ae_in).to(self.device)

        X_val_ae_in = self.scaler_ae.transform(X_val_flat)
        tensor_val = torch.FloatTensor(X_val_ae_in).to(self.device)

        X_test_ae_in = self.scaler_ae.transform(X_test_flat)
        tensor_test = torch.FloatTensor(X_test_ae_in).to(self.device)
        del X_train_ae_in, X_val_ae_in, X_test_ae_in  # Tensors retain any shared CPU storage.

        if ae_model is None:
            print("Training Autoencoder...")

            ae = SimpleAutoEncoder(X_train_flat.shape[1], self.ae_params['latent_dim']).to(self.device)
            optimizer = optim.Adam(ae.parameters(), lr=self.ae_params['lr'])
            criterion = nn.MSELoss()

            train_loader = DataLoader(TensorDataset(tensor_train), batch_size=self.ae_params['batch_size'],
                                      shuffle=True, drop_last=True)
            val_loader = DataLoader(TensorDataset(tensor_val), batch_size=self.ae_params['batch_size'], shuffle=False)

            history_train, history_val = [], []

            for epoch in range(self.ae_params['epochs']):
                ae.train()
                t_loss = 0
                for batch in train_loader:
                    optimizer.zero_grad()
                    _, decoded = ae(batch[0])
                    loss = criterion(decoded, batch[0])
                    loss.backward()
                    optimizer.step()
                    t_loss += loss.item()
                history_train.append(t_loss / len(train_loader))

                ae.eval()
                v_loss = 0
                with torch.no_grad():
                    for batch in val_loader:
                        _, decoded = ae(batch[0])
                        v_loss += criterion(decoded, batch[0]).item()
                history_val.append(v_loss / len(val_loader))

                if (epoch + 1) % 5 == 0:
                    print(f"Epoch {epoch + 1:02d} | Train: {history_train[-1]:.4f} | Val: {history_val[-1]:.4f}")

            self._plot_training_curve(history_train, history_val, title="Autoencoder Training")
            ae_model = ae
        else:
            print("Pre-trained Autoencoder provided, running inference.")
            ae_model = ae_model.to(self.device)

        # Step 5: Final inference
        ae_model.eval()
        with torch.no_grad():
            encoded_train, _ = ae_model(tensor_train)
            X_train_encoded = encoded_train.cpu().numpy()

            encoded_val, _ = ae_model(tensor_val)
            X_val_encoded = encoded_val.cpu().numpy()

            encoded_test, _ = ae_model(tensor_test)
            X_test_encoded = encoded_test.cpu().numpy()


        print(f"Pipeline complete. Train shape: {X_train_encoded.shape}, Val shape: {X_val_encoded.shape}, Test shape: {X_test_encoded.shape}")

        step_representations = {
        "raw": (
            X_train_raw.reshape(len(X_train_raw), -1),
            X_val_raw.reshape(len(X_val_raw), -1),
            X_test_raw.reshape(len(X_test_raw), -1)
        ),

        "saits": (
            X_train_imp.reshape(len(X_train_imp), -1),
            X_val_imp.reshape(len(X_val_imp), -1),
            X_test_imp.reshape(len(X_test_imp), -1)
        ),

        "ts2vec": (
            X_train_flat,
            X_val_flat,
            X_test_flat
        ),

        "autoencoder": (
            X_train_encoded,
            X_val_encoded,
            X_test_encoded
        )
}

        return df_cleaned, (X_train_encoded, X_val_encoded, X_test_encoded, y_train, y_val, y_test, X_train_pids, X_val_pids, X_test_pids), (
            saits_model, ts2vec_model, ae_model), step_representations

    @staticmethod
    # def save_processed_data(data_out, folder="../data"):
    def save_processed_data(data_out, folder="../data", df_filtered=None, step_representations=None):
        """
        Save embeddings, labels and IDs. Optionally include both analysis inputs
        in the same archive, so they cannot be mixed with a different run.
        df_filtered must have numeric columns and a numeric index, as produced
        by this pipeline. Existing calls without analysis inputs remain valid.
        """
        if not os.path.exists(folder):
            os.makedirs(folder)

        X_train, X_val, X_test, y_train, y_val, y_test, pid_train, pid_val, pid_test = data_out

        data_dict = {
            'X_train_encoded': X_train,
            'X_val_encoded': X_val,
            'X_test_encoded': X_test,
            'y_train': y_train,
            'y_val': y_val,
            'y_test': y_test,
            'X_train_pids': pid_train,
            'X_val_pids': pid_val,
            'X_test_pids': pid_test,
        }

        if (df_filtered is None) != (step_representations is None):
            raise ValueError('Provide both df_filtered and step_representations, or neither.')
        if df_filtered is not None:
            if not df_filtered.columns.is_unique or not all(isinstance(c, str) for c in df_filtered.columns):
                raise ValueError('df_filtered must have unique string column names.')
            data_dict['analysis_columns'] = np.asarray(df_filtered.columns, dtype=str)
            data_dict['analysis_index'] = df_filtered.index.to_numpy()
            for i, column in enumerate(df_filtered.columns):
                values = df_filtered[column].to_numpy()
                if values.dtype.kind not in 'biuf':
                    raise ValueError(f'Unsupported nonnumeric analysis column: {column}')
                data_dict[f'analysis_column_{i}'] = values
            names = ('raw', 'saits', 'ts2vec', 'autoencoder')
            for name in names:
                arrays = step_representations[name]
                if len(arrays) != 3:
                    raise ValueError(f'{name}: expected train, val and test arrays.')
                for split, values, ids in zip(('train', 'val', 'test'), arrays, (pid_train, pid_val, pid_test)):
                    if values.ndim != 2 or len(values) != len(ids):
                        raise ValueError(f'{name}/{split}: representation shape does not match IDs.')
                    data_dict[f'analysis_{name}_{split}'] = values
            if any(np.asarray(v).dtype.hasobject for v in data_dict.values()):
                raise ValueError('Analysis archives must contain arrays without Python objects.')

        save_path = os.path.join(folder, "sepsis_processed_full.npz")
        np.savez_compressed(save_path, **data_dict)
        print(f"Data saved to: {save_path}")

    @staticmethod
    # def load_processed_data(filepath="../data/sepsis_processed_full.npz"):
    def load_processed_data(filepath="../data/sepsis_processed_full.npz", with_analysis=False):
        """
        Return data_out, or (df_filtered, data_out, step_representations) when
        with_analysis=True. Old archives remain readable in the default mode.
        Complete loading requires an archive saved with both analysis inputs.
        """
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"File not found: {filepath}")

        # loaded = np.load(filepath, allow_pickle=True)
        # data_out = (loaded['X_train_encoded'], loaded['X_val_encoded'], loaded['X_test_encoded'],
        #             loaded['y_train'], loaded['y_val'], loaded['y_test'],
        #             loaded['X_train_pids'], loaded['X_val_pids'], loaded['X_test_pids'])
        # return data_out
        with np.load(filepath, allow_pickle=False) as loaded:
            data_out = tuple(loaded[k] for k in (
                'X_train_encoded', 'X_val_encoded', 'X_test_encoded',
                'y_train', 'y_val', 'y_test', 'X_train_pids', 'X_val_pids', 'X_test_pids'))
            if not with_analysis:
                return data_out
            if 'analysis_columns' not in loaded:
                raise ValueError('Old archive: analysis inputs are absent. Save again with '
                                 'df_filtered and step_representations from the same run.')
            df_filtered = pd.DataFrame(
                {str(c): loaded[f'analysis_column_{i}'] for i, c in enumerate(loaded['analysis_columns'])},
                index=loaded['analysis_index'], copy=False)
            step_representations = {
                name: tuple(loaded[f'analysis_{name}_{s}'] for s in ('train', 'val', 'test'))
                for name in ('raw', 'saits', 'ts2vec', 'autoencoder')}
        print('Loaded embeddings, observed windows and all four representations.')
        return df_filtered, data_out, step_representations
