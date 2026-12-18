"""Representation learning on fixed patient windows."""
import copy
import json
import os
import random
import platform
import subprocess
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler, RobustScaler, MinMaxScaler

if __package__:
    from .processor import ROOT, SepsisDataProcessor
else:
    from processor import ROOT, SepsisDataProcessor


class SimpleAutoEncoder(nn.Module):
    def __init__(self, input_dim, latent_dim=32, hidden_dim=128, dropout=0.,
                 batch_norm=True, activation="relu"):
        super().__init__()
        act = {"relu": nn.ReLU, "gelu": nn.GELU, "tanh": nn.Tanh}[activation]

        def block(n, out):
            layers = [nn.Linear(n, hidden_dim)]
            if batch_norm:
                layers.append(nn.BatchNorm1d(hidden_dim))
            layers.append(act())
            if dropout:
                layers.append(nn.Dropout(dropout))
            return layers + [nn.Linear(hidden_dim, out)]

        self.encoder = nn.Sequential(*block(input_dim, latent_dim), act())
        self.decoder = nn.Sequential(*block(latent_dim, input_dim))

    def forward(self, x):
        z = self.encoder(x)
        return z, self.decoder(z)


class SepsisEncodingPipeline:
    def __init__(
        self, dataset="mimic3", *, file_path=None, dtype="float32",
        window_start=-17, window_end=-6, onset_reference="label",
        allow_negative_hours=False, min_window_coverage=0.,
        control_strategy="random", matching_tolerance=0, non_sepsis_ratio=1.,
        variables=None, essential_cols=None, exclude_variables=None,
        presence_mode="patient", min_presence_pct=.3, min_measurements_per_patient=1,
        validation_split=.2, test_split=.2, scaler_type="standard",
        imputation_method="saits",
        saits_n_layers=2, saits_d_model=128, saits_n_heads=4, saits_d_k=32,
        saits_d_v=32, saits_d_ffn=128, saits_dropout=.1,
        saits_epochs=10, saits_batch_size=32, saits_kwargs=None,
        use_ts2vec=True, ts2vec_output_dims=32, ts2vec_d_hidden=32,
        ts2vec_n_layers=2, ts2vec_mask_mode="binomial", ts2vec_epochs=20,
        ts2vec_batch_size=32, ts2vec_kwargs=None,
        use_autoencoder=True, ae_hidden_dim=128, ae_latent_dim=32,
        ae_dropout=0., ae_batch_norm=True, ae_activation="relu", ae_epochs=40,
        ae_batch_size=64, ae_lr=1e-3, ae_optimizer="adam", ae_loss="mse",
        ae_weight_decay=0., ae_shuffle=True, ae_drop_last=True, ae_patience=None,
        experiment_name=None, output_dir=None, device=None, random_state=42,
        plot_training=True, verbose=True,
    ):
        self.config = locals().copy()
        self.config.pop("self")
        if scaler_type not in ("standard", "minmax", "robust", "none"):
            raise ValueError("Invalid scaler_type")
        if not (validation_split > 0 and test_split > 0 and validation_split + test_split < 1):
            raise ValueError("Both splits must be positive and sum to less than one")
        self.device = device if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.output = Path(output_dir or ROOT / "experiments")
        if imputation_method not in ("mean", "median", "forward_fill", "saits", "none"):
            raise ValueError("Invalid imputation_method")
        self.saits_params = self._params("saits") | (saits_kwargs or {})
        self.ts2vec_params = self._params("ts2vec") | (ts2vec_kwargs or {})
        self.ts2vec_params["n_output_dims"] = self.ts2vec_params.pop("output_dims")

    def _params(self, prefix):
        return {k[len(prefix)+1:]: v for k, v in self.config.items()
                if k.startswith(prefix+"_") and not k.endswith("_kwargs")}

    def _pick(self, keys):
        return {k: self.config[k] for k in keys.split()}

    def _prepare(self):
        processor = SepsisDataProcessor(**self._pick(
            "dataset file_path variables essential_cols exclude_variables dtype random_state verbose"))
        processor.initial_prep(False, **self._pick("onset_reference allow_negative_hours"))
        if self.config["verbose"]:
            print(f"{len(processor.metadata):,} source patients | onset = {self.config['onset_reference']}")
        processor.window_selection(**self._pick(
            "window_start window_end control_strategy matching_tolerance non_sepsis_ratio min_window_coverage"))
        parts = processor.prepare(**self._pick(
            "validation_split test_split random_state presence_mode min_presence_pct min_measurements_per_patient"))
        self.features, self.coverage = processor.features, processor.coverage
        self.source = processor.path
        self.metadata = processor.metadata
        self.windows = processor.windows
        return processor.df, tuple(zip(*parts))

    def _scale(self, arrays, prefix, kind):
        if kind == "none":
            return arrays
        scaler = {"standard": StandardScaler, "robust": RobustScaler, "minmax": MinMaxScaler}[kind]()
        scaler.fit(arrays[0].reshape(-1, arrays[0].shape[-1]))
        for key in ("mean_", "scale_", "center_", "min_"):
            if hasattr(scaler, key):
                self.preprocessing[prefix+"_"+key] = getattr(scaler, key)
        return tuple(scaler.transform(x.reshape(-1, x.shape[-1])).reshape(x.shape) for x in arrays)

    def _pypots(self, name, arrays, model):
        if model is None:
            if name == "saits":
                from pypots.imputation import SAITS as Model
                params = self.saits_params
            else:
                from pypots.representation import TS2Vec as Model
                params = self.ts2vec_params
            steps, features = arrays[0].shape[1:]
            model = Model(n_steps=steps, n_features=features, device=self.device, **params)
            model.fit(train_set={"X": arrays[0]})
        key = "imputation" if name == "saits" else "representation"
        return tuple(model.predict({"X": x})[key].astype("float32", copy=False) for x in arrays), model

    def _impute(self, arrays, model):
        method = self.config["imputation_method"]
        if method == "saits":
            return self._pypots(method, arrays, model)
        if method == "none":
            return arrays, None
        statistic = np.nanmean if method == "mean" else np.nanmedian
        fill = statistic(arrays[0], axis=(0, 1))
        self.preprocessing["fill"] = fill

        def apply(x):
            if method == "forward_fill":
                x = x.copy()
                for t in range(1, x.shape[1]):
                    x[:, t] = np.where(np.isnan(x[:, t]), x[:, t-1], x[:, t])
            return np.where(np.isnan(x), fill, x)
        return tuple(map(apply, arrays)), None

    def _autoencode(self, arrays, model):
        if any(not np.isfinite(x).all() for x in arrays):
            raise ValueError("Autoencoder requires finite inputs. Enable imputation.")
        scaled = self._scale(arrays, "ae", "standard")
        tensors = [torch.as_tensor(x, dtype=torch.float32, device=self.device) for x in scaled]
        p = self._params("ae")
        if model is None:
            model = SimpleAutoEncoder(tensors[0].shape[1], **{
                k: p[k] for k in ("latent_dim", "hidden_dim", "dropout", "batch_norm", "activation")
            }).to(self.device)
            optimizer = {"adam": torch.optim.Adam, "adamw": torch.optim.AdamW, "sgd": torch.optim.SGD}[
                p["optimizer"]](model.parameters(), lr=p["lr"], weight_decay=p["weight_decay"])
            loss_fn = {"mse": nn.MSELoss, "mae": nn.L1Loss}[p["loss"]]()
            batch = min(p["batch_size"], len(tensors[0]))
            if p["batch_norm"] and (batch == 1 or (not p["drop_last"] and len(tensors[0]) % batch == 1)):
                raise ValueError("BatchNorm needs batches of at least two samples")
            loader = DataLoader(TensorDataset(tensors[0]), batch_size=batch,
                                shuffle=p["shuffle"], drop_last=p["drop_last"])
            losses, best, state = [], float("inf"), None
            for epoch in range(p["epochs"]):
                model.train()
                total = 0.
                for (x,) in loader:
                    optimizer.zero_grad()
                    loss = loss_fn(model(x)[1], x)
                    loss.backward()
                    optimizer.step()
                    total += loss.item()
                model.eval()
                with torch.no_grad():
                    val = loss_fn(model(tensors[1])[1], tensors[1]).item()
                losses.append((total/len(loader), val))
                if p["patience"]:
                    if val < best:
                        best, last, state = val, epoch, copy.deepcopy(model.state_dict())
                    elif epoch-last >= p["patience"]:
                        break
            if state is not None:
                model.load_state_dict(state)
            if self.config["plot_training"]:
                self.ae_figure = plt.figure()
                plt.plot(losses)
                plt.legend(["train", "validation"])
                plt.title("Autoencoder loss")
                plt.show()
        model.to(self.device).eval()
        with torch.no_grad():
            return tuple(model.encoder(x).cpu().numpy() for x in tensors), model

    def run(self, saits_model=None, ts2vec_model=None, ae_model=None):
        """Provided models must belong to this same split and preprocessing configuration."""
        c = self.config
        seed = c["random_state"]
        self.ae_figure = None
        self.result = None
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        self.preprocessing = {}
        if c["verbose"]:
            print(f"DATA | {c['dataset']} | {self.device}", flush=True)
        df, (arrays, labels, ids) = self._prepare()
        if c["verbose"]:
            print(f"Features retained {len(self.features)}/{len(self.coverage)} | scaling = {c['scaler_type']}")
            print(f"IMPUTATION | {c['imputation_method']}", flush=True)
        arrays = self._scale(arrays, "input", c["scaler_type"])

        def flat(xs):
            return tuple(x.reshape(len(x), -1) for x in xs)

        steps = {"raw": flat(arrays)}
        arrays, saits_model = self._impute(arrays, saits_model)
        if c["imputation_method"] != "none":
            steps[c["imputation_method"]] = flat(arrays)
        if c["use_ts2vec"]:
            if any(np.isnan(x).any(axis=2).all(axis=1).any() for x in arrays):
                raise ValueError("TS2Vec would mask entire windows. Enable imputation.")
            if c["verbose"]:
                print("TS2VEC", flush=True)
            arrays, ts2vec_model = self._pypots("ts2vec", arrays, ts2vec_model)
            steps["ts2vec"] = flat(arrays)
        final = flat(arrays)
        if c["use_autoencoder"]:
            if c["verbose"]:
                print("AUTOENCODER", flush=True)
            final, ae_model = self._autoencode(final, ae_model)
            steps["autoencoder"] = final
        if c["verbose"]:
            print(f"OUTPUT | {final[0].shape[1]} dimensions per patient")
        self.result = df, (*final, *labels, *ids), (saits_model, ts2vec_model, ae_model), steps
        return self.result

    @staticmethod
    def save_model(model, path):
        if hasattr(model, "save"):
            model.save(str(path), overwrite=True)
        else:
            torch.save(model.state_dict(), path)

    def save_experiment(self, moe=None, moe_config=None, *, save_models=True,
                        save_embeddings=True, save_figures=False):
        """Create a fresh local experiment. Never overwrite another run."""
        folder = self.output / (self.config["experiment_name"] or pd.Timestamp.now().strftime("%Y%m%d_%H%M%S_%f"))
        df, data, models, steps = self.result
        config = dict(self.config)
        for key in ("file_path", "output_dir", "device"):
            if config[key] is not None:
                config[key] = str(config[key])
        revision = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
        import hashlib
        with open(self.source, "rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        info = dict(sha256=digest, pipeline=config, phenotype_moe=moe_config, device=str(self.device),
                    python=platform.python_version(), git=revision.stdout.strip(),
                    created=pd.Timestamp.now().isoformat(), source=str(self.source),
                    packages={k: version(k) for k in ("torch", "pypots", "numpy", "pandas", "scikit-learn")})
        info["save"] = dict(models=save_models, embeddings=save_embeddings, figures=save_figures)
        content = json.dumps(info, indent=2)
        folder.mkdir(parents=True, exist_ok=False)
        (folder/"config.json").write_text(content, encoding="utf8")
        (folder/"features.json").write_text(json.dumps(dict(features=self.features, coverage=self.coverage), indent=2))
        np.savez(folder/"preprocessing.npz", **self.preprocessing,
                 **{k: self.windows[k].to_numpy() for k in self.windows})
        if save_figures and self.ae_figure is not None:
            (folder/"figures").mkdir()
            self.ae_figure.savefig(folder/"figures"/"autoencoder_loss.png", dpi=160, bbox_inches="tight")
        if save_embeddings:
            self.save_processed_data(data, folder, df, steps)
        if not save_models:
            return folder
        (folder/"models").mkdir()
        for model, name in zip((*models, moe), ("saits.pypots", "ts2vec.pypots", "autoencoder.pth", "phenotype_moe.pth")):
            if model is not None:
                self.save_model(model, folder/"models"/name)
        return folder

    @classmethod
    def from_config(cls, experiment, **overrides):
        path = Path(experiment)
        if not path.exists():
            path = ROOT/"experiments"/path
        if path.is_dir():
            path = path/"config.json"
        return cls(**(json.loads(path.read_text(encoding="utf8"))["pipeline"] | overrides))

    @staticmethod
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
            names = list(step_representations)
            data_dict['step_names'] = np.asarray(names, dtype=str)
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
    def load_processed_data(filepath="../data/sepsis_processed_full.npz", with_analysis=False, *, experiment_name=None):
        """
        Return data_out, or (df_filtered, data_out, step_representations) when
        with_analysis=True. Old archives remain readable in the default mode.
        Complete loading requires an archive saved with both analysis inputs.
        """
        if experiment_name is not None:
            filepath = ROOT/"experiments"/experiment_name/"sepsis_processed_full.npz"
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"File not found: {filepath}")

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
                for name in loaded.get('step_names', ('raw', 'saits', 'ts2vec', 'autoencoder'))}
        print('Loaded embeddings, observed windows and representations.')
        return df_filtered, data_out, step_representations
