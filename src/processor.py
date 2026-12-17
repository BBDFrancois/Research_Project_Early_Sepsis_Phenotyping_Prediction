from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import mannwhitneyu
from sklearn.model_selection import train_test_split

if __package__:
    from .dataset_config import FILES, METADATA, SIGNALS, STATIC_COLUMNS
else:
    from dataset_config import FILES, METADATA, SIGNALS, STATIC_COLUMNS

ROOT = Path(__file__).resolve().parents[1]
KEYS = ["Patient_ID", "Hour", "will_have_sepsis"]


class SepsisDataProcessor:
    """One contiguous window per subject. Only metadata names are normalized."""

    def __init__(self, file_path=None, dataset="mimic3", variables=None,
                 essential_cols=None, exclude_variables=None, dtype="float32",
                 random_state=42, verbose=True):
        if dataset not in FILES or dtype not in ("float32", "float64"):
            raise ValueError("Check dataset and dtype")
        self.dataset, self.verbose = dataset, verbose
        self.rng = np.random.default_rng(random_state)
        self.path = file_path if file_path is not None else ROOT / "data" / FILES[dataset]
        self.manual = variables is not None
        self.essential = list(essential_cols or [])
        excluded = set(exclude_variables or [])
        if excluded.intersection(self.essential):
            raise ValueError("An essential column cannot be excluded")
        selected = list(variables) if self.manual else SIGNALS[dataset]
        requested = list(dict.fromkeys(selected + self.essential))
        invalid = set(requested).difference(SIGNALS[dataset])
        if invalid:
            raise ValueError(f"Unknown or disallowed signals for {dataset}: {sorted(invalid)}")
        header = pd.read_csv(self.path, nrows=0).columns
        if hasattr(self.path, "seek"):
            self.path.seek(0)
        self.features = [c for c in requested if c not in excluded and c in header]
        missing = set(requested if self.manual else self.essential) - set(header)
        if missing or not self.features:
            raise ValueError(f"No usable signals or missing columns: {missing}")
        mapping = METADATA[dataset] | {c: v for c, v in STATIC_COLUMNS[dataset].items() if c in header}
        columns = list(mapping) + self.features
        self.df = pd.read_csv(self.path, usecols=columns, dtype=dict.fromkeys(self.features, dtype))
        self.df = self.df.rename(columns=mapping)

    def initial_prep(self, return_copy=True, onset_reference="label", allow_negative_hours=False):
        d = self.df
        static = [c for c in ("Stay_ID", "Age", "Gender") if c in d]
        self.metadata = d.groupby("Patient_ID")[static].first()
        if onset_reference not in ("label", "dataset"):
            raise ValueError("Expected label or dataset")
        if d[["Patient_ID", "Hour"]].isna().any().any() or (d.Hour % 1 != 0).any():
            raise ValueError("Invalid patient or hour")
        if "Stay_ID" in d:
            pairs = d[["Patient_ID", "Stay_ID"]].drop_duplicates()
            if pairs.Stay_ID.isna().any() or pairs.Patient_ID.duplicated().any():
                raise ValueError("Expected one stay per subject")
        if d.duplicated(["Patient_ID", "Hour"]).any() or not d.SepsisLabel.dropna().isin([0, 1]).all():
            raise ValueError("Duplicate patient-hour or invalid label")
        valid = d.SepsisLabel.notna() & d.Hour.ge(0)
        labels = d.loc[valid].groupby("Patient_ID").SepsisLabel.max()
        positive = valid & d.SepsisLabel.eq(1)
        onset = d.loc[positive].groupby("Patient_ID").Hour.min()
        if onset_reference == "dataset":
            if self.dataset == "physionet2019":
                onset = onset + 6
            elif self.dataset == "mimic4":
                onset = d.loc[positive].groupby("Patient_ID").onset_hr.first()
            else:
                first = d.loc[positive, ["Patient_ID", "Hour", "charttime_floor", "t_sepsis"]]
                first = first.groupby("Patient_ID").first()
                delta = pd.to_datetime(first.t_sepsis) - pd.to_datetime(first.charttime_floor)
                onset = first.Hour + np.ceil(delta / pd.Timedelta(hours=1))
            if onset.isna().any():
                raise ValueError("Missing source onset")
        keep = valid | (allow_negative_hours & d.Hour.lt(0) & d.Patient_ID.isin(labels.index))
        d = d.loc[keep, ["Patient_ID", "Hour", "SepsisLabel", *self.features]]
        d = d.sort_values(["Patient_ID", "Hour"], ignore_index=True)
        targets = pd.DataFrame({
            "will_have_sepsis": d.Patient_ID.map(labels),
            "sepsis_onset_hour": d.Patient_ID.map(onset),
        })
        self.df = pd.concat([d, targets], axis=1)
        if return_copy:
            return self.df.copy()

    def window_selection(self, window_start=-17, window_end=-6, control_strategy="random",
                         matching_tolerance=0, non_sepsis_ratio=1., min_window_coverage=0.):
        """Inclusive offsets. Matched controls must remain observable until the reference."""
        width = window_end - window_start + 1
        if width < 1 or matching_tolerance < 0 or not 0 <= min_window_coverage <= 1:
            raise ValueError("Invalid window settings")
        if control_strategy not in ("random", "start", "matched"):
            raise ValueError("Unknown control strategy")
        if non_sepsis_ratio is not None and non_sepsis_ratio <= 0:
            raise ValueError("Expected a positive ratio or None")
        d = self.df
        hours = d.Hour.to_numpy()
        if not len(hours):
            raise ValueError("No valid label hours")
        bounds = np.r_[0, np.flatnonzero(d.Patient_ID.to_numpy()[1:] != d.Patient_ID.to_numpy()[:-1])+1, len(d)]
        onsets = d.sepsis_onset_hour.to_numpy()
        prefix = None
        if min_window_coverage:
            counts = sum(d[c].notna().to_numpy(dtype=np.int32) for c in self.features)
            prefix = np.r_[0, counts.cumsum()]

        def eligible(pos):
            if hours[pos+width-1] - hours[pos] != width-1:
                return False
            return prefix is None or prefix[pos+width]-prefix[pos] >= min_window_coverage*width*len(self.features)

        cases, controls = [], []
        for lo, hi in zip(bounds[:-1], bounds[1:]):
            if hi-lo < width:
                continue
            if np.isfinite(onsets[lo]):
                start = int(onsets[lo])+window_start
                pos = lo + np.searchsorted(hours[lo:hi], start)
                if pos+width <= hi and hours[pos] == start and eligible(pos):
                    cases.append((pos, int(onsets[lo])))
            elif control_strategy == "matched":
                controls.append((lo, hi))
            else:
                candidates = [lo] if control_strategy == "start" else self.rng.permutation(np.arange(lo, hi-width+1))
                for pos in candidates:
                    if eligible(pos):
                        controls.append(pos)
                        break
        if not cases or not controls:
            raise ValueError("No eligible cases or controls. Check the window and coverage.")
        target = len(controls) if non_sepsis_ratio is None else min(len(controls), int(len(cases)*non_sepsis_ratio))
        if control_strategy == "matched":
            cases, chosen = self._match(cases, controls, target, hours, width, window_start,
                                        matching_tolerance, eligible)
        else:
            chosen = self.rng.choice(controls, target, replace=False).tolist()
        if not chosen:
            raise ValueError("No eligible controls for this matching configuration")
        starts = np.array([p for p, _ in cases]+chosen)
        self.windows = pd.DataFrame({
            "Patient_ID": d.Patient_ID.to_numpy()[starts],
            "start_hour": hours[starts], "end_hour": hours[starts+width-1],
            "reference_hour": hours[starts]-window_start,
        })
        self.df = d.iloc[(starts[:, None]+np.arange(width)).ravel()].reset_index(drop=True)
        if self.verbose:
            print(f"Window [{window_start}, {window_end}] ({width} h) | {control_strategy} controls")
            print(f"Selected {len(starts):,} patients | {len(cases):,} cases, {len(chosen):,} controls")
        return self.df

    def _match(self, cases, controls, target, hours, width, offset, tolerance, eligible):
        # Longest stays first. A control enters the pool once and is used at most once.
        pending = sorted(controls, key=lambda x: hours[x[1]-1])
        if not target:
            raise ValueError("Ratio too small to select a control")
        # For ratios below one, sample reference times but retain all eligible cases.
        remaining = []
        if target < len(cases):
            indices = self.rng.permutation(len(cases))
            remaining = [cases[i] for i in indices[target:]]
            cases = [cases[i] for i in indices[:target]]
        references = sorted(cases, key=lambda c: -c[1])
        pool, chosen, matched = [], [], []
        shifts = [0] + [s for i in range(1, tolerance+1) for s in (-i, i)]
        for k, case in enumerate(references):
            ref = case[1]
            while pending and hours[pending[-1][1]-1] >= ref-tolerance:
                pool.append(pending.pop())
            quota = (k+1)*target//len(cases) - k*target//len(cases)
            found = False
            rejected = []
            while pool and quota:
                j = self.rng.integers(len(pool))
                pool[j], pool[-1] = pool[-1], pool[j]
                lo, hi = pool.pop()
                for shift in shifts:
                    t = ref+shift
                    start = t+offset
                    pos = lo+np.searchsorted(hours[lo:hi], start)
                    if (0 <= t <= hours[hi-1] and pos+width <= hi and hours[pos] == start
                            and eligible(pos)):
                        chosen.append(pos)
                        quota -= 1
                        found = True
                        break
                else:
                    rejected.append((lo, hi))
            pool.extend(rejected)
            if found:
                matched.append(case)
        return matched + remaining, chosen

    def prepare(self, validation_split=.2, test_split=.2, random_state=42,
                presence_mode="patient", min_presence_pct=.3, min_measurements_per_patient=1):
        """Split by subject before estimating coverage. Keep observed values for analysis."""
        if presence_mode not in ("patient", "hourly", "none") or not 0 <= min_presence_pct <= 1 or min_measurements_per_patient < 1:
            raise ValueError("Invalid presence filter")
        parts = self.split_train_val_test(val_size=validation_split, test_size=test_split, random_state=random_state)
        train = parts[0]
        counts = train.groupby("Patient_ID")[self.features].count()
        coverage = (counts >= min_measurements_per_patient).mean() if presence_mode == "patient" else counts.sum()/len(train)
        self.coverage = coverage.to_dict()
        forced = self.features if self.manual else self.essential
        empty = counts.columns[counts.sum() == 0]
        if set(forced).intersection(empty):
            raise ValueError(f"Requested signal absent from train: {set(forced).intersection(empty)}")
        self.features = [c for c in self.features if c not in empty and
                         (c in forced or presence_mode == "none" or coverage[c] >= min_presence_pct)]
        if not self.features:
            raise ValueError("No features retained")
        self.df = self.df[KEYS+self.features].copy()
        return [self.to_tensor(part) for part in parts]

    def to_tensor(self, df_filtered=None):
        d = (self.df if df_filtered is None else df_filtered).sort_values(KEYS[:2])
        patients = d.groupby("Patient_ID")
        if patients.size().nunique() != 1:
            raise ValueError("Unequal window lengths")
        y = patients.will_have_sepsis.first()
        return d[self.features].to_numpy().reshape(len(y), -1, len(self.features)), y.to_numpy(), y.index.to_numpy()

    def split_train_val_test(self, df_input=None, val_size=0.2, test_size=0.2, random_state=42):
        """
        Splits data into train and test sets at the patient level to prevent leakage.
        Stratification is applied to preserve the sepsis/non-sepsis ratio in both sets.
        """
        if df_input is None:
            df_input = self.df

        patient_labels = df_input.groupby('Patient_ID')['will_have_sepsis'].first()
        ids = patient_labels.index.values

        train_ids_tempo, test_ids = train_test_split(
            ids,
            test_size=test_size,
            random_state=random_state,
            stratify=patient_labels.values
        )

        train_ids, val_ids = train_test_split(
            train_ids_tempo,
            test_size=val_size / (1 - test_size),
            random_state=random_state,
            stratify=patient_labels.loc[train_ids_tempo].values
        )

        df_train = df_input[df_input['Patient_ID'].isin(train_ids)]
        df_val = df_input[df_input['Patient_ID'].isin(val_ids)]
        df_test = df_input[df_input['Patient_ID'].isin(test_ids)]

        if self.verbose:
            for name, ids in zip(("TRAIN", "VALIDATION", "TEST"), (train_ids, val_ids, test_ids)):
                cases = int(patient_labels.loc[ids].sum())
                print(f"{name:<11} {len(ids):>6,} patients | {cases:,} cases, {len(ids)-cases:,} controls")

        return df_train, df_val, df_test

    @staticmethod
    def plot_sepsis_onset_distribution(df_input):
        """Plots the distribution of sepsis onset hour across all sepsis patients."""
        onsets = df_input.groupby('Patient_ID')['sepsis_onset_hour'].first().dropna()
        plt.figure(figsize=(10, 6))
        sns.histplot(onsets, bins=30, kde=True, color='red')
        plt.title("Distribution of Sepsis Onset Hour")
        plt.xlabel("Hour (from admission)")
        plt.ylabel("Number of patients")
        plt.grid(True, alpha=0.3)
        plt.show()

    @staticmethod
    def plot_nan_stats(df_input, top_n=15):
        """Plots the top variables with the highest percentage of missing values."""
        nan_percent = (df_input.isna().sum() / len(df_input)) * 100
        nan_percent = nan_percent.sort_values(ascending=False).head(top_n)

        plt.figure(figsize=(12, 6))
        nan_percent.plot(kind='bar', color='skyblue')
        plt.title(f"Top {top_n} Variables by Missing Value Rate (%)")
        plt.ylabel("% NaN")
        plt.xticks(rotation=45)
        plt.show()

    @staticmethod
    def plot_feature_evolution(df_input, feature_name):
        """
        Plots the temporal evolution of a physiological feature aligned on sepsis onset (T=0).
        Sepsis and non-sepsis patients are overlaid with a data completeness background.
        """
        cols_tech = ['Patient_ID', 'will_have_sepsis', 'Hour', 'sepsis_onset_hour']
        if feature_name in cols_tech:
            return

        df_plot = df_input.copy()
        df_plot['Time_To_Onset'] = df_plot['Hour'] - df_plot['sepsis_onset_hour']

        mask_sain = df_plot['will_have_sepsis'] == 0
        if mask_sain.any():
            mean_offset = df_plot[df_plot['will_have_sepsis'] == 1]['Time_To_Onset'].min()
            if np.isnan(mean_offset):
                mean_offset = 0
            df_plot.loc[mask_sain, 'Time_To_Onset'] = (
                df_plot[mask_sain].groupby('Patient_ID').cumcount() + mean_offset
            )

        completeness = df_plot.groupby('Time_To_Onset')[feature_name].apply(lambda x: x.notna().mean())

        fig, ax1 = plt.subplots(figsize=(12, 6))
        ax2 = ax1.twinx()

        ax2.fill_between(completeness.index, 0, completeness.values,
                         color='gray', alpha=0.1, label='Data completeness')
        ax2.set_ylim(0, 1.1)
        ax2.set_ylabel("Data completeness (0 to 1)")

        sns.lineplot(
            data=df_plot, x='Time_To_Onset', y=feature_name, hue='will_have_sepsis',
            palette={0: '#3498db', 1: '#e74c3c'}, marker='o', ax=ax1, errorbar='sd'
        )

        ax1.axvline(x=0, color='green', linestyle='--', linewidth=2, label='Sepsis onset (T=0)')

        title_suffix = "Pre-Sepsis" if df_plot['Time_To_Onset'].max() <= 0 else "Around Sepsis"
        ax1.set_title(f"Evolution of {feature_name} - {title_suffix}")
        ax1.set_xlabel("Hours relative to diagnosis (0 = Onset)")
        ax1.set_ylabel(f"{feature_name}")

        lines, labels = ax1.get_legend_handles_labels()
        ax1.legend(lines, labels, loc='upper left')

        ax1.set_zorder(ax2.get_zorder() + 1)
        ax1.patch.set_visible(False)
        ax1.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.show()

    @staticmethod
    def plot_mortality_vs_sepsis(df_input):
        """Plots the proportion of in-hospital mortality across sepsis and non-sepsis patients."""
        if 'HospMortality' in df_input.columns:
            patient_stats = df_input.groupby('Patient_ID').agg({
                'will_have_sepsis': 'max',
                'HospMortality': 'max'
            })
            ct = pd.crosstab(patient_stats['will_have_sepsis'], patient_stats['HospMortality'], normalize='index')
            ct.plot(kind='bar', stacked=True, color=['#66b3ff', '#ff9999'])
            plt.title("Mortality Rate: Sepsis vs Non-Sepsis")
            plt.xlabel("Sepsis (0=No, 1=Yes)")
            plt.ylabel("Proportion")
            plt.legend(["Survival", "Death"], title="Outcome")
            plt.show()
        else:
            print("Column 'HospMortality' not found in dataset.")

    from scipy.stats import mannwhitneyu

    @staticmethod
    def quantify_differences(df, feature):
        """Runs a Mann-Whitney U test to assess whether a feature differs significantly between groups."""
        sepsis = df[df['will_have_sepsis'] == 1][feature].dropna()
        sain = df[df['will_have_sepsis'] == 0][feature].dropna()

        stat, p_value = mannwhitneyu(sepsis, sain)
        print(f"Feature: {feature} | P-value: {p_value:.5f}")
        if p_value < 0.05:
            print("Statistically significant difference detected.")
