import h5py
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import scipy.io as sio

from scipy.signal import find_peaks
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from kneed import KneeLocator
from pathlib import Path
from scipy.stats import zscore


def normalizedata(csv_file):

    # Load original data
    df = pd.read_csv(csv_file)

    # Preserve original data
    normalized_df = df.copy()

    features = [
        'RMS',
        'latency',
        'AUC',
        'frequency',
        'first_peak_amplitude'
    ]

    # Z-score separately for each participant and channel
    for feature in features:

        normalized_df[f'{feature}_norm'] = (
            df.groupby(['participant', 'channel'])[feature]
            .transform(
                lambda x: zscore(x, nan_policy='omit')
            )
        )

    return normalized_df

def cluster_dbs_data(csv_file, subject, channel, clust_feature, normdf=None, fold=None, clust_plots=False, nclusters=None):
     # Load CSV
    df = pd.read_csv(csv_file) if normdf is None else normdf

    # Select participant and rereferenced channel
    # Allow either a single channel or a list of channels
    if isinstance(channel, str):
        channel = [channel]

    # Select participant and requested rereferenced channels
    selected_data = df[(df['participant'] == subject) & (df['channel'].isin(channel))].copy()

    # Extract trial-level feature matrix
    if isinstance(clust_feature, str):
        clust_feature = [clust_feature]

    feature = selected_data[clust_feature].to_numpy(dtype=float)
    # Check that data were found
    if len(feature) == 0:
        raise ValueError(f'No trials found for {subject} | {channel}')

    # Check for missing or non-finite values
    if not np.all(np.isfinite(feature)):
        raise ValueError(
            f'Missing or non-finite feature values found in '
            f'{subject} | {channel}'
        )

    print(f'Participant: {subject}')
    print(f'Channel: {channel}')
    print(f'Number of trials: {feature.shape[0]}')
    print(f'Number of features: {feature.shape[1]}')

    fold = Path(csv_file).parent if fold is None else Path(fold)

    if clust_plots:
        save_clust = fold / 'clust_plots' / subject / '_'.join(channel)
        #save_clust.mkdir(parents=True, exist_ok=True)
    #fold = Path("C:/Users/adifranc/OneDrive - UAB - The University of Alabama at Birmingham/Finger, Adam's files - DBS_ML_FinalProject") if fold is None else Path(fold)

    if nclusters is None:
    #elbow if nclusters not provided
        wcss = []
        K = range(1, 15)

        for k in K:
            kmeans = KMeans(n_clusters=k, random_state=0, n_init='auto')
            kmeans.fit(feature)
            wcss.append(kmeans.inertia_)
            
        if clust_plots:
            save_clust = fold / 'clust_plots'
            #save_clust.mkdir(parents=True, exist_ok=True)

            plt.plot(K, wcss, marker='o')
            plt.xlabel('Number of clusters (k)')
            plt.ylabel('WCSS (Inertia)')
            plt.title('Elbow')
            plt.savefig(save_clust / 'Elbow.png', dpi=300, bbox_inches='tight')
            plt.savefig(save_clust / 'Elbow.eps', dpi=300, bbox_inches='tight', format='eps')
            plt.close()

        #clustering selecting the best amount of clusters automatically (with KneeLocator)
        knee = KneeLocator(K, wcss, curve='convex', direction='decreasing')
        nclusters = knee.elbow

    kmeans = KMeans(n_clusters=nclusters, n_init=20)
    km = kmeans.fit(feature)
    labels = km.labels_
    
    if clust_plots:
        #units per cluster
        counts = np.bincount(labels, minlength=nclusters)
        plt.bar(np.arange(1, nclusters + 1), counts)
        plt.xlabel('Cluster')
        plt.ylabel('n of trials')
        # plt.savefig(save_clust / 'n_per_clust.png', dpi=300, bbox_inches='tight')
        # plt.savefig(save_clust / 'n_per_clust.eps', dpi=300, bbox_inches='tight', format='eps')
        # plt.close()
        plt.show()
        #PCA plot
        if min(feature.shape) >= 2:

            pca = PCA(n_components=2)
            X_2d = pca.fit_transform(feature)

            plt.scatter(X_2d[:, 0], X_2d[:, 1], c=labels, cmap='tab10')
            plt.title('KMeans clusters (PCA projection)')
            plt.show()
        # plt.savefig(save_clust / 'PCA.png', dpi=300, bbox_inches='tight')
        # plt.savefig(save_clust / 'PCA.eps', dpi=300, bbox_inches='tight', format='eps')
        # plt.close()
        plt.show()
        #TSNE plot
        X_2d = TSNE(n_components=2, perplexity=min(30, len(feature) - 1), init='random').fit_transform(feature)
        plt.scatter(X_2d[:,0], X_2d[:,1], c=labels, cmap='tab10')
        plt.title('t-SNE clustering view')
        # plt.savefig(save_clust / 'tSNE.png', dpi=300, bbox_inches='tight')
        # plt.savefig(save_clust / 'tSNE.eps', dpi=300, bbox_inches='tight', format='eps')
        # plt.close()
        plt.show()
        #avg curves
        plt.figure(figsize=(10, 8))
        for k in range(nclusters):
            plt.plot(clust_feature, kmeans.cluster_centers_[k], marker='o', label=f'Cluster {k + 1}')
        plt.legend()
        plt.xticks(rotation=60, ha="right")
        plt.xlabel('Feature')
        plt.title('Cluster feature profiles')
        # plt.savefig(save_clust / 'tuning_profiles.png', dpi=300, bbox_inches='tight')
        # plt.savefig(save_clust / 'tuning_profiles.eps', dpi=300, bbox_inches='tight', format='eps')        
        # plt.close()
        plt.show()
    
    return km


def faceflip(trials, t_ms):

    faceflipped_trials = []

    # Restrict peak detection to stimulation artifact
    artifact_mask = (t_ms >= 0) & (t_ms <= 1)

    for trial in trials:

        artifact = trial[artifact_mask]

        # Minimum peak prominence
        prominence = 0.10 * np.ptp(artifact)

        # Detect positive and negative artifact peaks
        positive_peaks, _ = find_peaks(
            artifact,
            prominence=prominence
        )

        negative_peaks, _ = find_peaks(
            -artifact,
            prominence=prominence
        )

        peaks = np.sort(
            np.concatenate((positive_peaks, negative_peaks))
        )

        # Identify polarity of first artifact peak
        if len(peaks) > 0:

            first_peak = artifact[peaks[0]]

            faceflipped_trial = -trial if first_peak < 0 else trial

        else:

            faceflipped_trial = trial

        faceflipped_trials.append(faceflipped_trial)

    faceflipped_trials = np.array(faceflipped_trials)

    return faceflipped_trials

def compare_cluster_therapeutic(csv_file, subject, channel, km):

    # Participant-specific therapeutic boundaries
    landmarks = {
        'UG3013': {'floor': 2, 'ceiling': 4.5},
        'UG3007': {'floor': 2, 'ceiling': 6},
        'UG3006': {'floor': 2, 'ceiling': 5},
        'UG3010': {'floor': 2, 'ceiling': 3.5},
        'UG3008': {'floor': 2, 'ceiling': 3},
        'UG3003': {'floor': 3, 'ceiling': 6}
    }

    floor = landmarks[subject]['floor']
    ceiling = landmarks[subject]['ceiling']

    # Load CSV
    df = pd.read_csv(csv_file)

    # Select participant and channel
    if isinstance(channel, str):
        channel = [channel]

    selected_data = df[(df['participant'] == subject) & (df['channel'].isin(channel))].copy()

    # Extract existing cluster labels
    labels = km.labels_

    # Confirm matching trial counts
    if len(selected_data) != len(labels):
        raise ValueError(
            'Number of trials does not match number of cluster labels.'
        )

    selected_data['cluster'] = labels

    # Define therapeutic categories
    selected_data['therapeutic_group'] = np.where(
        selected_data['amp_mA'] < floor,
        'Subtherapeutic',
        np.where(
            selected_data['amp_mA'] <= ceiling,
            'Therapeutic',
            'Supratherapeutic'
        )
    )

    groups = [
        'Subtherapeutic',
        'Therapeutic',
        'Supratherapeutic'
    ]

    # Count trials by cluster and therapeutic group
    counts = pd.crosstab(
        selected_data['cluster'],
        selected_data['therapeutic_group']
    )

    counts = counts.reindex(
        index=np.arange(km.n_clusters),
        columns=groups,
        fill_value=0
    )

    # Percentage of trials within each therapeutic group
    percentages = counts.div(
        counts.sum(axis=0),
        axis=1
    ) * 100

    # Figure with three subplots
    fig, axes = plt.subplots(3, 1, figsize=(10, 12))

    # =====================================================
    # 1. Cluster labels vs therapeutic group WITH JITTER
    # =====================================================

    group_positions = selected_data[
        'therapeutic_group'
    ].map({
        'Subtherapeutic': 0,
        'Therapeutic': 1,
        'Supratherapeutic': 2
    })

    # Add reproducible horizontal and vertical jitter
    rng = np.random.default_rng(42)

    x_jitter = rng.uniform(
        -0.18, 0.18, len(selected_data)
    )

    y_jitter = rng.uniform(
        -0.15, 0.15, len(selected_data)
    )

    axes[0].scatter(
        group_positions + x_jitter,
        selected_data['cluster'] + y_jitter,
        c=selected_data['cluster'],
        cmap='tab10',
        alpha=0.5,
        s=15
    )

    axes[0].set_xticks(range(3))
    axes[0].set_xticklabels(groups)
    axes[0].set_ylabel('Cluster')
    axes[0].set_yticks(np.arange(km.n_clusters))
    axes[0].set_title('Cluster labels vs therapeutic group')

    # =====================================================
    # 2. Heatmap of trial counts
    # =====================================================

    im = axes[1].imshow(
        counts.to_numpy(),
        aspect='auto',
        cmap='Blues'
    )

    axes[1].set_xticks(range(3))
    axes[1].set_xticklabels(groups)

    axes[1].set_yticks(np.arange(km.n_clusters))
    axes[1].set_yticklabels(counts.index)

    for i in range(counts.shape[0]):
        for j in range(counts.shape[1]):

            axes[1].text(
                j, i,
                counts.iloc[i, j],
                ha='center',
                va='center'
            )

    axes[1].set_ylabel('Cluster')
    axes[1].set_title('Trial counts by therapeutic group')

    fig.colorbar(
        im,
        ax=axes[1],
        label='Number of trials'
    )

    # =====================================================
    # 3. Percentage of trials in each cluster
    # =====================================================

    percentages.T.plot(
        kind='bar',
        stacked=True,
        colormap='tab10',
        ax=axes[2]
    )

    axes[2].set_xlabel('Therapeutic group')
    axes[2].set_ylabel('Percentage of trials (%)')
    axes[2].set_ylim(0, 100)
    axes[2].tick_params(axis='x', labelrotation=0)
    axes[2].set_title('Cluster distribution by therapeutic group')

    axes[2].legend(
        title='Cluster',
        loc='upper left',
        bbox_to_anchor=(1.02, 1)
    )

    fig.suptitle(
        f'{subject} | {channel}',
        fontsize=15
    )

    plt.tight_layout()
    plt.show()

    return selected_data, counts, percentages

def plot_cluster_waveforms(csv_file, subject, channel, km):

    # Location of original MATLAB files
    folder = Path(r'C:\Users\Hanna\Downloads\patients')
    mat_file = folder / f'{subject}.mat'

    # Allow single or multiple references
    if isinstance(channel, str):
        channel = [channel]

    # Load CSV
    df = pd.read_csv(csv_file)

    selected_data = df[
        (df['participant'] == subject) &
        (df['channel'].isin(channel))
    ].copy()

    # Retrieve existing cluster assignments
    labels = km.labels_

    if len(selected_data) != len(labels):
        raise ValueError(
            'Number of trials does not match number of cluster labels.'
        )

    selected_data['cluster'] = labels

    # Load MATLAB v7.3 file
    mat = h5py.File(mat_file, 'r')

    # Find participant variable regardless of capitalization
    subject_key = next(
        key for key in mat.keys()
        if key.lower() == subject.lower()
    )

    singles = mat[subject_key]['dbs']['singles']['bipolar']

    is_hdf5 = True

    # Store waveforms by reference and amplitude
    waveforms = {}

    for ref in channel:

        # Original MATLAB reference name
        original_ref = ref.replace('ff_', '')

        amp_data = singles[original_ref]['abs']

        waveforms[ref] = {}

        for amp_key in amp_data.keys():

            if not amp_key.startswith('amp'):
                continue

            amp = float(
                amp_key.replace('amp', '').replace('_', '.')
            )

            data = amp_data[amp_key]['rollmed']

            trials = np.asarray(
                data['trials'],
                dtype=float
            )

            t_ms = np.asarray(
                data['t_ms'],
                dtype=float
            ).flatten()

            # Ensure trials x samples orientation
            if trials.ndim == 1:
                trials = trials.reshape(1, -1)

            if trials.shape[1] != len(t_ms):
                trials = trials.T

            if trials.shape[1] != len(t_ms):
                raise ValueError(
                    f'Unexpected waveform dimensions: {ref}, {amp} mA'
                )

            trials = trials.copy()

            # Reproduce original phase flipping
            # Do not phase flip 0 mA trials
            if ref.startswith('ff_') and amp != 0:

                idx_zero = np.argmin(np.abs(t_ms))

                flip_mask = trials[:, idx_zero] < 0

                trials[flip_mask, :] *= -1

            waveforms[ref][amp] = {
                'trials': trials,
                't_ms': t_ms
            }

    if is_hdf5:
        mat.close()

    # Create one subplot per cluster
    fig, axes = plt.subplots(
        km.n_clusters,
        1,
        figsize=(10, 3 * km.n_clusters),
        squeeze=False
    )

    colors = plt.get_cmap('tab10')

    for k in range(km.n_clusters):

        ax = axes[k, 0]

        cluster_data = selected_data[
            selected_data['cluster'] == k
        ]

        cluster_trials = []
        t_ms = None

        # Retrieve waveforms belonging to this cluster
        for _, row in cluster_data.iterrows():

            ref = row['channel']
            amp = row['amp_mA']

            # CSV trial numbers start at 1
            trial_idx = int(row['trial']) - 1

            amp_key = next(
                a for a in waveforms[ref]
                if np.isclose(a, amp)
            )

            data = waveforms[ref][amp_key]

            trial = data['trials'][trial_idx, :]
            trial_time = data['t_ms']

            if t_ms is None:
                t_ms = trial_time

            elif not np.array_equal(t_ms, trial_time):
                raise ValueError(
                    'Waveform time axes do not match.'
                )

            cluster_trials.append(trial)

        if len(cluster_trials) == 0:

            ax.set_title(f'Cluster {k} | No trials')
            continue

        cluster_trials = np.asarray(cluster_trials)

        # Calculate average waveform
        mean_wave = np.nanmean(
            cluster_trials,
            axis=0
        )

        # Plot individual trials
        for trial in cluster_trials:

            ax.plot(
                t_ms,
                trial,
                color='gray',
                alpha=0.12,
                linewidth=0.5
            )

        # Plot cluster average waveform
        ax.plot(
            t_ms,
            mean_wave,
            color=colors(k % 10),
            linewidth=2.5,
            label='Mean waveform'
        )

        ax.set_xlim(2, 24)

        # Autoscale y-axis using only the displayed time window
        mask = (t_ms >= 2) & (t_ms <= 24)

        y_min = np.nanmin(cluster_trials[:, mask])
        y_max = np.nanmax(cluster_trials[:, mask])

        # Add 5% padding
        padding = 0.05 * (y_max - y_min)

        ax.set_ylim(y_min - padding, y_max + padding)
        ax.set_xlabel('Time (ms)')
        ax.set_ylabel('Amplitude')

        ax.set_title(
            f'Cluster {k} | n = {len(cluster_trials)}'
        )

        ax.legend(loc='upper right')

    fig.suptitle(
        f'{subject} | {", ".join(channel)} | Cluster waveforms',
        fontsize=15
    )

    plt.tight_layout()
    plt.show()