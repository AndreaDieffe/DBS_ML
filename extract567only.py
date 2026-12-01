            if root_key is None:
                raise KeyError(f'Participant variable {subject} not found in {path}')
            return extract(get(f, root_key), get, keys, array)
    else:
        data = loadmat(path, simplify_cells=True, variable_names=[subject, subject.lower()])
        root_key = next((k for k in data if k.lower() == subject.lower()), None)
        if root_key is None:
            raise KeyError(f'Participant variable {subject} not found in {path}')
        return extract(data[root_key], lambda n, k: n[k], lambda n: n.keys(), np.asarray)


for subject in subjects:
    print(f'Loading {subject}...')
    patients[subject] = load_participant(base_path / f'{subject}.mat', subject)
    for channel in channels:
        for key, data in patients[subject][channel].items():
            summary_rows.append({
                'Participant': subject,
                'Channel': channel,
                'Amplitude (mA)': float(key[3:].replace('_', '.')),
                'Trials': 0 if data is None else data['trials'].shape[0],
            })

summary = pd.DataFrame(summary_rows)
print('\nTRIAL COUNTS BY AMPLITUDE')
print(summary.to_string(index=False))
totals = summary.groupby(['Participant', 'Channel'])['Trials'].sum().unstack(fill_value=0).reindex(subjects)
print('\nTOTAL TRIAL COUNTS BY CHANNEL')
print(totals.to_string())

for subject in subjects:
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    fig.suptitle(f'{subject} — Rollmed single-pulse waveforms')
    for ax, channel in zip(axes, channels):
        for key, data in patients[subject][channel].items():
            if data is None or data['trials'].shape[0] == 0:
                continue
            amp = float(key[3:].replace('_', '.'))
            ax.plot(data['t_ms'], data['mean_wave'], label=f'{amp:g} mA',
                    color='gray' if amp == 0 else None)
        ax.set_title(channel)
        ax.set_ylabel('Signal amplitude')
        ax.set_xlim(-1, 24)
        if ax.lines:
            ax.legend(loc='upper left', bbox_to_anchor=(1.01, 1))
    axes[-1].set_xlabel('Time (ms)')
    fig.tight_layout()

plt.show()
