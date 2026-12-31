"""Compute sigma_data from the training recordings and save it in a checkpoint.

    python compute_sigma_data.py -c config.yml -w checkpoint.pth [-r recordings]

For checkpoints trained before sigma_data was saved in them. The checkpoint is updated in place unless -o is given.
"""
import argparse
import glob
import os
import random

import librosa
import numpy as np
import soundfile as sf
import torch
import yaml

from meldataset import preprocess
from models import StyleEncoder, _strip_module_prefix


def compute_sigma_data(style_encoder, predictor_encoder, paths, device='cpu'):
    """Mean over the recordings of the std of their style vector, as in training."""
    stds = []
    for path in paths:
        wave, sr = sf.read(path)
        if wave.ndim == 2:
            wave = wave[:, 0]
        if sr != 24000:
            wave = librosa.resample(wave, orig_sr=sr, target_sr=24000)
        mel = preprocess(np.pad(wave, 5000)).unsqueeze(1).to(device)  # padded as in meldataset.py
        if mel.shape[-1] < 80:  # too short for the style encoders
            continue
        with torch.no_grad():
            style = torch.cat([style_encoder(mel), predictor_encoder(mel)], dim=1)
        stds.append(style.std(dim=-1).item())
    if not stds:
        raise ValueError('No usable recordings')
    return float(np.mean(stds))


def find_recordings(source, root):
    if os.path.isdir(source):
        return sorted(glob.glob(os.path.join(source, '**', '*.wav'), recursive=True))
    with open(source, encoding='utf-8') as f:
        return [os.path.join(root, line.split('|')[0].strip()) for line in f if line.strip()]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('-c', required=True, help='config of the model')
    parser.add_argument('-w', required=True, help='checkpoint')
    parser.add_argument('-r', help='the recordings this model was trained on: a folder of .wav files or a train list '
                                   '(default: train_data of the config)')
    parser.add_argument('--root', help='folder the paths of the train list are relative to (default: root_path of the config)')
    parser.add_argument('-n', type=int, default=500, help='use at most this many recordings (random)')
    parser.add_argument('-o', help='save to this file instead of updating the checkpoint')
    args = parser.parse_args()

    with open(args.c, encoding='utf-8') as f:
        config = yaml.safe_load(f)
    data_params, params = config.get('data_params') or {}, config['model_params']
    source, root = args.r or data_params.get('train_data'), args.root or data_params.get('root_path', '')
    if not source:
        parser.error('no train_data in the config, use -r')
    paths = find_recordings(source, root)
    paths = random.Random(0).sample(paths, min(args.n, len(paths)))

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    state = torch.load(args.w, map_location='cpu', weights_only=True)
    encoders = []
    for key in ('style_encoder', 'predictor_encoder'):
        encoder = StyleEncoder(dim_in=params['dim_in'], style_dim=params['style_dim'], max_conv_dim=params['hidden_dim'])
        encoder.load_state_dict(_strip_module_prefix(state.get('net', state)[key]))
        encoders.append(encoder.eval().to(device))

    sigma_data = compute_sigma_data(*encoders, paths, device)
    print('sigma_data in the config:     %s' % params['diffusion']['dist']['sigma_data'])
    print('sigma_data in the checkpoint: %s' % state.get('sigma_data'))
    print('sigma_data of the recordings: %.4f (%d files)' % (sigma_data, len(paths)))

    state['sigma_data'] = sigma_data
    out = args.o or args.w
    torch.save(state, out + '.tmp')  # never leave a half-written checkpoint
    os.replace(out + '.tmp', out)
    print('Saved to %s' % out)


if __name__ == '__main__':
    main()
