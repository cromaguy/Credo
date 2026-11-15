"""Prepares real-world audio datasets (In-the-Wild / ASVspoof) for Credo training.

Extracts 128-band log-mel filterbanks for Mel-ResNet34 and normalized waveforms for AASIST,
supporting both uncompressed filesystem directories and archive containers.
"""

import argparse
import io
import logging
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd
import scipy.io.wavfile as wavfile
import scipy.signal as signal

from credo.preprocessing.mel_filterbank import mel_filterbank

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("audio_preprocessor")


def extract_features_from_audio(
    raw_bytes: bytes,
    target_sr: int = 16000,
    mel_frames: int = 64,
    wave_samples: int = 24000,
) -> tuple[np.ndarray, np.ndarray] | None:
    try:
        sr, audio = wavfile.read(io.BytesIO(raw_bytes))
        if audio.size == 0:
            return None

        if audio.ndim > 1:
            audio = np.mean(audio, axis=1)

        max_val = float(np.max(np.abs(audio)))
        if max_val < 1e-6:
            return None
        audio = (audio / max_val).astype(np.float32)

        if sr != target_sr and len(audio) > 0:
            num_target_samples = int(len(audio) * target_sr / sr)
            audio = signal.resample(audio, num_target_samples).astype(np.float32)
            sr = target_sr

        nperseg = 512
        hop = 160
        noverlap = nperseg - hop
        if audio.size < nperseg:
            audio = np.pad(audio, (0, nperseg - audio.size))

        _, _, stft = signal.stft(
            audio,
            fs=sr,
            window="hann",
            nperseg=nperseg,
            noverlap=noverlap,
            boundary=None,
            padded=False,
        )
        power = np.abs(stft) ** 2
        filters = mel_filterbank(sr, n_mels=128, n_fft=nperseg)
        mel_power = filters @ power
        log_mel = 10.0 * np.log10(np.maximum(mel_power, 1e-10))
        log_mel -= float(np.max(log_mel))
        log_mel = np.maximum(log_mel, -80.0).astype(np.float32)

        if log_mel.shape[1] < mel_frames:
            log_mel = np.pad(
                log_mel, ((0, 0), (0, mel_frames - log_mel.shape[1])), constant_values=-80.0
            )
        else:
            start = (log_mel.shape[1] - mel_frames) // 2
            log_mel = log_mel[:, start : start + mel_frames]
        mel_tensor = log_mel[np.newaxis, :, :]

        if len(audio) < wave_samples:
            waveform = np.pad(audio, (0, wave_samples - len(audio)))
        else:
            start = (len(audio) - wave_samples) // 2
            waveform = audio[start : start + wave_samples]
        wave_tensor = waveform[np.newaxis, :]

        return mel_tensor, wave_tensor
    except Exception as e:
        logger.debug("Extraction failed for sample: %s", e)
        return None


def prepare_in_the_wild(
    source_path: Path,
    output_dir: Path,
    num_samples_per_class: int = 3000,
    random_seed: int = 42,
) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    np.random.seed(random_seed)

    is_archive = source_path.suffix.lower() == ".zip" and source_path.is_file()

    if is_archive:
        logger.info("Reading dataset from archive: %s", source_path)
        with zipfile.ZipFile(source_path, "r") as z:
            with z.open("release_in_the_wild/meta.csv") as f:
                df = pd.read_csv(f)
    else:
        meta_file = (
            source_path / "meta.csv"
            if (source_path / "meta.csv").exists()
            else source_path / "release_in_the_wild" / "meta.csv"
        )
        base_dir = meta_file.parent
        logger.info("Reading dataset from directory: %s", base_dir)
        df = pd.read_csv(meta_file)

    logger.info("Total entries in manifest: %d", len(df))
    bona = df[df["label"] == "bona-fide"].sample(
        n=min(num_samples_per_class, len(df[df["label"] == "bona-fide"])),
        random_state=random_seed,
    )
    spoof = df[df["label"] == "spoof"].sample(
        n=min(num_samples_per_class, len(df[df["label"] == "spoof"])),
        random_state=random_seed,
    )

    selected = pd.concat([bona, spoof]).sample(frac=1.0, random_state=random_seed).reset_index(drop=True)
    logger.info(
        "Selected %d samples (%d bona-fide, %d spoof)",
        len(selected),
        len(bona),
        len(spoof),
    )

    mel_list = []
    wave_list = []
    label_list = []

    zip_ref = zipfile.ZipFile(source_path, "r") if is_archive else None

    try:
        for idx, row in selected.iterrows():
            filename = row["file"]
            raw_label = row["label"]
            label_int = 0 if raw_label == "bona-fide" else 1

            if is_archive:
                zip_member = f"release_in_the_wild/{filename}"
                try:
                    raw_bytes = zip_ref.read(zip_member)
                except KeyError:
                    continue
            else:
                file_path = base_dir / filename
                if not file_path.exists():
                    file_path = base_dir / Path(filename).name
                if not file_path.exists():
                    continue
                raw_bytes = file_path.read_bytes()

            extracted = extract_features_from_audio(raw_bytes)
            if extracted is None:
                continue

            mel, wave = extracted
            mel_list.append(mel)
            wave_list.append(wave)
            label_list.append(label_int)

            if len(mel_list) % 500 == 0:
                logger.info("Processed %d / %d samples...", len(mel_list), len(selected))
    finally:
        if zip_ref is not None:
            zip_ref.close()

    mel_tensors = np.array(mel_list, dtype=np.float32)
    waveforms = np.array(wave_list, dtype=np.float32)
    labels = np.array(label_list, dtype=np.int64)

    logger.info(
        "Extraction complete: mel_tensors=%s, waveforms=%s, labels=%s",
        mel_tensors.shape,
        waveforms.shape,
        labels.shape,
    )

    mel_out = output_dir / "in_the_wild_mel_resnet.npz"
    np.savez_compressed(mel_out, mel_tensors=mel_tensors, labels=labels)
    logger.info("Saved Mel-ResNet dataset to %s (%d MB)", mel_out, mel_out.stat().st_size // (1024 * 1024))

    aasist_out = output_dir / "in_the_wild_aasist.npz"
    np.savez_compressed(aasist_out, waveforms=waveforms, labels=labels)
    logger.info("Saved AASIST dataset to %s (%d MB)", aasist_out, aasist_out.stat().st_size // (1024 * 1024))

    return mel_out, aasist_out


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare In-the-Wild Audio Dataset")
    parser.add_argument(
        "--source-path",
        type=str,
        default="data/raw/audio/release_in_the_wild",
        help="Path to uncompressed directory or zip archive",
    )
    parser.add_argument("--output-dir", type=str, default="data/processed/audio")
    parser.add_argument("--samples-per-class", type=int, default=3000)
    args = parser.parse_args()

    prepare_in_the_wild(
        source_path=Path(args.source_path),
        output_dir=Path(args.output_dir),
        num_samples_per_class=args.samples_per_class,
    )


if __name__ == "__main__":
    main()
