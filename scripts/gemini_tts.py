#!/usr/bin/env python3
"""Create cached Thai dialogue WAVs with a configured gemini-api CLI."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
import wave

DEFAULT_MODEL = 'gemini-3.8-flash-tts'
DEFAULT_LANGUAGE = 'th-TH'


def text_field(obj, field, context, *, allow_empty=False):
    value = obj.get(field, '' if allow_empty else None)
    if not isinstance(value, str) or (not allow_empty and not value.strip()):
        raise ValueError(f'{context}.{field} must be a non-empty string.' if not allow_empty
                         else f'{context}.{field} must be a string.')
    return value.strip()


def seconds(obj, field, context):
    value = obj.get(field)
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError(f'{context}.{field} must be finite, non-negative seconds.')
    return value


def load_manifest(path):
    data = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(data, dict):
        raise ValueError('Dialogue JSON must be an object.')
    duration = seconds(data, 'duration', 'dialogue')
    voices, cues = data.get('voices'), data.get('cues')
    if duration == 0 or not isinstance(voices, dict) or not voices or not isinstance(cues, list) or not cues:
        raise ValueError('Set a positive duration, a voices object, and at least one cue.')

    model = text_field(data, 'model', 'dialogue') if 'model' in data else DEFAULT_MODEL
    language = text_field(data, 'language', 'dialogue') if 'language' in data else DEFAULT_LANGUAGE
    profiles = {}
    for speaker, profile in voices.items():
        if not isinstance(profile, dict):
            raise ValueError(f'Voice profile {speaker!r} must be an object.')
        profiles[speaker] = (text_field(profile, 'voice', speaker),
                             text_field(profile, 'style', speaker, allow_empty=True))

    seen = set()
    jobs = []
    previous_start = 0
    for index, cue in enumerate(cues, 1):
        label = f'cue {index}'
        if not isinstance(cue, dict):
            raise ValueError(f'{label} must be an object.')
        cue_id = text_field(cue, 'id', label)
        speaker = text_field(cue, 'speaker', label)
        transcript = text_field(cue, 'text', label)
        direction = text_field(cue, 'style', label, allow_empty=True)
        start, end = (seconds(cue, field, label) for field in ('start', 'end'))
        if cue_id in seen or speaker not in profiles or not previous_start <= start < end <= duration:
            raise ValueError(f'{label} needs a unique id, a known speaker, and ordered times within the duration.')
        voice, profile = profiles[speaker]
        style = ' '.join(part for part in (profile, direction) if part)
        payload = (model, language, voice, style, transcript)
        cache_key = hashlib.sha256(json.dumps(payload, ensure_ascii=False).encode('utf-8')).hexdigest()
        jobs.append((cue_id, start, end, speaker, cache_key, payload))
        seen.add(cue_id)
        previous_start = start
    return jobs


def wav_seconds(path):
    try:
        with wave.open(str(path), 'rb') as audio:
            frames, rate, width, channels = (audio.getnframes(), audio.getframerate(),
                                              audio.getsampwidth(), audio.getnchannels())
            if rate != 24000 or width != 2 or channels != 1 or frames == 0:
                return None
            if len(audio.readframes(frames)) != frames * width * channels:
                return None
            return frames / rate
    except (OSError, EOFError, wave.Error):
        return None


def synthesize(cli, cue_id, target, payload):
    model, language, voice, style, transcript = payload
    if wav_seconds(target) is not None:
        return
    with tempfile.TemporaryDirectory(prefix='tts-', dir=target.parent) as folder:
        staged = Path(folder) / 'speech.wav'
        command = [cli, 'tts', '--stdin', '--model', model, '--language', language,
                   '--voice', voice, '--out', str(staged)]
        if style:
            command.extend(('--style', style))

        for attempt in range(4):
            staged.unlink(missing_ok=True)
            try:
                result = subprocess.run(command, input=transcript, capture_output=True,
                                        text=True, encoding='utf-8', errors='replace', timeout=120)
            except subprocess.TimeoutExpired:
                retry_reason = 'timeout'
            else:
                if result.returncode == 0 and wav_seconds(staged) is not None:
                    os.replace(staged, target)
                    print(f'{cue_id}: rendered {voice}.', flush=True)
                    return
                detail = (result.stderr + result.stdout).lower()
                if result.returncode == 3 or any(marker in detail for marker in
                                                ('api_key_invalid', 'permission_denied', 'unauthenticated',
                                                 'api key not valid')):
                    raise RuntimeError('Gemini authentication or access failed. Check gemini-api configure and model access.')
                if any(marker in detail for marker in ('429', 'resource_exhausted', 'rate limit', 'quota')):
                    retry_reason = 'rate limit or quota'
                elif any(marker in detail for marker in ('500', '502', '503', '504', 'unavailable')):
                    retry_reason = 'temporary service error'
                else:
                    reason = f'exit code {result.returncode}' if result.returncode else 'missing or invalid WAV'
                    raise RuntimeError(f'{cue_id}: gemini-api failed ({reason}). Check the model, voice and CLI configuration.')
            if attempt < 3:
                time.sleep(4 * (2 ** attempt))
        raise RuntimeError(f'{cue_id}: Gemini failed after retries ({retry_reason}).')


def render_jobs(jobs, out, first, workers):
    cli = shutil.which('gemini-api')
    if not cli:
        candidate = Path.home() / '.local' / 'bin' / 'gemini-api'
        if not candidate.is_file():
            raise RuntimeError('gemini-api was not found. Install it and run gemini-api configure.')
        cli = str(candidate)
    clips = out / 'clips'
    clips.mkdir(parents=True, exist_ok=True)

    selected = jobs[:first]

    def render(job):
        cue_id, _, _, _, cache_key, payload = job
        synthesize(cli, cue_id, clips / f'{cache_key}.wav', payload)

    # Verify the first selected cue before sending uncached cues in parallel.
    render(selected[0])
    unique = {job[4]: job for job in selected[1:] if job[4] != selected[0][4]}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(render, unique.values()))

    entries = []
    for cue_id, start, end, speaker, cache_key, _ in jobs:
        wav = clips / f'{cache_key}.wav'
        duration = wav_seconds(wav)
        if duration is not None:
            entries.append({'id': cue_id, 'speaker': speaker, 'start': start, 'end': end,
                            'duration': round(duration, 4), 'wav': wav.relative_to(out).as_posix()})
            if duration > end - start + .05:
                print(f'{cue_id}: {duration:.2f}s of source audio for a {end-start:.2f}s cue. Check pacing in the edit.')
    index = out / 'index.json'
    with tempfile.TemporaryDirectory(prefix='index-', dir=out) as folder:
        staged = Path(folder) / 'index.json'
        staged.write_text(json.dumps({'cues': entries}, ensure_ascii=False, indent=2) + '\n',
                          encoding='utf-8')
        os.replace(staged, index)
    print(f'{len(entries)}/{len(jobs)} cue(s) ready. {index}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path, help='Dialogue JSON.')
    parser.add_argument('--out', type=Path, help='Project directory for the generated voice files.')
    parser.add_argument('--check', action='store_true', help='Validate the manifest without making API requests.')
    parser.add_argument('--first', type=int, help='Render only the first N cues.')
    parser.add_argument('--workers', type=int, choices=range(1, 9), default=3)
    args = parser.parse_args()
    try:
        jobs = load_manifest(args.manifest)
        if args.check:
            print(f'Valid dialogue manifest with {len(jobs)} cue(s).')
            return
        if args.out is None or (args.first is not None and args.first < 1):
            parser.error('Rendering needs --out and a positive --first when specified.')
        render_jobs(jobs, args.out, args.first, args.workers)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f'{error}\n')


if __name__ == '__main__':
    main()
