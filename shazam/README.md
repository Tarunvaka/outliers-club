# I built Shazam in under 200 lines

Song recognition from scratch, in Python. It's the idea from Avery Wang's 2003 Shazam paper:

1. Turn the sound into a spectrogram (a picture of the sound).
2. Keep only the loudest points. That's the "star map".
3. Join nearby stars into pairs. Each pair (pitch 1, pitch 2, time gap) is a fingerprint.
4. To name a clip, look up its fingerprints. The real song gets lots of votes at **one** time offset.

`code/shazam.py` is the whole thing (169 lines).

## Use it

```bash
pip install -r requirements.txt
cd code
python shazam.py add ../songs/*.mp3        # build the database
python shazam.py identify some_clip.wav    # name a clip
python shazam.py listen                    # record 10 s from your mic and name it
```

## The test from the video

50 songs. From each one: a random 10 seconds, mixed with real café noise just as loud as the music, plus room echo and a cheap-phone-mic filter.

```bash
python get_data.py                       # downloads the 50 free Mixkit songs + café noise
python make_clips.py                     # builds the 50 noisy clips (seeded, same every time)
python run_test.py --versions v1,v2,v3,v4
```

| Version | Idea | Score | Time per search |
|---|---|---|---|
| v1 `v1_wave.py` | slide the raw sound wave | 1/50 | 1.52 s |
| v2 `v2_spectrogram.py` | slide the spectrogram | 47/50 | 0.53 s |
| v3 `v3_peaks.py` | slide the star map | 46/50 | 1.50 s |
| v4 `shazam.py` | fingerprints + voting | 47/50 | 0.06 s |

v4 was never confidently wrong: when it wasn't sure, it said "no idea".

Stress tests for v4: 5-second clips 45/50, 3 s 39/50, 2 s 34/50, café 5 dB louder than the song 35/50, 10 dB louder 21/50.
And the twist from the end of the video: speed the song up by just 2% and v4 drops to **1/50**.
(`python make_clips.py --speed 1.02 --tag speed102` then `python run_test.py --tag speed102`.)

Every result is saved in `results/`.

Music: [Mixkit](https://mixkit.co/free-stock-music/) (free licence; the files aren't in this repo, `get_data.py` downloads them).
