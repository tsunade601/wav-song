import numpy as np
import wave

# Master settings
sample_rate = 44100
tempo = 95
beat_len = 60 / tempo
bars = 8
duration = bars * 4 * beat_len + 4.0  # +4 seconds for the reverb tail
total_samples = int(duration * sample_rate)

# Stereo track buffer
track = np.zeros((2, total_samples), dtype=np.float32)

def midi_to_hz(midi):
    return 440.0 * (2.0 ** ((midi - 69) / 12.0))

# --- 1. SOUND GENERATORS (SYNTHESIZERS) ---

def kick_drum(dur=0.6):
    """Synthesizes a deep electronic kick drum using pitch modulation."""
    t = np.linspace(0, dur, int(sample_rate * dur), endpoint=False)
    pitch_env = np.exp(-t * 25) * 150 + 40  # Pitch drops rapidly from 190Hz to 40Hz
    phase = np.cumsum(pitch_env) * 2 * np.pi / sample_rate
    amp_env = np.exp(-t * 5)
    return np.sin(phase) * amp_env * 0.9

def hihat(dur=0.15):
    """Synthesizes a hi-hat using shaped white noise."""
    t = np.linspace(0, dur, int(sample_rate * dur), endpoint=False)
    noise = np.random.uniform(-1, 1, len(t))
    # Fake a high-pass filter by taking the derivative (diff) of the noise
    noise = np.append([0], np.diff(noise))
    amp_env = np.exp(-t * 35)
    return noise * amp_env * 0.2

def synth_pad(chord, dur):
    """Synthesizes a lush, warm chord using detuned sawtooth waves."""
    t = np.linspace(0, dur, int(sample_rate * dur), endpoint=False)
    wave_out = np.zeros_like(t)

    for note in chord:
        f = midi_to_hz(note)
        # Super-saw: 3 slightly detuned saw waves for thickness
        saw1 = (t * f % 1) * 2 - 1
        saw2 = (t * (f * 1.004) % 1) * 2 - 1
        saw3 = (t * (f * 0.996) % 1) * 2 - 1
        wave_out += (saw1 + saw2 + saw3) / 3

    # Attack and Release envelope to make the chords swell in and out
    attack = int(sample_rate * 1.2)
    release = int(sample_rate * 1.5)
    env = np.ones_like(t)
    if len(t) > attack + release:
        env[:attack] = np.linspace(0, 1, attack)
        env[-release:] = np.linspace(1, 0, release)

    # Moving average filter to roll off harsh high frequencies (Low-pass filter)
    kernel = np.ones(12) / 12
    wave_out = np.convolve(wave_out, kernel, mode='same')

    return wave_out * env * 0.18

def pluck(note, dur):
    """Synthesizes a crystalline pluck/bell for melodies."""
    t = np.linspace(0, dur, int(sample_rate * dur), endpoint=False)
    f = midi_to_hz(note)
    wave_out = np.sin(2*np.pi*f*t) + 0.4*np.sin(2*np.pi*f*2*t) + 0.2*np.sin(2*np.pi*f*3*t)
    env = np.exp(-t * 5)
    return wave_out * env * 0.25

def add_audio(audio, start_time, pan=0.5):
    """Mixes an audio array into the main stereo track at a specific time."""
    start_idx = int(start_time * sample_rate)
    end_idx = start_idx + len(audio)
    if end_idx <= total_samples:
        left_gain = np.cos(pan * np.pi / 2)
        right_gain = np.sin(pan * np.pi / 2)
        track[0, start_idx:end_idx] += audio * left_gain
        track[1, start_idx:end_idx] += audio * right_gain

# --- 2. SEQUENCER & ARRANGEMENT ---

# Cinematic Chord Progression (Cm9 -> G#maj7 -> D#maj7 -> A#6)
chords = [
    [36, 43, 51, 55], # Cm9
    [32, 39, 47, 51], # G#maj7
    [39, 46, 55, 58], # D#maj7
    [34, 41, 50, 53], # A#6
]

print("Composing sequence...")
for bar in range(bars):
    bar_time = bar * 4 * beat_len

    # 1. Play Chords (Change chord every 2 bars)
    chord_idx = (bar // 2) % len(chords)
    if bar % 2 == 0:
        pad_audio = synth_pad(chords[chord_idx], 8 * beat_len)
        add_audio(pad_audio, bar_time, pan=0.5)

    # 2. Program Drums
    for beat in range(4):
        beat_time = bar_time + beat * beat_len

        # Steady Kick drum pattern with a syncopated hit
        if beat in [0, 2]:
            add_audio(kick_drum(), beat_time, pan=0.5)
        if beat == 1:
            add_audio(kick_drum(), beat_time + beat_len*0.5, pan=0.5)

        # 8th note Hi-hats
        add_audio(hihat(), beat_time, pan=0.6)
        add_audio(hihat(), beat_time + beat_len*0.5, pan=0.4)

    # 3. Generative Arpeggiator (16th notes)
    arp_notes = chords[chord_idx] + [chords[chord_idx][2] + 12] # Current chord notes
    for sixteenth in range(16):
        if np.random.random() > 0.25: # 75% probability to play a note
            note_time = bar_time + sixteenth * (beat_len * 0.25)
            # Pick a note from the chord and randomly bump it up 1 or 2 octaves
            note = arp_notes[sixteenth % len(arp_notes)] + np.random.choice([12, 24])
            # Auto-pan bouncing left and right
            panning = 0.2 + 0.6 * (sixteenth % 2)
            add_audio(pluck(note, 0.8), note_time, pan=panning)

# --- 3. AUDIO EFFECTS (MIXING) ---

print("Applying rhythmic stereo delay (echo)...")
# Ping-pong delay: Left ear bounces on dotted-8th note, Right ear on quarter note
delay_l = int(0.75 * beat_len * sample_rate)
delay_r = int(1.00 * beat_len * sample_rate)
feedback = 0.45

for i in range(delay_l, total_samples):
    track[0, i] += track[0, i - delay_l] * feedback
for i in range(delay_r, total_samples):
    track[1, i] += track[1, i - delay_r] * feedback

# Soft clipping limiter to prevent distortion, then normalize volume
track = np.clip(track, -1.2, 1.2)
max_val = np.max(np.abs(track))
if max_val > 0:
    track = (track / max_val) * 0.95

# --- 4. EXPORT ---

print("Exporting file...")
out_interleaved = np.empty((total_samples * 2,), dtype=np.int16)
out_interleaved[0::2] = (track[0] * 32767).astype(np.int16)
out_interleaved[1::2] = (track[1] * 32767).astype(np.int16)

with wave.open("stunning_synthwave.wav", "wb") as f:
    f.setnchannels(2)
    f.setsampwidth(2)
    f.setframerate(sample_rate)
    f.writeframes(out_interleaved.tobytes())

print("Done! Open 'stunning_synthwave.wav'")